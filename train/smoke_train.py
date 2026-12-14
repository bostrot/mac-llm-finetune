"""Smoke test: does LoRA training (forward + backward) work on Qwen4-35B-A3B oQ4e with oMLX's own model code?
Measures: train-path vs inference-path logits agreement, peak memory, step time, tokens/s, finite grads, LoRA update.
usage: smoke_train.py MODEL_DIR [--steps 10] [--seq 512,1024] [--loss-scale 1024|0] [--rank 16]
Needs the GPU to itself (oMLX stopped or no Qwen4 loaded). Uses the external-PLE (mmap) layout so the 12.8 GB n-gram table stays on SSD.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--steps", type=int, default=10); ap.add_argument("--seq", default="512,1024")
ap.add_argument("--loss-scale", type=float, default=None, help="static loss scale; default 1024 for fp16 models, 0 (off) for bf16")
ap.add_argument("--rank", type=int, default=16); ap.add_argument("--out", default=None)
args = ap.parse_args()

from qwen4_train_common import load_for_training, apply_lora, seq_logprob, lora_params_count, enable_grad_checkpointing, set_memory_cap
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten

t0 = time.time()
model, tok, info = load_for_training(args.model)
print("loaded in %.0fs" % (time.time() - t0), info, flush=True)
mx.reset_peak_memory()
compute_dtype = info["dtype"]
loss_scale = args.loss_scale if args.loss_scale is not None else (1024.0 if compute_dtype == "float16" else 0.0)
report = {"model": args.model, "dtype": compute_dtype, "loss_scale": loss_scale, "load_s": round(time.time() - t0, 1)}

# 1) inference path vs training path on the same tokens (must agree before LoRA)
msgs = [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number, with a docstring."}]
ids = tok.chat_ids(msgs, "def fib(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n")
x = mx.array(ids)[None]
model.eval(); le = model.lm_logits(x).astype(mx.float32); mx.eval(le)
model.train(); lt = model.lm_logits(x).astype(mx.float32); mx.eval(lt)
agree = float(mx.mean((mx.argmax(le, -1) == mx.argmax(lt, -1)).astype(mx.float32)).item())
pe, pt = mx.softmax(le, -1), lt - mx.logsumexp(lt, axis=-1, keepdims=True)
kl = float(mx.mean(mx.sum(pe * (mx.log(pe + 1e-12) - pt), -1)).item())
report["train_vs_infer"] = {"top1_agree": round(agree, 4), "mean_kl": kl, "tokens": len(ids)}
print("train vs inference path:", report["train_vs_infer"], flush=True)

# 2) LoRA on the 310 Pi target tensors
n = apply_lora(model, rank=args.rank, scale=2.0)
report["checkpointed"] = enable_grad_checkpointing(model); set_memory_cap(44)
report["lora_modules"] = n; report["lora_params"] = lora_params_count(model)
print("LoRA modules", n, "params", report["lora_params"], flush=True)
opt = optim.AdamW(learning_rate=1e-5, weight_decay=0.0)

def make_pair(seq):
    # synthetic DPO pair of roughly `seq` tokens per side (prompt shared)
    base_prompt = "Summarize the following text in exactly three bullet points.\n\n" + ("The quick brown fox jumps over the lazy dog. " * 400)
    p_ids = tok.chat_ids([{"role": "user", "content": base_prompt}], None)[: seq // 2]
    good = tok.encode("- Fox jumps.\n- Dog is lazy.\n- Sentence repeats." * 40)[: seq // 2]
    bad = tok.encode("Here is a long summary without bullets. " * 40)[: seq // 2]
    return p_ids, good, bad

def dpo_loss(model, p, c, r, ref_c, ref_r, beta=0.1):
    lc = seq_logprob(model, p, c); lr_ = seq_logprob(model, p, r)
    z = beta * ((lc - ref_c) - (lr_ - ref_r))
    return -nn.log_sigmoid(z)

seqs = [int(s) for s in args.seq.split(",")]
report["runs"] = []
for seq in seqs:
    p, c, r = make_pair(seq)
    p, c, r = mx.array(p), mx.array(c), mx.array(r)
    ref_c = mx.stop_gradient(seq_logprob(model, p, c)); ref_r = mx.stop_gradient(seq_logprob(model, p, r)); mx.eval(ref_c, ref_r)
    def scaled(model):
        l = dpo_loss(model, p, c, r, ref_c, ref_r)
        return l * loss_scale if loss_scale else l
    vg = nn.value_and_grad(model, scaled)
    times, losses, skipped = [], [], 0
    mx.reset_peak_memory()
    for step in range(args.steps):
        t = time.time()
        loss, grads = vg(model)
        if loss_scale:
            grads = {k: v for k, v in tree_flatten(grads)}
            finite = all(bool(mx.all(mx.isfinite(g)).item()) for g in grads.values())
            from mlx.utils import tree_unflatten
            grads = tree_unflatten([(k, v / loss_scale) for k, v in grads.items()])
            loss = loss / loss_scale
            if not finite: skipped += 1; mx.eval(loss); times.append(time.time() - t); losses.append(float("nan")); continue
        opt.update(model, grads); mx.eval(model.trainable_parameters(), opt.state, loss)
        times.append(time.time() - t); losses.append(float(loss.item()))
        print(f"seq {seq} step {step} loss {losses[-1]:.4f} {times[-1]:.2f}s peak {mx.get_peak_memory()/2**30:.1f} GiB", flush=True)
    ntok = 2 * (p.size + c.size)  # chosen+rejected forward/backward tokens per step
    steady = times[2:] or times
    report["runs"].append({"seq_total": int(p.size + c.size), "step_s": round(sum(steady) / len(steady), 2),
                           "train_tok_s": round(ntok / (sum(steady) / len(steady)), 1), "peak_GiB": round(mx.get_peak_memory() / 2**30, 2),
                           "losses": losses, "skipped_nonfinite": skipped})
b_norm = sum(float(mx.sum(v.astype(mx.float32) ** 2).item()) for k, v in tree_flatten(model.trainable_parameters()) if k.endswith("lora_b")) ** 0.5
report["lora_b_norm_after"] = b_norm
print(json.dumps(report, indent=1))
if args.out: json.dump(report, open(args.out, "w"), indent=1)
