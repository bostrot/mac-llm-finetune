"""DPO LoRA on top of Pi-Agent v4 oQ4e, resumable. Pairs come from make_pairs.py.
- Reference log-probs come from the same model before any LoRA exists (policy == Pi at step 0), so no second model.
- Memory: LoRA only on layers >= --min-layer (lower layers stay in inference mode with fast kernels); chosen and
  rejected get separate backward passes, combined exactly: dL/dθ = -β·σ(-z)·(∇logp_c − ∇logp_r).
- FP16 builds: static-then-dynamic loss scaling on the log-prob backward; BF16 builds: none.
usage: train_dpo.py --model DIR --pairs pairs.jsonl --ckpt DIR [--epochs 1] [--lr 5e-6] [--beta 0.1] [--rank 16]
                    [--min-layer 24] [--accum 8] [--max-tokens 900] [--save-every 25] [--mem-cap 46]
"""
import argparse, json, math, os, random, sys, time
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
ap = argparse.ArgumentParser()
for a, d in [("--model", ""), ("--pairs", ""), ("--ckpt", ""), ("--epochs", 1.0), ("--lr", 5e-6), ("--beta", 0.1), ("--rank", 16),
             ("--min-layer", 24), ("--accum", 8), ("--max-tokens", 900), ("--save-every", 25), ("--mem-cap", 46.0), ("--seed", 0)]:
    ap.add_argument(a, default=d, type=type(d))
args = ap.parse_args()
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from qwen4_train_common import load_for_training, apply_lora, seq_logprob, set_train_layers, set_memory_cap
import ckpt

set_memory_cap(args.mem_cap)
model, tok, info = load_for_training(args.model)
fp16 = info["dtype"] == "float16"
scale = 256.0 if fp16 else 0.0
set_train_layers(model, args.min_layer)

pairs = [json.loads(l) for l in open(args.pairs)]
data = []
for p in pairs:
    msgs = [{"role": "user", "content": p["prompt"]}]
    pi = tok.chat_ids(msgs); ci = tok.chat_ids(msgs, p["chosen"])[len(pi):]; ri = tok.chat_ids(msgs, p["rejected"])[len(pi):]
    if len(pi) + max(len(ci), len(ri)) > args.max_tokens: continue
    data.append({"id": p["id"], "p": pi, "c": ci, "r": ri})
os.makedirs(args.ckpt, exist_ok=True)
ref_path = os.path.join(args.ckpt, "ref_logps.json")
refs = json.load(open(ref_path)) if os.path.exists(ref_path) else {}
missing = [d for d in data if d["id"] not in refs]
stop = ckpt.StopFlag()
if missing:
    t0 = time.time()
    for n, d in enumerate(missing):
        if stop.stop: json.dump(refs, open(ref_path, "w")); print("PAUSED in reference pass"); sys.exit(0)
        p = mx.array(d["p"]); lc = seq_logprob(model, p, mx.array(d["c"])); lr_ = seq_logprob(model, p, mx.array(d["r"]))
        mx.eval(lc, lr_); refs[d["id"]] = [float(lc.item()), float(lr_.item())]
        if n % 50 == 0: json.dump(refs, open(ref_path, "w")); print(f"ref {n}/{len(missing)} {time.time()-t0:.0f}s", flush=True)
    json.dump(refs, open(ref_path, "w"))
print(f"pairs usable: {len(data)} / {len(pairs)}", flush=True)

n_lora = apply_lora(model, rank=args.rank, scale=2.0, min_layer=args.min_layer)
set_train_layers(model, args.min_layer)
opt = optim.AdamW(learning_rate=args.lr, weight_decay=0.0)
total_steps = math.ceil(len(data) * args.epochs / args.accum)
def lr_at(step):
    w = max(1, int(0.05 * total_steps))
    return args.lr * (step / w if step < w else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total_steps - w))))
step, cursor = 0, 0
rec = ckpt.load_latest(args.ckpt)
if rec:
    step, adapters, opt_state, extra = rec
    model.update(adapters); cursor = extra.get("cursor", 0); scale = extra.get("loss_scale", scale)
    if opt_state is not None: opt.state = opt_state
    print(f"resumed at step {step}, cursor {cursor}", flush=True)
order = list(range(len(data))) * max(1, math.ceil(args.epochs)); random.Random(args.seed).shuffle(order)
order = order[: int(len(data) * args.epochs)]

def make_vg(p, r):
    def f(m):
        l = seq_logprob(m, p, r)
        return l * scale if scale else l
    return nn.value_and_grad(model, f)
def finite(flat): return all(bool(mx.all(mx.isfinite(g)).item()) for _, g in flat)

acc, n_acc, t_last, stats = None, 0, time.time(), {"loss": 0.0, "acc": 0.0, "margin": 0.0}
while cursor < len(order) and not stop.stop:
    d = data[order[cursor]]; cursor += 1
    p = mx.array(d["p"])
    lc, gc = make_vg(p, mx.array(d["c"]))(model); fc = tree_flatten(gc)
    lr_, gr = make_vg(p, mx.array(d["r"]))(model); fr = tree_flatten(gr)
    if scale and not (finite(fc) and finite(fr)):
        scale = max(1.0, scale / 2); print(f"overflow -> scale {scale}", flush=True); continue
    s = scale or 1.0
    lcv, lrv = float(lc.item()) / s, float(lr_.item()) / s
    rc, rr = refs[d["id"]]
    z = args.beta * ((lcv - rc) - (lrv - rr))
    w = -args.beta / (1.0 + math.exp(z))          # dL/dlogp_c = -β·σ(-z); dL/dlogp_r = +β·σ(-z)
    g = [(k, (a - b) * (w / s)) for (k, a), (_, b) in zip(fc, fr)]
    acc = g if acc is None else [(k, x + y) for (k, x), (_, y) in zip(acc, g)]
    stats["loss"] += math.log1p(math.exp(-z)); stats["acc"] += z > 0; stats["margin"] += z / args.beta; n_acc += 1
    if n_acc == args.accum:
        opt.learning_rate = lr_at(step)
        opt.update(model, tree_unflatten([(k, v / n_acc) for k, v in acc])); mx.eval(model.trainable_parameters(), opt.state)
        step += 1
        if fp16 and step % 100 == 0 and scale < 4096: scale *= 2
        dt = time.time() - t_last; t_last = time.time()
        print(f"step {step}/{total_steps} loss {stats['loss']/n_acc:.4f} acc {stats['acc']/n_acc:.2f} margin {stats['margin']/n_acc:.3f} "
              f"lr {lr_at(step-1):.2e} {dt:.0f}s peak {mx.get_peak_memory()/2**30:.1f}GiB", flush=True)
        acc, n_acc, stats = None, 0, {"loss": 0.0, "acc": 0.0, "margin": 0.0}
        if step % args.save_every == 0:
            ckpt.save(args.ckpt, step, model.trainable_parameters(), opt, {"cursor": cursor, "loss_scale": scale})
ckpt.save(args.ckpt, step, model.trainable_parameters(), opt, {"cursor": cursor, "loss_scale": scale})
if cursor >= len(order):
    fin = os.path.join(args.ckpt, "final"); os.makedirs(fin, exist_ok=True)
    mx.save_safetensors(os.path.join(fin, "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    json.dump({"rank": args.rank, "scale": 2.0, "targets": n_lora, "min_layer": args.min_layer, "steps": step, "pairs": len(data),
               "lr": args.lr, "beta": args.beta, "base": args.model}, open(os.path.join(fin, "adapter_meta.json"), "w"), indent=1)
    print("DONE", flush=True)
else:
    print("PAUSED at step", step, flush=True)
