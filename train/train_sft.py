"""Masked SFT LoRA on top of Pi-Agent v4 (coding variant), resumable, FP16 loss scaling.
SIGTERM/SIGINT: finishes the current sample, writes a checkpoint and exits with "PAUSED at step N"; rerun to resume.
Input rows from coding/scripts/prep_sft.py: {"id", "ids", "spans": [[a, e], ...]}; loss = mean CE over span tokens.
usage: train_sft.py --model DIR --data rows.jsonl --ckpt DIR [--epochs 1] [--lr 1e-4] [--rank 16] [--min-layer 24]
                    [--accum 8] [--max-steps 0] [--save-every 20] [--mem-cap 50]
"""
import argparse, json, math, os, random, sys, time
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
ap = argparse.ArgumentParser()
for a, d in [("--model", ""), ("--data", ""), ("--ckpt", ""), ("--epochs", 1.0), ("--lr", 1e-4), ("--rank", 16), ("--min-layer", 24),
             ("--accum", 8), ("--max-steps", 0), ("--save-every", 20), ("--mem-cap", 50.0), ("--seed", 0), ("--max-len", 2048)]:
    ap.add_argument(a, default=d, type=type(d))
args = ap.parse_args()
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from qwen4_train_common import load_for_training, apply_lora, set_train_layers, set_memory_cap
import ckpt

set_memory_cap(args.mem_cap)
model, tok, info = load_for_training(args.model)
fp16 = info["dtype"] == "float16"
scale = 1024.0 if fp16 else 0.0
data = [json.loads(l) for l in open(args.data)]
data = [d for d in data if len(d["ids"]) <= args.max_len and d["spans"]]
n_lora = apply_lora(model, rank=args.rank, scale=2.0, min_layer=args.min_layer)
set_train_layers(model, args.min_layer)
opt = optim.AdamW(learning_rate=args.lr, weight_decay=0.0)
total_steps = math.ceil(len(data) * args.epochs / args.accum)
if args.max_steps: total_steps = min(total_steps, args.max_steps)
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
print(f"rows {len(data)}, steps {total_steps}, lora targets {n_lora}, fp16 {fp16}", flush=True)


def loss_fn(m, ids, tgt_pos, tgt):
    logits = m.lm_logits(ids[None, :-1])[0]
    lg = logits[tgt_pos].astype(mx.float32)
    ce = mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, tgt[:, None], axis=-1)[:, 0]
    l = mx.mean(ce)
    return l * scale if scale else l
vg = nn.value_and_grad(model, loss_fn)
def finite(flat): return all(bool(mx.all(mx.isfinite(g)).item()) for _, g in flat)

stop = ckpt.StopFlag()
os.makedirs(args.ckpt, exist_ok=True)
acc, n_acc, t_last, lsum, ntok = None, 0, time.time(), 0.0, 0
while cursor < len(order) and step < total_steps and not stop.stop:
    d = data[order[cursor]]; cursor += 1
    ids = mx.array(d["ids"])
    pos = [p - 1 for a, e in d["spans"] for p in range(a, e)]     # logits at p-1 predict token p
    tgt = mx.array([d["ids"][p + 1] for p in pos]); posa = mx.array(pos)
    l, g = vg(model, ids, posa, tgt); fg = tree_flatten(g)
    if scale and not finite(fg):
        scale = max(1.0, scale / 2); print(f"overflow -> scale {scale}", flush=True); continue
    s = scale or 1.0
    g = [(k, v / s) for k, v in fg]
    acc = g if acc is None else [(k, x + y) for (k, x), (_, y) in zip(acc, g)]
    mx.eval([v for _, v in acc])
    lsum += float(l.item()) / s; ntok += len(pos); n_acc += 1
    if n_acc == args.accum:
        opt.learning_rate = lr_at(step)
        opt.update(model, tree_unflatten([(k, v / n_acc) for k, v in acc])); mx.eval(model.trainable_parameters(), opt.state)
        step += 1
        if fp16 and step % 50 == 0 and scale < 8192: scale *= 2
        dt = time.time() - t_last; t_last = time.time()
        print(f"step {step}/{total_steps} loss {lsum/n_acc:.4f} tgt_tok {ntok} lr {lr_at(step-1):.2e} {dt:.0f}s "
              f"peak {mx.get_peak_memory()/2**30:.1f}GiB scale {scale:g}", flush=True)
        acc, n_acc, lsum, ntok = None, 0, 0.0, 0
        if step % args.save_every == 0:
            ckpt.save(args.ckpt, step, model.trainable_parameters(), opt, {"cursor": cursor, "loss_scale": scale})
if step % args.save_every:
    ckpt.save(args.ckpt, step, model.trainable_parameters(), opt, {"cursor": cursor, "loss_scale": scale})
if cursor >= len(order) or step >= total_steps:
    fin = os.path.join(args.ckpt, "final"); os.makedirs(fin, exist_ok=True)
    mx.save_safetensors(os.path.join(fin, "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    json.dump({"rank": args.rank, "scale": 2.0, "targets": n_lora, "min_layer": args.min_layer, "steps": step, "rows": len(data),
               "lr": args.lr, "base": args.model, "data": os.path.basename(args.data)}, open(os.path.join(fin, "adapter_meta.json"), "w"), indent=1)
    print("DONE", flush=True)
else:
    print("PAUSED at step", step, flush=True)
