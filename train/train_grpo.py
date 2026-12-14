"""One GRPO round on rollouts sampled by oMLX from the current build (rewards from tool_reward.py).
On-policy single pass (importance ratio = 1, so no clipping needed): loss per sample =
  -A_i * mean_t logp_t  +  kl * mean_t k3(ref, policy),   A_i = (r_i - mean_g) / (std_g + 1e-4), groups with std 0 skipped.
Reference = the base build, e.g. Pi-Agent v4 (all LoRA scales set to 0 for a no-grad forward), so the KL anchors to Pi across rounds.
The LoRA continues across rounds from CKPT (resumable inside a round too).
usage: train_grpo.py --model DIR --pool tool_pool.jsonl --rollouts round_N.jsonl --ckpt DIR [--lr 1e-6] [--kl 0.04] [--accum 4] [--rank 16]
"""
import argparse, json, math, os, sys, time, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
for a, d in [("--model", ""), ("--pool", ""), ("--rollouts", ""), ("--ckpt", ""), ("--lr", 1e-6), ("--kl", 0.04), ("--accum", 4),
             ("--rank", 16), ("--min-layer", 24), ("--mem-cap", 46.0), ("--loss-scale", "auto"), ("--save-every", 25), ("--round", "r")]:
    ap.add_argument(a, default=d, type=type(d))
args = ap.parse_args()
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten
from qwen4_train_common import load_for_training, apply_lora, token_logprobs, set_lora_scale, set_train_layers, set_memory_cap
import ckpt

set_memory_cap(args.mem_cap)
model, tok, info = load_for_training(args.model)
fp16 = info["dtype"] == "float16"
scale = (2.0 ** 12 if fp16 else 0.0) if args.loss_scale == "auto" else float(args.loss_scale)
apply_lora(model, rank=args.rank, scale=2.0, min_layer=args.min_layer)
set_train_layers(model, args.min_layer)
opt = optim.AdamW(learning_rate=args.lr, weight_decay=0.0)
rec = ckpt.load_latest(args.ckpt); step = 0; done_groups = set()
if rec:
    step, adapters, opt_state, extra = rec; model.update(adapters)
    if opt_state is not None: opt.state = opt_state
    done_groups = set(extra.get("done_groups", {}).get(args.round, []))
pool = {r["id"]: r for r in map(json.loads, open(args.pool))}
groups = collections.defaultdict(list)
for l in open(args.rollouts):
    x = json.loads(l)
    if "error" not in x: groups[x["id"]].append(x)
work = []
for gid, g in groups.items():
    rs = [x["reward"] for x in g]
    if len(g) < 2 or max(rs) - min(rs) < 1e-6 or gid in done_groups: continue
    mu = sum(rs) / len(rs); sd = (sum((r - mu) ** 2 for r in rs) / len(rs)) ** 0.5
    for x in g:
        msg = {"role": "assistant", "content": x["content"] or ""}
        if x["tool_calls"]: msg["tool_calls"] = x["tool_calls"]
        try:
            p = tok.chat_ids(pool[gid]["messages"], tools=pool[gid]["tools"])
            f = tok.chat_ids(pool[gid]["messages"], msg, tools=pool[gid]["tools"])
        except Exception: continue
        if len(f) > 1900: continue
        work.append({"gid": gid, "p": p, "r": f[len(p):], "adv": (x["reward"] - mu) / (sd + 1e-4)})
print(f"round {args.round}: {len(groups)} groups, {len({w['gid'] for w in work})} informative, {len(work)} samples", flush=True)
# reference per-token logprobs (Pi: LoRA off)
set_lora_scale(model, 0.0)
for w in work:
    lp = token_logprobs(model, mx.array(w["p"]), mx.array(w["r"])); mx.eval(lp); w["ref"] = lp
set_lora_scale(model, None)
def loss_fn(model, w):
    lp = token_logprobs(model, mx.array(w["p"]), mx.array(w["r"]))
    d = w["ref"] - lp
    k3 = mx.exp(d) - d - 1
    l = -w["adv"] * mx.mean(lp) + args.kl * mx.mean(k3)
    return l * scale if scale else l
vg = nn.value_and_grad(model, loss_fn)
stop = ckpt.StopFlag(); acc, n_acc, t0, rewards_done = None, 0, time.time(), []
by_group = collections.defaultdict(list)
for w in work: by_group[w["gid"]].append(w)
for gid, ws in by_group.items():
    if stop.stop: break
    ok = True; gacc = None
    for w in ws:
        loss, grads = vg(model, w); flat = tree_flatten(grads)
        if scale and not all(bool(mx.all(mx.isfinite(g)).item()) for _, g in flat):
            scale = max(1.0, scale / 2); ok = False; print("overflow -> scale", scale, flush=True); break
        g = [(k, v / (scale or 1.0) / len(ws)) for k, v in flat]
        gacc = g if gacc is None else [(k, a + b) for (k, a), (_, b) in zip(gacc, g)]
    if not ok: continue
    acc = gacc if acc is None else [(k, a + b) for (k, a), (_, b) in zip(acc, gacc)]
    n_acc += 1; done_groups.add(gid)
    if n_acc == args.accum:
        opt.update(model, tree_unflatten([(k, v / n_acc) for k, v in acc])); mx.eval(model.trainable_parameters(), opt.state)
        step += 1; acc, n_acc = None, 0
        print(f"step {step} groups {len(done_groups)}/{len(by_group)} {time.time()-t0:.0f}s peak {mx.get_peak_memory()/2**30:.1f}GiB", flush=True)
        if step % args.save_every == 0:
            ckpt.save(args.ckpt, step, model.trainable_parameters(), opt, {"done_groups": {args.round: sorted(done_groups)}, "loss_scale": scale})
ckpt.save(args.ckpt, step, model.trainable_parameters(), opt, {"done_groups": {args.round: sorted(done_groups)}, "loss_scale": scale})
fin = os.path.join(args.ckpt, "final"); os.makedirs(fin, exist_ok=True)
mx.save_safetensors(os.path.join(fin, "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
json.dump({"rank": args.rank, "scale": 2.0, "min_layer": args.min_layer, "steps": step, "round": args.round, "kl": args.kl, "lr": args.lr}, open(os.path.join(fin, "adapter_meta.json"), "w"))
print("PAUSED" if stop.stop else "ROUND DONE", step, flush=True)
