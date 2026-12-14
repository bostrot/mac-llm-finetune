"""Compare FP16 vs BF16 test JSONs + paired subset evals.
usage: compare_fp16.py FP16_DIR EVALS_DIR
  FP16_DIR   holds test_bf16.json and test_fp16.json (fp16_test.py output for both builds); fp16_summary.json is written here
  EVALS_DIR  holds subset_fp16.json (list of item ids) and runs/{fp16_subset,pi_rerun_subset,pi}/graded.json (grade.py output)
"""
import json, math, os, sys, statistics as st
from math import comb
F, EV = sys.argv[1], sys.argv[2]
a = json.load(open(os.path.join(F, "test_bf16.json"))); b = json.load(open(os.path.join(F, "test_fp16.json")))

def kl_top(p, q):
    """KL(p||q) over the union of both top-20 lists; tokens missing from a list get that list's lowest logprob (upper-bound style)."""
    keys = set(p) | set(q)
    pf, qf = min(p.values()), min(q.values())
    P = {k: math.exp(p.get(k, pf)) for k in keys}; Q = {k: math.exp(q.get(k, qf)) for k in keys}
    sp, sq = sum(P.values()), sum(Q.values())
    return sum((P[k] / sp) * math.log((P[k] / sp) / (Q[k] / sq)) for k in keys if P[k] > 0)

kls, top1, first_div, npos = [], [], [], 0
for x, y in zip(a["probes"], b["probes"]):
    n = min(len(x["tokens"]), len(y["tokens"]))
    div = n
    for i in range(n):
        if x["top"][i] and y["top"][i]:
            kls.append(kl_top(x["top"][i], y["top"][i]))
            top1.append(max(x["top"][i], key=x["top"][i].get) == max(y["top"][i], key=y["top"][i].get))
            npos += 1
        if x["tokens"][i] != y["tokens"][i]:
            div = i; break
    first_div.append(div)
same32 = sum(1 for x, y in zip(a["probes"], b["probes"]) if x["tokens"] == y["tokens"])
out = {"probe_prompts": len(a["probes"]), "positions": npos, "mean_kl": st.mean(kls), "p99_kl": sorted(kls)[int(0.99 * len(kls))],
       "max_kl": max(kls), "top1_agree_pct": 100 * sum(top1) / len(top1), "identical_32tok_greedy_pct": 100 * same32 / len(a["probes"])}

def spd(t):
    pre = {}
    for r in t["prefill"]:
        k = round(r["prompt_tokens"], -3); pre[k] = max(pre.get(k, 0), r["tps"])
    dec = st.mean(r["tps"] for r in t["decode"])
    acc = sum(r["accept"] for r in t["decode"]) / max(1, sum(r["drafted"] for r in t["decode"]))
    return pre, dec, acc
for name, t in (("bf16", a), ("fp16", b)):
    pre, dec, acc = spd(t)
    out[name] = {"prefill_best_tps": pre, "decode_mean_tps": round(dec, 1), "decode_runs": [r["tps"] for r in t["decode"]],
                 "mtp_accept_pct": round(100 * acc, 1), "peak_memory_GB": round(t["peak_memory_bytes"] / 1e9, 2),
                 "sanity_ok": all(s["ok"] for s in t["sanity"])}

def mcnemar(b_, c_):
    n = b_ + c_
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b_, c_) + 1)) / 2 ** n)
sys.path.insert(0, os.path.join(EV, "harness"))
res = {}
for run in ("fp16_subset", "pi_rerun_subset"):
    res[run] = json.load(open(os.path.join(EV, "runs", run, "graded.json")))["results"]
full = json.load(open(os.path.join(EV, "runs/pi/graded.json")))["results"]
ids = set(json.load(open(os.path.join(EV, "subset_fp16.json"))))
def flat(r):
    d = {}
    for s, v in r.items():
        if s.startswith("_"): continue
        for i, ok in v.items():
            if i in ids: d[(("bfcl" if s.startswith("BFCL") else "ifeval"), i)] = ok
    return d
fp, bf, bf0 = flat(res["fp16_subset"]), flat(res["pi_rerun_subset"]), flat(full)
for suite in ("bfcl", "ifeval"):
    for nm, other in (("bf16_rerun", bf), ("bf16_full_run", bf0)):
        keys = [k for k in fp if k[0] == suite and k in other]
        b_ = sum(other[k] and not fp[k] for k in keys); c_ = sum(fp[k] and not other[k] for k in keys)
        out[f"{suite}_fp16_vs_{nm}"] = {"n": len(keys), "fp16_pct": round(100 * sum(fp[k] for k in keys) / len(keys), 2),
            "bf16_pct": round(100 * sum(other[k] for k in keys) / len(keys), 2), "bf16_only": b_, "fp16_only": c_, "p": mcnemar(b_, c_)}
    keys = [k for k in bf if k[0] == suite and k in bf0]
    out[f"{suite}_noise_bf16_rerun_vs_full"] = {"n": len(keys), "flips": sum(bf[k] != bf0[k] for k in keys)}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(F, "fp16_summary.json"), "w"), indent=1)
