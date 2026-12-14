"""Paired comparison base vs Pi (our MLX builds), optionally next to the LoRA author's GGUF numbers.
usage: compare.py EVALS_DIR -> reads EVALS_DIR/runs/{base,pi}/graded.json, prints a markdown table,
       writes EVALS_DIR/summary.json
env: AUTHOR_DIR  optional folder with the LoRA author's published per-item JSON files
                 (v40_pi_lora_ud_iq4_xs_bfcl_ifeval_2361.json, stock_ud_iq4_xs_bfcl_ifeval_2361.json,
                 stock_ud_iq4_xs_guardrails_762.json); without it the author column stays empty.
"""
import json, os, sys
from math import comb

E = sys.argv[1]
base = json.load(open(os.path.join(E, "runs/base/graded.json")))
pi = json.load(open(os.path.join(E, "runs/pi/graded.json")))
AU = os.environ.get("AUTHOR_DIR")
au_pi = au_st = g_st = {}
if AU:
    au_pi = json.load(open(os.path.join(AU, "v40_pi_lora_ud_iq4_xs_bfcl_ifeval_2361.json")))["splits"]
    au_st = json.load(open(os.path.join(AU, "stock_ud_iq4_xs_bfcl_ifeval_2361.json")))["splits"]
    g_st = json.load(open(os.path.join(AU, "stock_ud_iq4_xs_guardrails_762.json"))); g_st = g_st.get("splits", g_st)
# author's v4.0 guardrail numbers are only in the README table (v4 per-item guardrail JSON not published)
AU_V4_GUARD = {"humaneval_plus": 89.02, "mbpp_plus": 77.50, "math500": 79.00}

def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)

ORDER = ["BFCL_v3_live_simple", "BFCL_v3_live_parallel", "BFCL_v3_live_parallel_multiple", "BFCL_v3_parallel",
         "BFCL_v3_parallel_multiple", "BFCL_v3_irrelevance", "BFCL_v3_live_irrelevance", "ifeval_full_541",
         "humaneval_plus", "mbpp_plus", "math500", "gpqa_diamond"]
GROUPS = {"BFCL v3 total (7 splits)": ORDER[:7], "BFCL + IFEval (tool + instruction)": ORDER[:8],
          "Guardrails (HumanEval+, MBPP+, MATH-500 first 200)": ORDER[8:11]}

def author_pct(split, which):
    if which == "stock":
        src = au_st if split in au_st else g_st
        return src[split]["score_pct"] if split in src else None
    if split in au_pi: return au_pi[split]["score_pct"]
    return AU_V4_GUARD.get(split) if AU else None

rows, summ = [], {}
def row(name, keys):
    both = bo = po = neither = 0; n = 0
    for k in keys:
        rb, rp = base["results"].get(k, {}), pi["results"].get(k, {})
        for i in rb.keys() & rp.keys():
            n += 1; x, y = rb[i], rp[i]
            both += x and y; bo += x and not y; po += y and not x; neither += (not x) and (not y)
    if n == 0: return
    bp, pp = 100 * (both + bo) / n, 100 * (both + po) / n
    rec = {"n": n, "base_pct": round(bp, 2), "pi_pct": round(pp, 2), "delta": round(pp - bp, 2), "both": both,
           "base_only": bo, "pi_only": po, "neither": neither, "mcnemar_p": mcnemar(bo, po)}
    if len(keys) == 1:
        rec["author_stock"] = author_pct(keys[0], "stock"); rec["author_v4"] = author_pct(keys[0], "pi")
    summ[name] = rec
    a = f"{rec.get('author_stock'):.2f} → {rec.get('author_v4'):.2f}" if rec.get("author_stock") is not None and rec.get("author_v4") is not None else ""
    rows.append(f"| {name} | {n} | {bp:.2f}% | {pp:.2f}% | {pp-bp:+.2f} | {bo} / {po} | {rec['mcnemar_p']:.2e} | {a} |")

for k in ORDER: row(k, [k])
for g, ks in GROUPS.items(): row(g, ks)
inst_b, inst_p = base["results"].get("_ifeval_inst", {}), pi["results"].get("_ifeval_inst", {})
if inst_b:
    ib = sum(sum(v) for v in inst_b.values()) / sum(len(v) for v in inst_b.values())
    ip = sum(sum(v) for v in inst_p.values()) / sum(len(v) for v in inst_p.values())
    summ["ifeval_inst_strict"] = {"base_pct": round(100 * ib, 2), "pi_pct": round(100 * ip, 2)}
print("| Benchmark | N | Base oQ4e-mtp | Pi-v4 oQ4e-mtp | Δ | Base-only / Pi-only | McNemar p | Author GGUF stock → v4 (UD-IQ4_XS) |")
print("|---|---:|---:|---:|---:|---:|---:|---|")
print("\n".join(rows))
if inst_b: print(f"\nIFEval instruction-level strict: base {100*ib:.2f}%, Pi {100*ip:.2f}%")
summ["_meta"] = {"base": base["meta"], "pi": pi["meta"]}
json.dump(summ, open(os.path.join(E, "summary.json"), "w"), indent=1)
