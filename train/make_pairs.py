"""Build DPO pairs from sample_if.py output: chosen = a fully-passing sample that ended normally, rejected = a failing
sample (fewest constraints met). Among candidates, pick the chosen/rejected combination with the closest lengths,
so length alone does not separate them.
usage: make_pairs.py POOL.jsonl[,POOL2.jsonl] SAMPLES.jsonl OUT.jsonl [--max N]
"""
import json, sys, collections, random
pools, samples, out = sys.argv[1].split(","), sys.argv[2], sys.argv[3]
PARTIAL = "--partial" in sys.argv
MAX = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else 10**9
rows = {}
for p in pools:
    for l in open(p): r = json.loads(l); rows[r["id"]] = r
by = collections.defaultdict(list)
for l in open(samples):
    x = json.loads(l)
    if "error" not in x and x.get("text"): by[x["id"]].append(x)
pairs = []
for i, v in by.items():
    good = [x for x in v if x["ok"] == x["total"] and x["finish"] == "stop"]
    bad = [x for x in v if x["ok"] < x["total"]]
    if (not good or not bad) and PARTIAL:   # both fail: prefer the one meeting strictly more constraints
        fin = [x for x in v if x["finish"] == "stop"]
        if fin:
            top = max(x["ok"] / x["total"] for x in fin)
            good = [x for x in fin if x["ok"] / x["total"] == top]
            bad = [x for x in v if x["ok"] / x["total"] < top]
    if not good or not bad: continue
    worst = min(x["ok"] / x["total"] for x in bad); bad = [x for x in bad if x["ok"] / x["total"] == worst]
    c, r = min(((c, r) for c in good for r in bad), key=lambda cr: abs(len(cr[0]["text"]) - len(cr[1]["text"])))
    pairs.append({"id": i, "prompt": rows[i]["prompt"], "chosen": c["text"], "rejected": r["text"], "kind": rows[i]["kind"],
                  "lang": rows[i].get("lang", "en"), "rej_score": worst})
random.Random(0).shuffle(pairs); pairs = pairs[:MAX]
with open(out, "w") as f:
    for p in pairs: f.write(json.dumps(p, ensure_ascii=False) + "\n")
c = collections.Counter((p["kind"], p["lang"]) for p in pairs)
print(json.dumps({"pairs": len(pairs), "by_source": {f"{k[0]}/{k[1]}": n for k, n in c.items()},
                  "mean_len_chosen": sum(len(p["chosen"]) for p in pairs) / max(1, len(pairs)),
                  "mean_len_rejected": sum(len(p["rejected"]) for p in pairs) / max(1, len(pairs))}))
