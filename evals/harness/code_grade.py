"""Sanitize + evalplus-evaluate one suite. usage: code_grade.py RUN_DIR SUITE(humaneval|mbpp) -> prints JSON {task_id: bool}"""
import json, os, sys, subprocess
from evalplus.sanitize import sanitize
from evalplus.data import get_human_eval_plus, get_mbpp_plus
run, suite = os.path.abspath(sys.argv[1]), sys.argv[2]
probs = get_human_eval_plus() if suite == "humaneval" else get_mbpp_plus()
g = {}
for l in open(os.path.join(run, f"{suite}.jsonl")):
    r = json.loads(l); g[r["id"]] = r
samples = os.path.join(run, f"{suite}_samples.jsonl")
with open(samples, "w") as fh:
    for k in probs:  # evalplus expects every task; missing ones get an empty solution and are ignored below
        code = sanitize((g.get(k) or {}).get("content") or "", probs[k]["entry_point"]) if k in g else ""
        fh.write(json.dumps({"task_id": k, "solution": code}) + "\n")
rp = samples.replace(".jsonl", "_eval_results.json")
if os.path.exists(rp): os.remove(rp)
subprocess.run([sys.executable, "-m", "evalplus.evaluate", "--dataset", suite, "--samples", samples, "--i-just-wanna-run"],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=run, env={**os.environ, "EVALPLUS_MAX_MEMORY_BYTES": "-1"})
ev = json.load(open(rp))["eval"]
print(json.dumps({k: ev[k][0]["base_status"] == "pass" and ev[k][0]["plus_status"] == "pass" for k in g}))
