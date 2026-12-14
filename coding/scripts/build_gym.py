"""Resolved SWE-Gym runs (swegym_gen.py outputs) -> traj samples for prep_sft.py (kind=traj).
usage: build_gym.py OUT.jsonl RUNDIR...
"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from commit_lib import SECRET
from agent import TOOLS, SYS
out, dirs = sys.argv[1], sys.argv[2:]
n = {"runs": 0, "resolved": 0, "secret": 0, "kept": 0, "dup": 0}
best = {}   # one trajectory per instance: the shortest resolved one
if True:
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.json"))):
            if p.endswith(".traj.json"): continue
            r = json.load(open(p)); n["runs"] += 1
            tp = p[:-5] + ".traj.json"
            if not r.get("resolved") or not os.path.exists(tp): continue
            n["resolved"] += 1
            t = json.load(open(tp))
            if t["stats"].get("stop") not in ("done", "max_turns", "context"): continue
            t["messages"][0] = {"role": "system", "content": SYS}   # generation-time guidance removed (context distillation)
            txt = json.dumps(t["messages"])
            if SECRET.search(txt): n["secret"] += 1; continue
            if r["id"] in best: n["dup"] += 1
            if r["id"] not in best or len(t["messages"]) < len(best[r["id"]]["messages"]):
                best[r["id"]] = {"id": "gym:" + r["id"], "kind": "traj", "messages": t["messages"], "tools": TOOLS}
with open(out, "w") as f:
    for v in best.values(): f.write(json.dumps(v) + "\n")
n["kept"] = len(best)
print(json.dumps(n))
