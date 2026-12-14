"""commitpackft (permissive-licence rows only) -> read_file -> edit_file -> summary trajectories, same tools as agent.py.
usage: build_commitpack.py RAW_DIR OUT.jsonl   (RAW_DIR holds commitpackft <lang>.jsonl files: python, typescript, shell, dart)
"""
import json, random, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from commit_lib import TOOLS, SYS, hunks_to_edits, SECRET
RAW, OUT = sys.argv[1], sys.argv[2]
QUOTA = {"python": 200, "typescript": 90, "shell": 60, "dart": 60}
OK_LIC = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0"}
rnd = random.Random(0); rows = []
for lang, q in QUOTA.items():
    cand = []
    for l in open(f"{RAW}/{lang}.jsonl"):
        x = json.loads(l)
        if x["license"] not in OK_LIC or x["old_file"] != x["new_file"]: continue
        o, n = x["old_contents"], x["new_contents"]
        if not (300 < len(o) < 15000) or o == n or len(x["message"]) < 25: continue
        if SECRET.search(o + n): continue
        cand.append(x)
    rnd.shuffle(cand); k = 0
    for x in cand:
        if k >= q: break
        ed = hunks_to_edits(x["old_contents"], x["new_contents"])
        if not ed or sum(len(a) + len(b) for a, b in ed) > 3000: continue
        msgs = [{"role": "system", "content": SYS},
                {"role": "user", "content": f"Make this change in the repository:\n\n{x['message'].strip()}"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": x["old_file"]})}}]},
                {"role": "tool", "tool_call_id": "c1", "content": x["old_contents"]}]
        for i, (a, b) in enumerate(ed):
            msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"e{i}", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": x["old_file"], "old_string": a, "new_string": b}, ensure_ascii=False)}}]})
            msgs.append({"role": "tool", "tool_call_id": f"e{i}", "content": "OK"})
        subj = x["subject"].strip().rstrip(".")
        msgs.append({"role": "assistant", "content": f"Done: {subj[0].lower() + subj[1:]}. Changed {x['old_file']}."})
        rows.append({"id": f"cpft_{lang}_{x['commit'][:10]}", "license": x["license"], "repo": x["repos"].split(",")[0], "tools": TOOLS, "messages": msgs})
        k += 1
    print(lang, k, file=sys.stderr)
with open(OUT, "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows))
