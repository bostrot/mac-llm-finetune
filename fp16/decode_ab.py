"""Decode-speed A/B: 8 prompts x 3 reps, temp 0, 512 tokens, MTP on, thinking off. usage: decode_ab.py MODEL OUT_JSON
env: OMLX_BASE_URL (default http://127.0.0.1:8000), OMLX_API_KEY, OMLX_LOG (default ~/.omlx/logs/server.log)"""
import json, os, re, sys, time, urllib.request
MODEL, OUT = sys.argv[1], sys.argv[2]
KEY = os.environ.get("OMLX_API_KEY", "")
BASE = os.environ.get("OMLX_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
LOG = os.path.expanduser(os.environ.get("OMLX_LOG", "~/.omlx/logs/server.log"))
P = ["Explain how TCP congestion control works (slow start, congestion avoidance, fast retransmit) in about 400 words.",
     "Write a complete Python module implementing an LRU cache with TTL expiry, thread safety and unit tests using unittest. Code only.",
     "Return a JSON array of 15 fictional employees, each with id, name, email, department, start_date (ISO), skills (array of 3 strings) and manager_id. JSON only.",
     "Write a bash script that backs up a directory with rsync, rotates 7 daily snapshots with hard links, and logs to syslog.",
     "Explain the difference between processes and threads, with examples in Rust.",
     "Erkläre auf Deutsch in etwa 300 Wörtern, wie ein Compiler funktioniert.",
     "Write a SQL schema for a library system (books, authors, members, loans) with indexes and three example queries.",
     "Summarize the causes and consequences of the 2008 financial crisis in about 350 words."]
res = []
for rep in range(3):
    for i, p in enumerate(P):
        body = {"model": MODEL, "messages": [{"role": "user", "content": p}], "max_tokens": 512, "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
              headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json", "X-oMLX-Cache-Store": "off"})
        off = os.path.getsize(LOG) if os.path.exists(LOG) else 0
        with urllib.request.urlopen(req, timeout=600) as r: d = json.load(r)
        time.sleep(0.3)
        new = open(LOG, "rb").read()[off:].decode(errors="replace") if os.path.exists(LOG) else ""
        acc = [tuple(map(int, m)) for m in re.findall(r"MTP\[\d+\].*? accept=(\d+)/(\d+)", new)]
        u = d["usage"]
        res.append({"i": i, "rep": rep, "tok": u["completion_tokens"], "tps": u["generation_tokens_per_second"],
                    "accept": sum(a for a, b in acc), "drafted": sum(b for a, b in acc)})
        print(res[-1], flush=True)
json.dump(res, open(OUT, "w"))
