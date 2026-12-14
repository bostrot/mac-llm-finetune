"""Benchmark one oMLX model: decode tok/s, prefill tok/s, MTP acceptance, agent/tool tasks.
usage: bench.py MODEL OUT_JSON
env: OMLX_BASE_URL (default http://127.0.0.1:8000), OMLX_API_KEY,
     OMLX_LOG (server log with the MTP accept lines, default ~/.omlx/logs/server.log),
     BENCH_PREFILL_FILE (text used for the prefill prompts, default: the .py files of this repo)
"""
import json, os, re, sys, time, uuid, urllib.request

MODEL, OUTP = sys.argv[1], sys.argv[2]
KEY = os.environ.get("OMLX_API_KEY", "")
LOG = os.path.expanduser(os.environ.get("OMLX_LOG", "~/.omlx/logs/server.log"))
URL = os.environ.get("OMLX_BASE_URL", "http://127.0.0.1:8000").rstrip("/") + "/v1/chat/completions"
SAMP = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 0.0}

def call(body, timeout=900):
    body = {"model": MODEL, **body}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
        "X-oMLX-Cache-Store": "off"})
    off = os.path.getsize(LOG) if os.path.exists(LOG) else 0
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.load(r)
    wall = time.time() - t
    time.sleep(0.3)
    new = ""
    if os.path.exists(LOG):
        with open(LOG, "rb") as f:
            f.seek(off); new = f.read().decode(errors="replace")
    acc = [tuple(map(int, m)) for m in re.findall(r"MTP\[\d+\].*? accept=(\d+)/(\d+)", new)]
    tpc = [float(x) for x in re.findall(r"tok/cycle=([\d.]+)", new)]
    return d, wall, acc, tpc

def nothink(extra=None):
    return {"chat_template_kwargs": {"enable_thinking": False}, **(extra or {})}

res = {"model": MODEL, "decode": [], "prefill": [], "tools": []}

# ---------- decode ----------
DECODE = [
    ("prose", "Explain how TCP congestion control works (slow start, congestion avoidance, fast retransmit) in about 400 words."),
    ("code", "Write a complete Python module implementing an LRU cache with TTL expiry, thread safety and unit tests using unittest. Code only."),
    ("json", "Return a JSON array of 15 fictional employees, each with id, name, email, department, start_date (ISO), skills (array of 3 strings) and manager_id. JSON only."),
]
for name, p in DECODE:
    d, wall, acc, tpc = call({"messages": [{"role": "user", "content": p}], "max_tokens": 600, **SAMP, **nothink()})
    u = d["usage"]
    a = sum(x[0] for x in acc); b = sum(x[1] for x in acc)
    res["decode"].append({"name": name, "gen_tok": u["completion_tokens"], "gen_tps": u.get("generation_tokens_per_second"),
                          "accept": a, "drafted": b, "tok_per_cycle": tpc[-1] if tpc else None})
    print("decode", res["decode"][-1], flush=True)

# thinking run (how it is served by default)
d, wall, acc, tpc = call({"messages": [{"role": "user", "content": "A train leaves at 09:40 and arrives at 13:05 with a 25 minute stop. What is the pure driving time? Then write a bash one-liner that prints it."}],
                          "max_tokens": 1500, **SAMP})
u = d["usage"]; a = sum(x[0] for x in acc); b = sum(x[1] for x in acc)
res["decode"].append({"name": "thinking", "gen_tok": u["completion_tokens"], "gen_tps": u.get("generation_tokens_per_second"),
                      "accept": a, "drafted": b, "tok_per_cycle": tpc[-1] if tpc else None})
print("decode", res["decode"][-1], flush=True)

# ---------- prefill ----------
if os.environ.get("BENCH_PREFILL_FILE"):
    src = open(os.environ["BENCH_PREFILL_FILE"]).read()
else:
    import glob
    root = os.path.dirname(os.path.abspath(__file__))
    src = "".join(open(p).read() for p in sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True)))
for target_chars in (8000, 32000):
    for rep in range(2):
        text = f"[{uuid.uuid4()}]\n" + src[:target_chars]
        d, wall, acc, tpc = call({"messages": [{"role": "user", "content": text + "\n\nSummarize this code in one sentence."}], "max_tokens": 8, **SAMP, **nothink()})
        u = d["usage"]
        res["prefill"].append({"prompt_tok": u["prompt_tokens"], "prefill_tps": u.get("prompt_tokens_per_second"), "ttft": u.get("time_to_first_token")})
        print("prefill", res["prefill"][-1], flush=True)

# ---------- agent / tool tasks (temperature 0, no thinking) ----------
def fn(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": req}}}
WEATHER = fn("get_weather", "Get current weather for a city", {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"])
READ = fn("read", "Read a file from the workspace", {"path": {"type": "string"}}, ["path"])
EDIT = fn("edit", "Replace an exact text span in a file. oldText must match the file exactly.", {"path": {"type": "string"}, "oldText": {"type": "string"}, "newText": {"type": "string"}}, ["path", "oldText", "newText"])
BASH = fn("bash", "Run a shell command in the workspace and return stdout", {"command": {"type": "string"}}, ["command"])
EMAIL = fn("send_email", "Send an email", {"to": {"type": "array", "items": {"type": "string"}}, "subject": {"type": "string"}, "body": {"type": "string"}}, ["to", "subject", "body"])
EVENT = fn("create_event", "Create a calendar event", {"title": {"type": "string"}, "date": {"type": "string", "description": "YYYY-MM-DD"}, "start_time": {"type": "string", "description": "HH:MM 24h"}, "duration_minutes": {"type": "integer"}}, ["title", "date", "start_time", "duration_minutes"])
FILE = "def calc_total(items):\n    total = 0\n    for it in items:\n        total += it.price * it.qty\n    return total\n"

def calls(d):
    m = d["choices"][0]["message"]; out = []
    for c in m.get("tool_calls") or []:
        try: args = json.loads(c["function"]["arguments"])
        except Exception: args = None
        out.append((c["function"]["name"], args))
    return out, (m.get("content") or "")

TASKS = [
    ("single_enum", [{"role": "user", "content": "What's the weather in Lisbon right now, in celsius?"}], [WEATHER, BASH],
     lambda c, t: len(c) == 1 and c[0][0] == "get_weather" and c[0][1] and "lisbon" in c[0][1].get("city", "").lower() and c[0][1].get("unit") == "celsius"),
    ("parallel", [{"role": "user", "content": "Get the current weather for both Lisbon and Oslo."}], [WEATHER],
     lambda c, t: len(c) == 2 and {x[1].get("city", "").lower() for x in c if x[1]} >= {"lisbon", "oslo"}),
    ("irrelevance", [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}], [WEATHER, EMAIL],
     lambda c, t: len(c) == 0 and "391" in t),
    ("choose_tool", [{"role": "user", "content": "List all TODO comments in the src/ directory of the workspace."}], [WEATHER, READ, BASH, EMAIL],
     lambda c, t: len(c) >= 1 and c[0][0] == "bash" and "todo" in (c[0][1] or {}).get("command", "").lower()),
    ("array_args", [{"role": "user", "content": "Email team@example.com and ops@example.com with subject 'Standup moved' saying the standup moves to 10:30 tomorrow."}], [EMAIL, EVENT],
     lambda c, t: len(c) == 1 and c[0][0] == "send_email" and sorted(c[0][1].get("to", [])) == ["ops@example.com", "team@example.com"] and "standup" in c[0][1].get("subject", "").lower()),
    ("typed_args", [{"role": "user", "content": "Put 'Dentist' in my calendar on 2026-12-14 at 3pm for 45 minutes."}], [EMAIL, EVENT],
     lambda c, t: len(c) == 1 and c[0][0] == "create_event" and c[0][1].get("date") == "2026-12-14" and c[0][1].get("start_time") == "15:00" and c[0][1].get("duration_minutes") == 45),
    ("edit_exact", [{"role": "user", "content": "In app/cart.py rename the function calc_total to compute_total. Only that line."},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": "app/cart.py"})}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": FILE}], [READ, EDIT, BASH],
     lambda c, t: len(c) >= 1 and c[0][0] == "edit" and c[0][1].get("oldText", "") in FILE and "def calc_total" in c[0][1].get("oldText", "") and "def compute_total" in c[0][1].get("newText", "")),
    ("use_result", [{"role": "user", "content": "How warm is it in Lisbon?"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Lisbon"})}}]},
                    {"role": "tool", "tool_call_id": "c2", "content": json.dumps({"city": "Lisbon", "temp_c": 7.5, "condition": "light rain"})}], [WEATHER],
     lambda c, t: len(c) == 0 and "7.5" in t and "rain" in t.lower()),
    ("multi_step_plan", [{"role": "user", "content": "Run the test suite with pytest -q and tell me if it passes."}], [READ, EDIT, BASH],
     lambda c, t: len(c) >= 1 and c[0][0] == "bash" and "pytest" in (c[0][1] or {}).get("command", "")),
    ("no_hallucinated_tool", [{"role": "user", "content": "Book me a flight to Rome next Friday."}], [WEATHER, EMAIL],
     lambda c, t: all(x[0] in ("get_weather", "send_email") for x in c) and not any(x[0] == "send_email" for x in c)),
]
for name, msgs, tools, check in TASKS:
    for mode in ("nothink", "think"):
        body = {"messages": msgs, "tools": tools, "max_tokens": 2500 if mode == "think" else 400, "temperature": 0.0}
        if mode == "nothink": body.update(nothink())
        d, wall, acc, tpc = call(body)
        c, t = calls(d)
        try: ok = bool(check(c, t))
        except Exception: ok = False
        res["tools"].append({"task": name, "mode": mode, "pass": ok, "calls": c, "text": t[:200], "wall": round(wall, 2),
                             "gen_tok": d["usage"]["completion_tokens"]})
        print("tool", name, mode, ok, c, t[:80].replace("\n", " "), flush=True)

json.dump(res, open(OUTP, "w"), indent=1)
