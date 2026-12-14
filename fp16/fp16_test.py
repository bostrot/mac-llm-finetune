"""FP16 vs BF16 Pi build: speed, memory, numeric sanity and next-token fidelity probes.
usage: fp16_test.py MODEL OUT_JSON
 - sanity: long prompts (8k, 32k) thinking off/on, vision, MTP (log) -> checks for NaN/garbage
 - speed: prefill 2k/8k/32k (2 runs, fresh nonce), decode prose/code/json 512 tok, MTP acceptance
 - memory: peak of oMLX memory_pressure.current_bytes sampled every 0.5 s
 - probes: 300 prompts, greedy 32 tokens with top-20 logprobs (for KL/top-1 vs the other build)
env: OMLX_BASE_URL (default http://127.0.0.1:8000), OMLX_API_KEY, OMLX_LOG (default ~/.omlx/logs/server.log)
     EVALS_DIR   the evals/ folder (default: ../evals next to this folder); needs harness/instruction_following_eval
     EVALS_DATA  folder with math500_test.jsonl (default: EVALS_DIR/data)
     EVALPLUS_PYTHON  interpreter with evalplus installed (default: this one)
     VISION_PNG  optional test image: a red and a blue shape plus the text "4711"; skipped if unset
     PREFILL_FILE optional long text for the prefill prompts (default: this repo's .py files)
"""
import json, os, re, sys, time, uuid, base64, threading, urllib.request, glob
MODEL, OUTP = sys.argv[1], sys.argv[2]
KEY = os.environ.get("OMLX_API_KEY", "")
BASE = os.environ.get("OMLX_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
LOG = os.path.expanduser(os.environ.get("OMLX_LOG", "~/.omlx/logs/server.log"))
EV = os.environ.get("EVALS_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evals"))
DATA = os.environ.get("EVALS_DATA", os.path.join(EV, "data"))
H = {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json", "X-oMLX-Cache-Store": "off"}

def post(body, timeout=1800):
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps({"model": MODEL, **body}).encode(), headers=H)
    off = os.path.getsize(LOG) if os.path.exists(LOG) else 0; t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r: d = json.load(r)
    wall = time.time() - t; time.sleep(0.3)
    new = ""
    if os.path.exists(LOG):
        with open(LOG, "rb") as f: f.seek(off); new = f.read().decode(errors="replace")
    acc = [tuple(map(int, m)) for m in re.findall(r"MTP\[\d+\].*? accept=(\d+)/(\d+)", new)]
    return d, wall, acc

peak = {"bytes": 0}; stop = False
def sampler():
    while not stop:
        try:
            req = urllib.request.Request(BASE + "/admin/api/stats", headers=H)
            with urllib.request.urlopen(req, timeout=10) as r:
                b = json.load(r)["active_models"]["memory_pressure"]["current_bytes"]
            peak["bytes"] = max(peak["bytes"], b)
        except Exception: pass
        time.sleep(0.5)
threading.Thread(target=sampler, daemon=True).start()

NT = {"chat_template_kwargs": {"enable_thinking": False}}
def filler_text(n):
    """Long, real-looking text for prefill prompts: PREFILL_FILE if set, else the .py files of this repo, repeated."""
    if os.environ.get("PREFILL_FILE"):
        t = open(os.environ["PREFILL_FILE"]).read()
    else:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        t = "".join(open(p).read() for p in sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True)))
    while len(t) < n: t += t
    return t

res = {"model": MODEL, "sanity": [], "prefill": [], "decode": [], "probes": []}
src = filler_text(130000)

def bad_text(t):
    return (t is None) or ("�" in t) or bool(re.search(r"(.)\1{40,}", t)) or ("nan" in t.lower() and "NaN" not in t)

# ---- sanity: long prompts, thinking on/off, vision ----
for chars in (32000, 128000):
    for think in (False, True):
        text = f"[{uuid.uuid4()}]\n" + src[:chars] + "\n\nWhat does this code base do? Answer in 3 sentences."
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": 1500 if think else 300, "temperature": 0.0}
        if not think: body.update(NT)
        d, wall, acc = post(body)
        c = d["choices"][0]["message"]; u = d["usage"]
        res["sanity"].append({"prompt_tokens": u["prompt_tokens"], "think": think, "completion_tokens": u["completion_tokens"],
                              "finish": d["choices"][0]["finish_reason"], "ok": not bad_text(c.get("content")),
                              "text": (c.get("content") or "")[:300], "reasoning_len": len(c.get("reasoning_content") or "")})
        print("sanity", res["sanity"][-1]["prompt_tokens"], think, res["sanity"][-1]["ok"], (c.get("content") or "")[:120].replace("\n", " "), flush=True)
if os.environ.get("VISION_PNG"):
    img = base64.b64encode(open(os.environ["VISION_PNG"], "rb").read()).decode()
    d, wall, acc = post({"messages": [{"role": "user", "content": [{"type": "text", "text": "Describe the shapes and colors and read the text exactly."},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + img}}]}], "max_tokens": 150, "temperature": 0.0, **NT})
    t = d["choices"][0]["message"]["content"]
    res["sanity"].append({"vision": True, "ok": ("4711" in t and "red" in t.lower() and "blue" in t.lower()), "text": t[:300]})
    print("vision", res["sanity"][-1]["ok"], t[:150].replace("\n", " "), flush=True)

# ---- prefill ----
for chars in (8000, 32000, 128000):
    for rep in range(2):
        text = f"[{uuid.uuid4()}]\n" + src[:chars] + "\n\nSummarize in one sentence."
        d, wall, acc = post({"messages": [{"role": "user", "content": text}], "max_tokens": 8, "temperature": 0.0, **NT})
        u = d["usage"]
        res["prefill"].append({"prompt_tokens": u["prompt_tokens"], "tps": u.get("prompt_tokens_per_second"), "ttft": u.get("time_to_first_token")})
        print("prefill", res["prefill"][-1], flush=True)

# ---- decode ----
for name, p in [("prose", "Explain how TCP congestion control works (slow start, congestion avoidance, fast retransmit) in about 400 words."),
                ("code", "Write a complete Python module implementing an LRU cache with TTL expiry, thread safety and unit tests using unittest. Code only."),
                ("json", "Return a JSON array of 15 fictional employees, each with id, name, email, department, start_date (ISO), skills (array of 3 strings) and manager_id. JSON only.")]:
    for rep in range(2):
        d, wall, acc = post({"messages": [{"role": "user", "content": p}], "max_tokens": 512, "temperature": 0.0, **NT})
        u = d["usage"]
        res["decode"].append({"name": name, "tok": u["completion_tokens"], "tps": u.get("generation_tokens_per_second"),
                              "accept": sum(a for a, b in acc), "drafted": sum(b for a, b in acc)})
        print("decode", res["decode"][-1], flush=True)

# ---- probes (greedy 32 tokens, top-20 logprobs) ----
probes = []
for l in list(open(os.path.join(EV, "harness/instruction_following_eval/data/input_data.jsonl")))[::5][:100]:
    probes.append(("ifeval", [{"role": "user", "content": json.loads(l)["prompt"]}], None))
for l in list(open(os.path.join(DATA, "math500_test.jsonl")))[200:300]:
    probes.append(("math", [{"role": "user", "content": json.loads(l)["problem"]}], None))
import subprocess
code = json.loads(subprocess.run([os.environ.get("EVALPLUS_PYTHON", sys.executable), "-c",
    "import json;from evalplus.data import get_mbpp_plus as g;d=g();print(json.dumps([v['prompt'] for k,v in list(d.items())[200:300]]))"],
    capture_output=True, text=True).stdout)
for p in code: probes.append(("code", [{"role": "user", "content": "Write a Python function for this task:\n" + p}], None))
for kind, msgs, tools in probes:
    d, wall, acc = post({"messages": msgs, "max_tokens": 32, "temperature": 0.0, "logprobs": True, "top_logprobs": 20, **NT})
    lp = (d["choices"][0].get("logprobs") or {}).get("content") or []
    res["probes"].append({"kind": kind, "tokens": [x["token"] for x in lp],
                          "top": [{t["token"]: t["logprob"] for t in x.get("top_logprobs", [])} for x in lp]})
print("probes", len(res["probes"]), flush=True)
stop = True; time.sleep(1)
res["peak_memory_bytes"] = peak["bytes"]
json.dump(res, open(OUTP, "w"))
print("peak GB", peak["bytes"] / 1e9)
