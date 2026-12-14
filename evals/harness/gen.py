"""Generate model outputs for BFCL v3 (7 splits), IFEval-541, HumanEval+, MBPP+ (author's 200), MATH-500 (first 200).
Resumable: appends one JSON line per item to OUT/<suite>.jsonl and skips ids already present.
usage: gen.py MODEL OUT_DIR SUITE[,SUITE...]   (suites: bfcl ifeval humaneval mbpp math gpqa)
Settings follow the LoRA author's runs: temperature 0.0, thinking off, stock chat template (server side).

env: OMLX_BASE_URL (default http://127.0.0.1:8000), OMLX_API_KEY
     EVALS_DATA  folder with math500_test.jsonl and gpqa/gpqa_diamond.csv (default: ../data next to this folder)
     BFCL_IDS    optional JSON with the item ids to run per split ({"splits": {"BFCL_v3_<split>": {"items": [{"id": ...}]}}});
                 without it every item of the 7 splits is used
     MBPP_IDS    optional JSON with the MBPP+ subset ({"mbpp_plus": {"items": [{"id": ...}]}}); default: all MBPP+ tasks
     THINK       "effort:budget", e.g. "medium:4096", turns thinking on
     SUBSET, LIMIT, EVICT  see the code
"""
import json, os, sys, time, threading, urllib.request, concurrent.futures as cf
sys.path.insert(0, os.path.dirname(__file__))
import bfcl_shim  # noqa: F401  (stubs provider SDKs)
from bfcl_eval.utils import load_dataset_entry
from bfcl_eval.model_handler.utils import convert_to_tool
from bfcl_eval.constants.enums import ModelStyle
from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI

MODEL, OUT, SUITES = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
EVALS = os.path.dirname(HERE)
DATA = os.environ.get("EVALS_DATA", os.path.join(EVALS, "data"))
KEY = os.environ.get("OMLX_API_KEY", "")
BASE = os.environ.get("OMLX_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
URL = BASE + "/v1/chat/completions"
WORKERS = 2
THINK = os.environ.get("THINK", "")

def chat(messages, max_tokens, tools=None):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False}}
    if THINK:  # THINK="effort:budget", e.g. "medium:4096": thinking on, bounded; answer budget unchanged
        eff, bud = THINK.split(":")
        body["chat_template_kwargs"] = {"enable_thinking": True}
        body["reasoning_effort"] = eff; body["thinking_budget"] = int(bud)
        body["max_tokens"] = max_tokens + int(bud)
    if tools: body["tools"] = tools
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {KEY}", "Content-Type": "application/json", "X-oMLX-Cache-Store": "off"})
    last = None
    for attempt in range(4):
        try:
            t = time.time()
            with urllib.request.urlopen(req, timeout=1200) as r:
                d = json.load(r)
            ch = d["choices"][0]
            return {"content": ch["message"].get("content"), "tool_calls": ch["message"].get("tool_calls"),
                    "reasoning_tokens": (d["usage"].get("completion_tokens_details") or {}).get("reasoning_tokens"),
                    "finish_reason": ch.get("finish_reason"), "completion_tokens": d["usage"]["completion_tokens"],
                    "prompt_tokens": d["usage"]["prompt_tokens"], "sec": round(time.time() - t, 2)}
        except Exception as e:
            last = repr(e)[:300]
            if getattr(e, "code", None) == 507 and os.environ.get("EVICT"):   # another model got loaded (out of memory): unload it again
                for path in (f"/admin/api/models/{os.environ['EVICT']}/unload", f"/admin/api/models/{MODEL}/load"):
                    try: urllib.request.urlopen(urllib.request.Request(BASE + path, data=b"", method="POST",
                                                headers={"Authorization": f"Bearer {KEY}"}), timeout=900).read()
                    except Exception: pass
            time.sleep(5 * (attempt + 1))
    return {"error": last}

def run(suite, items):
    """items: list of (id, fn) where fn() -> record dict."""
    path = os.path.join(OUT, f"{suite}.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            r = json.loads(l)
            if "error" not in r: done.add(r["id"])
    if os.environ.get("SUBSET"):
        keep = set(json.load(open(os.environ["SUBSET"])))
        items = [(i, f) for i, f in items if i in keep]
    if os.environ.get("LIMIT"): items = items[:int(os.environ["LIMIT"])]
    todo = [(i, f) for i, f in items if i not in done]
    print(f"{suite}: {len(items)} items, {len(todo)} to do", flush=True)
    lock = threading.Lock(); t0 = time.time(); n = 0
    with open(path, "a") as fh, cf.ThreadPoolExecutor(WORKERS) as ex:
        futs = {ex.submit(f): i for i, f in todo}
        for fu in cf.as_completed(futs):
            rec = fu.result(); rec["id"] = futs[fu]
            with lock:
                fh.write(json.dumps(rec) + "\n"); fh.flush(); n += 1
                if n % 50 == 0: print(f"  {suite} {n}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
    print(f"{suite}: done in {time.time()-t0:.0f}s", flush=True)

author = json.load(open(os.environ["BFCL_IDS"]))["splits"] if os.environ.get("BFCL_IDS") else None
guard = None
if os.environ.get("MBPP_IDS"):
    guard = json.load(open(os.environ["MBPP_IDS"])); guard = guard.get("splits", guard)
BFCL_SPLITS = ["live_simple", "live_parallel", "live_parallel_multiple", "parallel", "parallel_multiple", "irrelevance", "live_irrelevance"]

if "bfcl" in SUITES:
    items = []
    for s in BFCL_SPLITS:
        ids = {x["id"] for x in author["BFCL_v3_" + s]["items"]} if author else None
        for e in load_dataset_entry(s):
            if ids is not None and e["id"] not in ids: continue
            tools = convert_to_tool(e["function"], GORILLA_TO_OPENAPI, ModelStyle.OPENAI_COMPLETIONS)
            for t, f in zip(tools, e["function"]):  # keep original (dotted) names, as in the author's outputs
                t["function"]["name"] = f["name"]
            msgs = e["question"][0]
            items.append((e["id"], (lambda m=msgs, t=tools: chat(m, 1024, t))))
    run("bfcl", items)

if "ifeval" in SUITES:
    rows = [json.loads(l) for l in open(os.path.join(HERE, "instruction_following_eval/data/input_data.jsonl"))]
    run("ifeval", [(str(r["key"]), (lambda p=r["prompt"]: chat([{"role": "user", "content": p}], 2048))) for r in rows])

INSTR = "Please provide a self-contained Python script that solves the following problem in a markdown code block:\n```\n{}\n```"
if "humaneval" in SUITES:
    from evalplus.data import get_human_eval_plus
    probs = get_human_eval_plus()
    run("humaneval", [(k, (lambda p=v["prompt"]: chat([{"role": "user", "content": INSTR.format(p.strip())}], 2048))) for k, v in probs.items()])
if "mbpp" in SUITES:
    from evalplus.data import get_mbpp_plus
    probs = get_mbpp_plus()
    ids = [f"Mbpp/{x['id']}" for x in guard["mbpp_plus"]["items"]] if guard else list(probs)
    run("mbpp", [(k, (lambda p=probs[k]["prompt"]: chat([{"role": "user", "content": INSTR.format(p.strip())}], 2048))) for k in ids])
if "math" in SUITES:
    rows = [json.loads(l) for l in open(os.path.join(DATA, "math500_test.jsonl"))][:200]
    run("math", [(f"math_{i}", (lambda p=r["problem"]: chat([{"role": "user", "content": p + "\n\nPlease reason step by step, and put your final answer within \\boxed{}."}], 4096))) for i, r in enumerate(rows)])

def gpqa_rows():
    """GPQA-Diamond, dataset order (gpqa_0..197); choices shuffled with a fixed per-question seed (simple-evals style)."""
    import csv, random
    rows = list(csv.DictReader(open(os.path.join(DATA, "gpqa/gpqa_diamond.csv"))))
    out = []
    for i, r in enumerate(rows):
        ch = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        perm = list(range(4)); random.Random(i).shuffle(perm)
        opts = [ch[p].strip() for p in perm]; gold = "ABCD"[perm.index(0)]
        q = ("Answer the following multiple choice question. The last line of your response should be of the following format: "
             "'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.\n\n"
             + r["Question"].strip() + "\n\n" + "\n".join(f"{L}) {o}" for L, o in zip("ABCD", opts)))
        out.append((f"gpqa_{i}", q, gold))
    return out
if "gpqa" in SUITES:
    run("gpqa", [(i, (lambda p=q: chat([{"role": "user", "content": p}], 4096))) for i, q, g in gpqa_rows()])
