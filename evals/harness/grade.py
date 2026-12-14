"""Grade gen.py outputs with the official graders.
usage: grade.py RUN_DIR   -> writes RUN_DIR/graded.json  {suite_or_split: {id: bool}} (+ ifeval inst-level)
BFCL: bfcl_eval ast_checker (relevance: pass iff no function call). IFEval: google-research evaluation_lib strict.
HumanEval+/MBPP+: evalplus evaluate (base + plus tests). MATH: math_verify. GPQA: last "Answer: X" line.
env: EVALS_DATA (same as gen.py), EVALPLUS_PYTHON (interpreter with evalplus installed, default: this one).
IFEval needs Google's instruction_following_eval package next to this file (see README).
"""
import json, os, sys, subprocess, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bfcl_shim  # noqa
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker
from bfcl_eval.constants.enums import Language
from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry

RUN = os.path.abspath(sys.argv[1])
HERE = os.path.dirname(os.path.abspath(__file__))
EVALS = os.path.dirname(HERE)
DATA = os.environ.get("EVALS_DATA", os.path.join(EVALS, "data"))
EVALPLUS_PY = os.environ.get("EVALPLUS_PYTHON", sys.executable)
def load(s):
    p = os.path.join(RUN, f"{s}.jsonl")
    if not os.path.exists(p): return None
    out = {}
    for l in open(p):
        r = json.loads(l); out[r["id"]] = r
    return out
res = {}; meta = {}

def tokstats(name, recs):
    v = [r for r in recs.values() if "error" not in r]
    meta[name] = {"n": len(recs), "errors": len(recs) - len(v), "truncated": sum(r.get("finish_reason") == "length" for r in v),
                  "avg_completion_tokens": round(sum(r["completion_tokens"] for r in v) / max(1, len(v)), 1),
                  "gen_seconds": round(sum(r["sec"] for r in v), 1)}

b = load("bfcl")
if b:
    for s in ["live_simple", "live_parallel", "live_parallel_multiple", "parallel", "parallel_multiple", "irrelevance", "live_irrelevance"]:
        entries = {e["id"]: e for e in load_dataset_entry(s)}
        gts = {} if "irrelevance" in s else {g["id"]: g for g in load_ground_truth_entry(s)}
        out = {}
        for i, r in b.items():
            if i not in entries: continue
            calls = []
            ok_decode = True
            for tc in (r.get("tool_calls") or []):
                try:
                    calls.append({tc["function"]["name"]: json.loads(tc["function"]["arguments"] or "{}")})
                except Exception:
                    ok_decode = False
            if "error" in r:
                out[i] = False
            elif "irrelevance" in s:
                out[i] = len(calls) == 0
            else:
                if not calls or not ok_decode:
                    out[i] = False
                else:
                    try:
                        chk = ast_checker(entries[i]["function"], calls, gts[i]["ground_truth"], Language.PYTHON, s, "Qwen/Qwen3-30B-A3B-Instruct-2507-FC")
                        out[i] = bool(chk["valid"])
                    except Exception as ex:
                        print("CHECKER-ERROR", i, repr(ex)[:200]); out[i] = False
        res["BFCL_v3_" + s] = out
        tokstats("BFCL_v3_" + s, {i: b[i] for i in out})

f = load("ifeval")
if f:
    from instruction_following_eval import evaluation_lib
    rows = [json.loads(l) for l in open(os.path.join(HERE, "instruction_following_eval/data/input_data.jsonl"))]
    out, inst = {}, {}
    for row in rows:
        k = str(row["key"]); r = f.get(k)
        inp = evaluation_lib.InputExample(key=row["key"], instruction_id_list=row["instruction_id_list"], prompt=row["prompt"], kwargs=row["kwargs"])
        resp = (r or {}).get("content") or ""
        o = evaluation_lib.test_instruction_following_strict(inp, {row["prompt"]: resp})
        out[k] = bool(o.follow_all_instructions); inst[k] = [bool(x) for x in o.follow_instruction_list]
    res["ifeval_full_541"] = out; res["_ifeval_inst"] = inst
    tokstats("ifeval_full_541", f)

for suite, ds in (("humaneval", "humaneval"), ("mbpp", "mbpp")):
    g = load(suite)
    if not g: continue
    cp = subprocess.run([EVALPLUS_PY, os.path.join(HERE, "code_grade.py"), RUN, suite], check=True, capture_output=True, text=True)
    out = json.loads(cp.stdout.strip().splitlines()[-1])
    name = "humaneval_plus" if ds == "humaneval" else "mbpp_plus"
    res[name] = out; tokstats(name, g)

m = load("math")
if m:
    from math_verify import parse, verify
    rows = [json.loads(l) for l in open(os.path.join(DATA, "math500_test.jsonl"))][:200]
    out = {}
    for i, row in enumerate(rows):
        r = m.get(f"math_{i}") or {}
        gold = parse("$" + row["answer"] + "$")
        pred = parse(r.get("content") or "")
        try: out[f"math_{i}"] = bool(verify(gold, pred))
        except Exception: out[f"math_{i}"] = False
    res["math500"] = out; tokstats("math500", m)

gq = load("gpqa")
if gq:
    import importlib.util, re as _re
    spec = importlib.util.spec_from_file_location("genmod_gpqa", os.path.join(HERE, "gpqa_data.py")); gm = importlib.util.module_from_spec(spec); spec.loader.exec_module(gm)
    out = {}
    for i, q, gold in gm.gpqa_rows(DATA):
        t = (gq.get(i) or {}).get("content") or ""
        m = _re.findall(r"(?i)Answer\s*:\s*\$?\(?([A-D])\b", t)
        out[i] = bool(m) and m[-1].upper() == gold
    res["gpqa_diamond"] = out; tokstats("gpqa_diamond", gq)

json.dump({"results": res, "meta": meta}, open(os.path.join(RUN, "graded.json"), "w"), indent=0)
for k, v in res.items():
    if k.startswith("_"): continue
    print(f"{k:34s} {sum(v.values()):5d}/{len(v):<5d} {100*sum(v.values())/max(1,len(v)):6.2f}%  {meta.get(k,{})}")
