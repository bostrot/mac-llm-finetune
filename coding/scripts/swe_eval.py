"""SWE-bench Verified mini (the 44 instances with arm64 images) with our agent, scored by the official swebench harness.
The agent's tools run in the instance image with --network none. Images are kept between models (KEEP=1) or removed.

usage: python swe_eval.py MODEL OUTDIR [--limit N] [--ids a,b]
env: SWEBV_MINI_PARQUET  SWE-bench Verified mini test split as parquet (default: coding/data/raw/swebv_mini/test.parquet)
     KEEP=1 keeps the images between models; plus the agent.py variables
"""
import json, os, subprocess, sys, time, urllib.request
import pyarrow.parquet as pq
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from agent import run_agent
model, out = sys.argv[1], os.path.abspath(sys.argv[2])
LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 10**9
IDS = set(sys.argv[sys.argv.index("--ids") + 1].split(",")) if "--ids" in sys.argv else None
DS = os.path.join(ROOT, "data/swebv_mini.json")
os.makedirs(os.path.dirname(DS), exist_ok=True)
rows = pq.read_table(os.environ.get("SWEBV_MINI_PARQUET", os.path.join(ROOT, "data/raw/swebv_mini/test.parquet"))).to_pylist()
if not os.path.exists(DS): json.dump(rows, open(DS, "w"))
os.makedirs(out, exist_ok=True)
PROMPT = """<uploaded_files>
/testbed
</uploaded_files>
I've uploaded a Python code repository in the directory /testbed. Consider the following issue:

<issue>
{}
</issue>

Change the non-test files in /testbed so that the issue is resolved. The tests are already taken care of: do not modify any test files.
Work like this: find the relevant code, reproduce the problem with a small script if useful, fix the source code, and check the fix. Keep the change minimal."""


def img(iid): return f"swebench/sweb.eval.arm64.{iid.replace('__', '_1776_').lower()}:latest"
def has_arm(iid):
    try:
        urllib.request.urlopen(f"https://hub.docker.com/v2/repositories/{img(iid).split(':')[0]}/tags/latest", timeout=20); return True
    except Exception: return False
def run(*a, timeout=7200, **k):
    return subprocess.run(list(a), capture_output=True, text=True, errors="replace", timeout=timeout, **k)


done = 0
for r in rows:
    iid = r["instance_id"]; dest = os.path.join(out, iid + ".json")
    if os.path.exists(dest) or (IDS and iid not in IDS): continue
    if done >= LIMIT: break
    if not has_arm(iid): continue
    t0 = time.time(); im = img(iid)
    if run("docker", "image", "inspect", im).returncode:
        p = run("docker", "pull", "-q", im)
        if p.returncode: print(json.dumps({"id": iid, "error": "pull " + p.stderr[-200:]})); continue
    name = "swe-" + iid.replace("__", "-")[:50]
    run("docker", "rm", "-f", name)
    run("docker", "run", "-d", "--name", name, "--network", "none", "--cpus", "6", "--memory", "8g", im, "sleep", "infinity")
    # hide future history (the images carry refs to later upstream commits): keep only HEAD
    run("docker", "exec", name, "bash", "-lc", "cd /testbed && git checkout -q --detach HEAD && "
        "git for-each-ref --format='%(refname)' | xargs -r -n1 git update-ref -d && git tag -l | xargs -r git tag -d >/dev/null; "
        "git reflog expire --expire=now --all; git stash clear; git log --all --oneline | wc -l")
    t1 = time.time()
    st = run_agent(model, name, "/testbed", PROMPT.format(r["problem_statement"]), os.path.join(out, iid + ".traj.json"), max_turns=75, max_prompt=60000)
    patch = run("docker", "exec", name, "bash", "-lc", "cd /testbed && git add -A && git diff --cached HEAD").stdout
    run("docker", "rm", "-f", name)
    pred = os.path.join(out, iid + ".pred.jsonl")
    with open(pred, "w") as f: f.write(json.dumps({"instance_id": iid, "model_name_or_path": "agent", "model_patch": patch}) + "\n")
    t2 = time.time()
    rid = "r" + os.path.basename(out)
    p = run(sys.executable, "-m", "swebench.harness.run_evaluation", "--dataset_name", DS, "--predictions_path", pred,
            "--instance_ids", iid, "--run_id", rid, "--namespace", "swebench", "--max_workers", "1",
            "--cache_level", "instance", "--timeout", "1800", "--report_dir", out, cwd=out)
    rep = os.path.join(out, "logs/run_evaluation", rid, "agent", iid, "report.json")
    resolved = None
    if os.path.exists(rep): resolved = json.load(open(rep)).get(iid, {}).get("resolved")
    rec = {"id": iid, "resolved": bool(resolved), "patch_chars": len(patch), "agent": st,
           "agent_sec": round(t2 - t1), "eval_sec": round(time.time() - t2), "total_sec": round(time.time() - t0),
           "harness_tail": (p.stdout + p.stderr)[-600:] if resolved is None else ""}
    json.dump(rec, open(dest, "w"), indent=1)
    print(json.dumps({k: rec[k] for k in ("id", "resolved", "patch_chars", "agent_sec", "eval_sec")} | {"stop": st["stop"], "turns": st["turns"]}), flush=True)
    import shutil
    if os.environ.get("KEEP") != "1" or shutil.disk_usage(os.path.expanduser("~")).free < 25 * 2**30: run("docker", "rmi", im)
    done += 1
