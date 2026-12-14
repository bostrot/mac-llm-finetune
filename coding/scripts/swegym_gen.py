"""The model's own runs on SWE-Gym (MIT) task instances -> training trajectories (rejection sampling).
Per instance: pull the amd64 image (next one prefetched), container with --network none, future refs stripped,
agent run, then score: test files reset, test_patch applied, FAIL_TO_PASS + up to 150 PASS_TO_PASS ids run with pytest.
Only `resolved` runs are used for SFT later. Image removed after each instance (disk).

usage: python swegym_gen.py MODEL|gold|noop OUTDIR [--limit N] [--ids a,b] [--repos a,b] [--easy] [--shard i/n]
env: SWEGYM_PARQUET  SWE-Gym train split as parquet (default: coding/data/raw/swegym/train.parquet)
     SWEGYM_IMAGE_PREFIX  Docker image prefix of the published SWE-Gym images (default below)
     plus the agent.py variables (OMLX_BASE_URL, OMLX_API_KEY, AGENT_*)
Create coding/STOP_GEN to stop after the current instance.
"""
import json, os, random, re, shutil, subprocess, sys, threading, time
import pyarrow.parquet as pq
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from agent import run_agent
PROMPT = """<uploaded_files>
/testbed
</uploaded_files>
I've uploaded a Python code repository in the directory /testbed. Consider the following issue:

<issue>
{}
</issue>

Change the non-test files in /testbed so that the issue is resolved. The tests are already taken care of: do not modify any test files.
Work like this: find the relevant code, reproduce the problem with a small script if useful, fix the source code, and check the fix. Keep the change minimal."""
model, out = sys.argv[1], os.path.abspath(sys.argv[2])
arg = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
LIMIT = int(arg("--limit", 10**9)); IDS = set(arg("--ids").split(",")) if arg("--ids") else None
REPOS = arg("--repos", "getmoto/moto,python/mypy,iterative/dvc,dask/dask,pydantic/pydantic,conan-io/conan,facebookresearch/hydra,modin-project/modin,bokeh/bokeh").split(",")
rows = pq.read_table(os.environ.get("SWEGYM_PARQUET", os.path.join(ROOT, "data/raw/swegym/train.parquet"))).to_pylist()
rows = [r for r in rows if r["repo"] in REPOS and (not IDS or r["instance_id"] in IDS)]
def _easy(r):
    ch = [l for l in r["patch"].splitlines() if l[:1] in "+-" and l[:3] not in ("+++", "---")]
    return len(re.findall(r"^diff --git ", r["patch"], re.M)) == 1 and len(ch) <= 20
if "--easy" in sys.argv: rows = [r for r in rows if _easy(r)]   # task selection only (gold size); nothing of the gold goes to the agent
random.Random(0).shuffle(rows)
if arg("--shard"): _i, _n = map(int, arg("--shard").split("/")); rows = rows[_i::_n]
os.makedirs(out, exist_ok=True)


IMG_PREFIX = os.environ.get("SWEGYM_IMAGE_PREFIX", "xingyaoww/sweb.eval.x86_64.")
def img(iid): return IMG_PREFIX + iid.replace("__", "_s_").lower() + ":latest"
def run(*a, timeout=3600, **k):
    try: return subprocess.run(list(a), capture_output=True, text=True, errors="replace", timeout=timeout, **k)
    except subprocess.TimeoutExpired: return subprocess.CompletedProcess(a, 124, "", "timeout")
def free_gb(): return shutil.disk_usage(os.path.expanduser("~")).free / 2**30
def ids_list(x): return json.loads(x) if isinstance(x, str) else list(x or [])
IDREP = """
def pytest_runtest_logreport(report):
    oc = report.outcome
    if hasattr(report, "wasxfail"): oc = "xfail" if report.skipped else "xpass"
    if report.when == "call" or oc in ("failed", "skipped") or (report.when == "setup" and oc != "passed"):
        if report.when != "call" and oc == "failed": oc = "error"
        with open("/tmp/idrep.out", "a") as f: f.write("@@R %s %s\\n" % (oc, report.nodeid))
"""
ACT = "source /opt/miniconda3/bin/activate testbed 2>/dev/null; cd /testbed; "


def pull(iid):
    im = img(iid)
    if run("docker", "image", "inspect", im).returncode == 0: return True
    return run("docker", "pull", "-q", "--platform", "linux/amd64", im, timeout=1800).returncode == 0


def score(name, r):
    tp = r["test_patch"]
    tfiles = sorted(set(re.findall(r"^diff --git a/(\S+) b/", tp, re.M)))
    run("docker", "exec", name, "bash", "-lc", ACT + "git checkout -q HEAD -- " + " ".join(tfiles) + " 2>/dev/null; "
        "git clean -fdq -- " + " ".join(tfiles) + " 2>/dev/null; true")
    p = run("docker", "exec", "-i", name, "bash", "-lc", ACT + "git apply --whitespace=nowarn -", input=tp)
    if p.returncode: return {"resolved": False, "error": "test_patch: " + p.stderr[-300:]}
    f2p, p2p = ids_list(r["FAIL_TO_PASS"]), ids_list(r["PASS_TO_PASS"])
    p2p_s = random.Random(1).sample(p2p, min(150, len(p2p)))
    want = f2p + p2p_s
    run("docker", "exec", "-i", name, "bash", "-c", "cat > /tmp/ids.txt", input="\n".join(want) + "\n")
    run("docker", "exec", "-i", name, "bash", "-c", "mkdir -p /tmp/idrep && cat > /tmp/idrep/idrep.py", input=IDREP)
    p = run("docker", "exec", name, "bash", "-lc", ACT + "rm -f /tmp/idrep.out; PYTHONPATH=/tmp/idrep:$PYTHONPATH xargs -d '\\n' -a /tmp/ids.txt "
            "python -m pytest -p idrep -p no:cacheprovider -q -o addopts='' -W ignore 2>&1 | tail -c 3000; cat /tmp/idrep.out", timeout=2400)
    st = {}
    for line in p.stdout.splitlines():
        if line.startswith("@@R "):
            _, oc, nid = line.split(" ", 2)
            if st.get(nid) not in ("failed", "error"): st[nid] = oc
    def ok(t): return st.get(t) in ("passed", "xfail")   # exact pytest nodeid match
    f_ok = [t for t in f2p if ok(t)]; p_ok = [t for t in p2p_s if ok(t)]
    return {"resolved": len(f_ok) == len(f2p) and len(p_ok) == len(p2p_s), "f2p": [len(f_ok), len(f2p)],
            "p2p": [len(p_ok), len(p2p_s)], "pytest_tail": p.stdout[-1500:] if len(f_ok) < len(f2p) or len(p_ok) < len(p2p_s) else ""}


todo = [r for r in rows if not os.path.exists(os.path.join(out, r["instance_id"] + ".json"))][:LIMIT]
pre = {}
def prefetch(i):
    if i < len(todo) and free_gb() > 22:
        iid = todo[i]["instance_id"]; th = threading.Thread(target=lambda: pre.__setitem__(iid, pull(iid))); th.start(); return th
for i, r in enumerate(todo):
    if os.path.exists(os.path.join(ROOT, "STOP_GEN")): print("STOP_GEN", flush=True); break
    iid = r["instance_id"]; dest = os.path.join(out, iid + ".json"); t0 = time.time()
    th = pre.pop("_th", None)
    if th: th.join()
    if not pre.pop(iid, False) and not pull(iid):
        json.dump({"id": iid, "error": "pull"}, open(dest, "w")); print(json.dumps({"id": iid, "error": "pull"}), flush=True); continue
    pre["_th"] = prefetch(i + 1)
    name = "gym-" + re.sub(r"[^a-zA-Z0-9-]", "-", iid)[:50]
    run("docker", "rm", "-f", name)
    run("docker", "run", "-d", "--platform", "linux/amd64", "--name", name, "--network", "none", "--cpus", "6", "--memory", "8g",
        img(iid), "sleep", "infinity")
    run("docker", "exec", name, "bash", "-lc", "cd /testbed && git checkout -q --detach HEAD && "
        "git for-each-ref --format='%(refname)' | xargs -r -n1 git update-ref -d && git tag -l | xargs -r git tag -d >/dev/null; "
        "git reflog expire --expire=now --all; git stash clear; true")
    t1 = time.time()
    if model == "noop":
        st = {"stop": "noop", "turns": 0}
    elif model == "gold":
        p = run("docker", "exec", "-i", name, "bash", "-lc", ACT + "git apply --whitespace=nowarn -", input=r["patch"])
        st = {"stop": "gold", "turns": 0, "applied": p.returncode == 0}
    else:
        st = run_agent(model, name, "/testbed", PROMPT.format(r["problem_statement"]), os.path.join(out, iid + ".traj.json"),
                       max_turns=60, max_prompt=60000)
        st["temp"] = float(os.environ.get("AGENT_TEMP", "0"))
    patch = run("docker", "exec", name, "bash", "-lc", "cd /testbed && git add -A && git diff --cached HEAD && git reset -q").stdout
    t2 = time.time()
    sc = score(name, r)
    run("docker", "rm", "-f", name)
    rec = {"id": iid, "repo": r["repo"], **sc, "patch_chars": len(patch), "patch": patch, "agent": st,
           "agent_sec": round(t2 - t1), "score_sec": round(time.time() - t2), "total_sec": round(time.time() - t0)}
    json.dump(rec, open(dest, "w"), indent=1)
    print(json.dumps({k: rec.get(k) for k in ("id", "resolved", "f2p", "p2p", "patch_chars", "agent_sec", "score_sec", "error")}
                     | {"stop": st.get("stop"), "turns": st.get("turns")}), flush=True)
    run("docker", "rmi", img(iid))
th = pre.pop("_th", None)
if th: th.join()
for k in list(pre): run("docker", "rmi", img(k))
print("ALLDONE", flush=True)
