"""Minimal coding agent against oMLX (or any OpenAI-compatible server). All tools run inside a Docker container
(isolation): read_file, edit_file, write_file, bash. Same tool schema as the commit-based training trajectories
(build_commitpack.py).

usage (library): run_agent(model, container, workdir, task, log_path, max_turns=40)
env: OMLX_BASE_URL (default http://127.0.0.1:8000), OMLX_API_KEY,
     AGENT_TEMP, AGENT_THINK=1, AGENT_GUIDE=1, AGENT_RESAMPLE=1, AGENT_EVICT=<model to unload on HTTP 507>
"""
import json, os, subprocess, time, urllib.error, urllib.request

KEY = os.environ.get("OMLX_API_KEY", "")
BASE = os.environ.get("OMLX_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
URL = BASE + "/v1/chat/completions"
SYS = ("You are a coding agent working in a git repository. Use the tools to read files, make the change and verify it. "
       "Make minimal, correct edits that follow the existing code style. When the change is complete, reply with a short "
       "summary and no tool call.")
TOOLS = [
 {"type": "function", "function": {"name": "read_file", "description": "Read a file from the repository.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
 {"type": "function", "function": {"name": "edit_file", "description": "Replace one exact, unique occurrence of old_string with new_string in a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}}, "required": ["path", "old_string", "new_string"]}}},
 {"type": "function", "function": {"name": "write_file", "description": "Create or overwrite a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
 {"type": "function", "function": {"name": "bash", "description": "Run a shell command in the repository root.", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]
MAX_OBS = 12000
GUIDE = ("\n\nWorkflow: the fix is not in the git history, so do not search git logs or other commits. Spend at most about "
         "8 calls locating the relevant code (grep, sed -n on line ranges), then reproduce the problem with a short script, "
         "make the edit with edit_file, run the reproduction and the nearest existing tests again, and finish. Before each "
         "call, think in one or two sentences about what you learned and what you will do next. If a check does not tell you "
         "anything new, change the code instead of repeating checks.")


def chat(model, messages, max_tokens=8192, temperature=None):
    if temperature is None: temperature = float(os.environ.get("AGENT_TEMP", "0"))
    body = {"model": model, "messages": messages, "tools": TOOLS, "max_tokens": max_tokens, "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": os.environ.get("AGENT_THINK") == "1"}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
        "Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
    last = None
    for attempt in range(4):
        try:
            t = time.time()
            with urllib.request.urlopen(req, timeout=1800) as r:
                d = json.load(r)
            m = d["choices"][0]["message"]
            return {"content": m.get("content") or "", "tool_calls": m.get("tool_calls") or [],
                    "finish": d["choices"][0].get("finish_reason"), "usage": d.get("usage"), "sec": round(time.time() - t, 1)}
        except urllib.error.HTTPError as e:
            last = repr(e)[:300]
            evict = os.environ.get("AGENT_EVICT")   # baseline runs: another model may get loaded and push the tested one out
            if e.code == 507 and evict and attempt < 3:
                _admin(f"/admin/api/models/{evict}/unload"); _admin(f"/admin/api/models/{model}/load")
            time.sleep(10 * (attempt + 1))
        except Exception as e:
            last = repr(e)[:300]; time.sleep(10 * (attempt + 1))
    return {"error": last}


def _admin(path):
    try:
        urllib.request.urlopen(urllib.request.Request(BASE + path, data=b"", method="POST",
                               headers={"Authorization": f"Bearer {KEY}"}), timeout=900).read()
    except Exception:
        pass


class Box:
    def __init__(self, container, workdir):
        self.c, self.w = container, workdir

    def sh(self, cmd, stdin=None, timeout=300):
        try:
            p = subprocess.run(["docker", "exec", "-i", "-w", self.w, self.c, "bash", "-lc", cmd], input=stdin,
                               capture_output=True, text=True, errors="replace", timeout=timeout)
            return p.returncode, p.stdout + p.stderr
        except subprocess.TimeoutExpired:
            return 124, f"(command timed out after {timeout}s)"

    def path(self, p):
        p = p.strip()
        return p if p.startswith("/") else os.path.join(self.w, p)

    def read(self, p):
        rc, out = self.sh(f"cat -- {json.dumps(self.path(p))}")
        return out if rc == 0 else None

    def write(self, p, content):
        q = json.dumps(self.path(p))
        rc, out = self.sh(f"mkdir -p \"$(dirname {q})\" && cat > {q}", stdin=content)
        return rc == 0

    def tool(self, name, args):
        if name == "read_file":
            t = self.read(args["path"])
            if t is None: return f"Error: cannot read {args['path']}"
            return t if len(t) <= 60000 else t[:60000] + "\n... (truncated; use bash with sed -n to read further)"
        if name == "write_file":
            return "OK" if self.write(args["path"], args["content"]) else "Error: write failed"
        if name == "edit_file":
            t = self.read(args["path"])
            if t is None: return f"Error: cannot read {args['path']}"
            n = t.count(args["old_string"])
            if n != 1: return f"Error: old_string found {n} times; it must match exactly once"
            return "OK" if self.write(args["path"], t.replace(args["old_string"], args["new_string"], 1)) else "Error: write failed"
        if name == "bash":
            rc, out = self.sh(args["command"])
            if len(out) > MAX_OBS: out = out[:MAX_OBS // 2] + "\n... (output truncated) ...\n" + out[-MAX_OBS // 2:]
            return f"exit code {rc}\n{out}"
        return f"Error: unknown tool {name}"


def run_agent(model, container, workdir, task, log_path, max_turns=40, max_prompt=60000):
    box = Box(container, workdir)
    guide = os.environ.get("AGENT_GUIDE") == "1"   # data generation only (context distillation): build_gym puts SYS back
    msgs = [{"role": "system", "content": SYS + (GUIDE if guide else "")}, {"role": "user", "content": task}]
    stats = {"turns": 0, "tool_calls": 0, "bad_calls": 0, "repeats": 0, "gen_tokens": 0, "gen_sec": 0.0, "stop": None}
    recent, streak = [], 0
    resample = os.environ.get("AGENT_RESAMPLE") == "1"   # data generation only: re-draw a repeated call at T=0.8
    for turn in range(max_turns):
        r = chat(model, msgs)
        if "error" in r: stats["stop"] = "api_error:" + r["error"]; break
        for _ in range(3 if resample else 0):
            if not any((tc["function"]["name"], tc["function"]["arguments"]) in recent[-2:] for tc in r.get("tool_calls") or []): break
            stats["resampled"] = stats.get("resampled", 0) + 1
            r2 = chat(model, msgs, temperature=0.8)
            if "error" in r2: break
            r = r2
        stats["turns"] += 1; stats["gen_tokens"] += r["usage"]["completion_tokens"]; stats["gen_sec"] += r["sec"]
        if not r["tool_calls"] and r["finish"] == "length":   # cut off mid-call: say so and go on
            stats["cutoffs"] = stats.get("cutoffs", 0) + 1
            if stats["cutoffs"] > 3: stats["stop"] = "length"; break
            msgs.append({"role": "user", "content": "Your last reply was cut off by the output limit and was lost. Make smaller changes: use edit_file with short old_string/new_string instead of rewriting whole files."})
            continue
        msg = {"role": "assistant", "content": r["content"]}
        if r["tool_calls"]: msg["tool_calls"] = r["tool_calls"]
        msgs.append(msg)
        if not r["tool_calls"]: stats["stop"] = "done" if r["finish"] == "stop" else r["finish"]; break
        for tc in r["tool_calls"]:
            stats["tool_calls"] += 1
            key = (tc["function"]["name"], tc["function"]["arguments"])
            if key in recent[-2:]:   # same call as just before: at temperature 0 this loops forever
                stats["repeats"] += 1; streak += 1
                msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content":
                             "You already made this exact call and its result is above. Do not repeat it: take a different step (edit the code, run a different check) or finish with a summary."})
                continue
            recent.append(key); streak = 0
            try:
                args = json.loads(tc["function"]["arguments"])
                out = box.tool(tc["function"]["name"], args)
            except Exception as e:
                stats["bad_calls"] += 1; out = f"Error: bad tool call ({e!r:.200})"
            if out.startswith("Error"): stats["bad_calls"] += 1
            msgs.append({"role": "tool", "tool_call_id": tc.get("id", ""), "content": out})
        if r["usage"]["prompt_tokens"] > max_prompt: stats["stop"] = "context"; break
        if streak >= 5: stats["stop"] = "repeat_loop"; break
    else:
        stats["stop"] = "max_turns"
    stats["prompt_tokens_last"] = r.get("usage", {}).get("prompt_tokens") if "usage" in r else None
    with open(log_path, "w") as f:
        json.dump({"stats": stats, "messages": msgs}, f, ensure_ascii=False)
    return stats
