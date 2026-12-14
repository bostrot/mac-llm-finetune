"""Agent-format samples -> token windows <= MAXTOK with a loss mask on assistant turns (training path limit ~2048).

Repository samples (read_file of whole files + edit_file/write_file calls) are rewritten so that a window fits:
- a whole-file read becomes `sed -n 'a,bp' path` excerpts around the edited regions (+-CTX lines, shrinks if needed);
- a multi-file change is split into cumulative windows, one per file: earlier files' calls stay in the history with
  their outputs elided, and only the current file's assistant turns (and the final summary in the last window) are trained.
Plain samples ({"messages": [...], "tools"?}) are trained on every assistant turn if they fit.

usage: prep_sft.py MODEL_DIR OUT.jsonl IN1.jsonl[:weight] IN2.jsonl ... [--maxtok 2000]
env: OMLX_SITE_PACKAGES  optional site-packages folder to append to sys.path (e.g. oMLX's bundled transformers)
"""
import json, os, re, sys, random, zlib
OMLX_SP = os.environ.get("OMLX_SITE_PACKAGES")
if OMLX_SP and OMLX_SP not in sys.path: sys.path.append(OMLX_SP)
from transformers import AutoTokenizer

args = [a for a in sys.argv[1:] if not a.startswith("--")]
MAXTOK = int(sys.argv[sys.argv.index("--maxtok") + 1]) if "--maxtok" in sys.argv else 2000
if "--maxtok" in sys.argv: args.remove(str(MAXTOK))
model_dir, out, ins = args[0], args[1], args[2:]
tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
END = "<|im_end|>"


def render(msgs, tools, gen):
    kw = dict(tokenize=True, add_generation_prompt=gen, enable_thinking=False)
    if tools: kw["tools"] = tools
    ids = tok.apply_chat_template(msgs, **kw)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"): ids = ids["input_ids"]
    return [int(x) for x in (ids[0] if ids and isinstance(ids[0], list) else ids)]


def tokenize(msgs, tools, train_idx):
    """ids + [start,end) spans of the trained assistant messages; None if the template is not prefix-consistent."""
    full = render(msgs, tools, False)
    spans = []
    for j in train_idx:
        a = render(msgs[:j], tools, True); b = render(msgs[:j + 1], tools, False)
        if full[:len(a)] != a or full[:len(b)] != b: return None, None
        e = len(b)
        while e > len(a) and tok.convert_ids_to_tokens(full[e - 1]) != END: e -= 1   # stop after <|im_end|>
        spans.append([len(a), e])
    return full, spans


def tc(name, args, i):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def excerpt_calls(path, content, olds, ctx, base_id):
    lines = content.splitlines(keepends=True); rng = []
    for o in olds:
        k = content.find(o)
        if k < 0: continue
        s = content.count("\n", 0, k); e = s + o.count("\n")
        rng.append([max(0, s - ctx), min(len(lines), e + ctx + 1)])
    rng.sort(); merged = []
    for r in rng:
        if merged and r[0] <= merged[-1][1] + 3: merged[-1][1] = max(merged[-1][1], r[1])
        else: merged.append(r)
    calls, outs = [], []
    for n, (a, b) in enumerate(merged):
        i = f"{base_id}r{n}"
        calls.append(tc("bash", {"command": f"sed -n '{a + 1},{b}p' {path}"}, i))
        outs.append({"role": "tool", "tool_call_id": i, "content": "exit code 0\n" + "".join(lines[a:b])})
    return calls, outs


def repo_windows(s):
    m = s["messages"]; tools = s["tools"]
    reads, edits = {}, []
    idmap = {}
    for x in m:
        if x["role"] == "assistant":
            for c in x.get("tool_calls") or []:
                a = json.loads(c["function"]["arguments"])
                if c["function"]["name"] == "read_file": idmap[c["id"]] = a["path"]
                else: edits.append((c["function"]["name"], a))
        elif x["role"] == "tool" and x.get("tool_call_id") in idmap:
            reads[idmap[x["tool_call_id"]]] = x["content"]
    order = []
    for _, a in edits:
        if a["path"] not in order: order.append(a["path"])
    head = m[:2]; final = m[-1]
    done_hist = []; res = []
    for fi, path in enumerate(order):
        fe = [(n, a) for n, a in edits if a["path"] == path]
        for ctx in (20, 10, 4):
            cur = []
            olds = [a["old_string"] for n, a in fe if n == "edit_file"]
            if path in reads and olds:
                calls, outs = excerpt_calls(path, reads[path], olds, ctx, f"f{fi}")
                if calls: cur += [{"role": "assistant", "content": "", "tool_calls": calls}] + outs
            elif olds:   # file not read in the source sample (large file): show the anchor text itself
                i = f"f{fi}g"
                cur += [{"role": "assistant", "content": "", "tool_calls": [tc("bash", {"command": f"grep -n -F -A3 {json.dumps(olds[0].splitlines()[0][:60])} {path}"}, i)]},
                        {"role": "tool", "tool_call_id": i, "content": "exit code 0\n" + olds[0]}]
            for k, (n, a) in enumerate(fe):
                i = f"f{fi}e{k}"
                cur += [{"role": "assistant", "content": "", "tool_calls": [tc(n, a, i)]}, {"role": "tool", "tool_call_id": i, "content": "OK"}]
            last = fi == len(order) - 1
            msgs = head + done_hist + cur + ([final] if last else [])
            train_idx = [len(head) + len(done_hist) + j for j, x in enumerate(cur) if x["role"] == "assistant"] + ([len(msgs) - 1] if last else [])
            ids, spans = tokenize(msgs, tools, train_idx)
            if ids is not None and len(ids) <= MAXTOK:
                res.append({"id": f"{s['id']}#w{fi}", "ids": ids, "spans": spans, "ctx": ctx}); break
        # history for later windows: the same calls, outputs elided
        for x in cur:
            if x["role"] == "tool": done_hist.append({**x, "content": "(earlier output omitted)" if x["content"] != "OK" else "OK"})
            else: done_hist.append(x)
    return res


def _trunc(t, n):
    return t if len(t) <= n else t[: n // 2] + "\n... (output truncated) ...\n" + t[-n // 2:]


def traj_windows(s, per=8):
    """Real agent runs (kind=traj): one window per trained assistant turn. History = earlier turns with outputs
    elided except the last tool results (truncated to fit); oldest turn groups are dropped if still too long.
    Turns whose calls were repeat-nudged or errored are not trained."""
    m = s["messages"]; tools = s["tools"]
    head = [m[0], {**m[1], "content": _trunc(m[1]["content"], 6000)}]
    groups, cur = [], None          # group = [assistant, tool...]
    for x in m[2:]:
        if x["role"] == "assistant": cur = [x]; groups.append(cur)
        elif cur is not None: cur.append(x)
    def good(g):
        a = g[0]
        if len(a.get("content") or "") + len(json.dumps(a.get("tool_calls") or [])) > 5000: return False
        return not any(t["role"] == "tool" and (t["content"].startswith("Error") or t["content"].startswith("You already made this exact call")) for t in g[1:])
    cand = [k for k, g in enumerate(groups) if good(g)]
    if not cand: return []
    keep = {cand[-1]} | {k for k in cand if any(c["function"]["name"] in ("edit_file", "write_file") for c in groups[k][0].get("tool_calls") or [])}
    rest = [k for k in cand if k not in keep]; random.Random(zlib.crc32(s["id"].encode())).shuffle(rest)
    sel = sorted(list(keep)[:per] + rest[: max(0, per - len(keep))])
    res = []
    for k in sel:
        for lim in (4000, 1500, 500):
            prev = groups[:k]; ok = None
            for drop in range(0, len(prev) + 1):
                hist = []
                for gi, g in enumerate(prev[drop:]):
                    last = gi == len(prev) - drop - 1
                    hist.append(g[0])
                    for t in g[1:]:
                        if t["role"] != "tool": hist.append(t); continue
                        hist.append({**t, "content": _trunc(t["content"], lim) if last else (t["content"] if t["content"] == "OK" else "(earlier output omitted)")})
                msgs = head + hist + [groups[k][0]]
                ids, spans = tokenize(msgs, tools, [len(msgs) - 1])
                if ids is not None and len(ids) <= MAXTOK: ok = (ids, spans, drop); break
                if ids is None: break
            if ok: break
        if ok:
            res.append({"id": f"{s['id']}#t{k}", "ids": ok[0], "spans": ok[1], "dropped": ok[2]})
    return res


def plain(s):
    m = s["messages"]; idx = [j for j, x in enumerate(m) if x["role"] == "assistant"]
    ids, spans = tokenize(m, s.get("tools"), idx)
    if ids is None or len(ids) > MAXTOK: return []
    return [{"id": s["id"], "ids": ids, "spans": spans}]


rows, stats = [], {}
for spec in ins:
    path, w = (spec.split(":") + ["1"])[:2]; w = float(w)
    src = os.path.basename(path).split(".")[0]; n_in = n_out = 0
    data = [json.loads(l) for l in open(path)]
    rnd = random.Random(0)
    if w < 1: data = rnd.sample(data, int(len(data) * w))
    for s in data:
        n_in += 1
        if s.get("kind") == "traj":
            ws = traj_windows(s)
            for r in ws: r["src"] = src; rows.append(r); n_out += 1
            continue
        is_repo = any(c["function"]["name"] in ("edit_file", "write_file") for x in s["messages"] if x["role"] == "assistant" for c in x.get("tool_calls") or [])
        ws = repo_windows(s) if is_repo else plain(s)
        for r in ws: r["src"] = src; rows.append(r); n_out += 1
        if w > 1:
            for _ in range(int(w) - 1):
                for r in ws: rows.append(dict(r))
    stats[src] = {"in": n_in, "windows": n_out}
random.Random(1).shuffle(rows)
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
tt = sum(len(r["ids"]) for r in rows); tr = sum(e - a for r in rows for a, e in r["spans"])
print(json.dumps({"stats": stats, "rows": len(rows), "tokens": tt, "trained_tokens": tr, "mean_len": tt / max(1, len(rows))}))
