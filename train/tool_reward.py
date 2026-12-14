"""Rule reward for tool calls (ToolRL-style, simplified).
reward(gold, calls) in [0, 1]:
  gold == []  (refuse / ask for missing info): 1.0 if no call, else 0.0
  gold != []: 0.2 * format_ok + 0.3 * name_F1 + 0.5 * exact_args_fraction (matched calls with all args equal)
calls: list of (name, args_dict_or_None) from oMLX tool_calls; args None = unparseable JSON (format fail).
"""
import math, re

def _norm(v):
    if isinstance(v, str): return re.sub(r"\s+", " ", v.strip().lower())
    if isinstance(v, bool): return v
    if isinstance(v, (int, float)): return round(float(v), 6)
    if isinstance(v, list): return [_norm(x) for x in v]
    if isinstance(v, dict): return {k: _norm(x) for k, x in v.items()}
    return v

def _args_equal(g, p):
    g, p = _norm(g or {}), _norm(p or {})
    return g == p

def reward(gold, calls):
    if not gold: return 1.0 if not calls else 0.0
    if not calls: return 0.0
    fmt = all(a is not None for _, a in calls)
    gnames = [next(iter(g)) for g in gold]; pnames = [n for n, _ in calls]
    common = sum(min(gnames.count(n), pnames.count(n)) for n in set(gnames))
    prec, rec = common / len(pnames), common / len(gnames)
    f1 = 0 if common == 0 else 2 * prec * rec / (prec + rec)
    used, exact = set(), 0
    for g in gold:
        gn, ga = next(iter(g.items()))
        for j, (pn, pa) in enumerate(calls):
            if j not in used and pn == gn and pa is not None and _args_equal(ga, pa):
                used.add(j); exact += 1; break
    exact_frac = exact / max(len(gold), len(calls))
    return 0.2 * fmt + 0.3 * f1 + 0.5 * exact_frac

def reward_row(row, calls):
    """Uses row['gold_alts'] (list of acceptable gold call lists) when present, else row['gold']."""
    alts = row.get("gold_alts") or [row["gold"]]
    return max(reward(g, calls) for g in alts)
