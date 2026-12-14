"""FP16 variant of an MLX checkpoint, same result as oMLX's scripts/clone_mlx_model_fp16.py
(every BF16 tensor -> FP16, packed U32 weights untouched, config dtype -> float16), but done
IN PLACE on an APFS clone (cp -c) so only the converted bytes take new disk space.
CPU/numpy only. Each shard header is rewritten with dtype F16 and space-padded to its
original length, so data offsets do not move (safetensors allows trailing-space padding).
usage: make_fp16.py DIR [--scan-only]   -> writes DIR/fp16_conversion_report.json (or prints scan)
"""
import json, os, struct, sys
import numpy as np

D = sys.argv[1]; scan_only = "--scan-only" in sys.argv
FP16_MAX = 65504.0
TINY = 2.0 ** -24          # smallest FP16 subnormal; nonzero values below ~half of this flush to 0
NORMAL_MIN = 2.0 ** -14    # below this FP16 is subnormal (reduced precision)

def bf16_to_f32(u16): return (u16.astype(np.uint32) << 16).view(np.float32)

report = {"tensors": 0, "elements": 0, "bytes": 0, "nonfinite": [], "overflow": [], "flush_to_zero": [],
          "subnormal_elements": 0, "max_abs": 0.0, "max_abs_tensor": None, "max_rel_err": 0.0, "per_group": {}}
shards = sorted(f for f in os.listdir(D) if f.endswith(".safetensors"))
for sh in shards:
    p = os.path.join(D, sh)
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n))
    base = 8 + n; changed = False
    fh = open(p, "rb" if scan_only else "r+b")
    for k, m in hdr.items():
        if k == "__metadata__" or m["dtype"] != "BF16": continue
        s, e = m["data_offsets"]; fh.seek(base + s)
        u = np.frombuffer(fh.read(e - s), dtype=np.uint16)
        x = bf16_to_f32(u)
        fin = np.isfinite(x); a = np.abs(np.where(fin, x, 0))
        mx_ = float(a.max()) if a.size else 0.0
        grp = "vision" if ("vision" in k or "visual" in k) else ("mtp" if k.startswith("mtp.") else
              ("scales/biases" if k.endswith((".scales", ".biases")) else "other"))
        g = report["per_group"].setdefault(grp, {"tensors": 0, "elements": 0, "max_abs": 0.0})
        g["tensors"] += 1; g["elements"] += int(x.size); g["max_abs"] = max(g["max_abs"], mx_)
        report["tensors"] += 1; report["elements"] += int(x.size); report["bytes"] += e - s
        if mx_ > report["max_abs"]: report["max_abs"], report["max_abs_tensor"] = mx_, k
        if (~fin).any(): report["nonfinite"].append([k, int((~fin).sum())])
        if mx_ > FP16_MAX: report["overflow"].append([k, mx_, int((a > FP16_MAX).sum())])
        nz = a > 0
        ftz = int((nz & (a < TINY / 2)).sum())
        if ftz: report["flush_to_zero"].append([k, ftz, int(nz.sum())])
        report["subnormal_elements"] += int((nz & (a < NORMAL_MIN)).sum())
        h = x.astype(np.float16)
        big = a > NORMAL_MIN
        if big.any():
            rel = float(np.max(np.abs(h[big].astype(np.float32) - x[big]) / a[big]))
            report["max_rel_err"] = max(report["max_rel_err"], rel)
        if not scan_only:
            fh.seek(base + s); fh.write(h.tobytes())
            m["dtype"] = "F16"; changed = True
    fh.close()
    if changed:
        new = json.dumps(hdr, separators=(",", ":")).encode()
        assert len(new) <= n, (sh, len(new), n)
        new += b" " * (n - len(new))
        with open(p, "r+b") as f:
            f.seek(8); f.write(new)
    print(sh, "done", flush=True)

if not scan_only:
    cp = os.path.join(D, "config.json"); c = json.load(open(cp))
    if isinstance(c.get("text_config"), dict): c["text_config"]["dtype"] = "float16"
    if "dtype" in c: c["dtype"] = "float16"
    os.remove(cp)  # break the APFS clone of this small file before rewriting
    json.dump(c, open(cp, "w"), indent=2)
    json.dump(report, open(os.path.join(D, "fp16_conversion_report.json"), "w"), indent=1)
summary = {k: v for k, v in report.items() if not isinstance(v, list)}
summary.update({k: len(v) for k, v in report.items() if isinstance(v, list)})
print(json.dumps(summary, indent=1))
for k in ("nonfinite", "overflow", "flush_to_zero"):
    if report[k]: print(k, report[k][:10])
