"""Build Qwen4-35B-A3B-Pi-Agent-v4 oQ4e-mtp by patching an APFS clone of the
mlx-community oQ4e-mtp build with the 310 LoRA-merged tensors.

For each LoRA target:
  base BF16 tensor (HTTP range from Qwen/Qwen4-35B-A3B @ REV)
  -> W' = bf16_rne( fp32(W) + (alpha/r) * B @ A )        (PEFT merge_and_unload math)
  -> oMLX oQ _weighted_affine_quantize(W', group_size, bits=8, uniform importance)
  -> overwrite weight/scales/biases bytes in place in the cloned shard (same shapes/dtypes).
usage: build_pi.py OUT_DIR ADAPTER_DIR BASE_INDEX AUDIT_JSON
  OUT_DIR     APFS clone of the quantized MLX build (cp -c -R src dst), patched in place
  ADAPTER_DIR PEFT adapter folder (adapter_config.json + adapter_model.safetensors)
  BASE_INDEX  model.safetensors.index.json of the original BF16 model (maps tensor -> shard)
  AUDIT_JSON  output: per-tensor relative change and 8-bit reconstruction error
Needs the oMLX Python package importable (it provides the oQ quantizer).
"""
import sys, os, json, struct, time, concurrent.futures as cf
import numpy as np, mlx.core as mx

out, adir, base_index, audit_path = sys.argv[1:5]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hfrange
from omlx import oq

def st_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n

cfg = json.load(open(os.path.join(adir, "adapter_config.json")))
scale = cfg["lora_alpha"] / cfg["r"]
apath = os.path.join(adir, "adapter_model.safetensors")
ah, aoff = st_header(apath)
af = open(apath, "rb")
def aread(k):
    m = ah[k]; s, e = m["data_offsets"]; af.seek(aoff + s)
    return np.frombuffer(af.read(e - s), dtype=np.float32).reshape(m["shape"])

pairs = {}
for k in ah:
    if k == "__metadata__": continue
    t = k[len("base_model.model."):]
    for sfx, slot in ((".lora_A.weight", "A"), (".lora_B.weight", "B")):
        if t.endswith(sfx): pairs.setdefault(t[:-len(sfx)] + ".weight", {})[slot] = k
assert len(pairs) == 310 and all(len(v) == 2 for v in pairs.values())

bidx = json.load(open(base_index))["weight_map"]
midx = json.load(open(os.path.join(out, "model.safetensors.index.json")))["weight_map"]
qcfg = json.load(open(os.path.join(out, "config.json")))["quantization"]

def mlx_key(base_key):
    assert base_key.startswith("model.language_model.")
    return "language_model.model." + base_key[len("model.language_model."):]

# prefetch base tensors in parallel (network bound), process sequentially (GPU)
targets = sorted(pairs)
pool = cf.ThreadPoolExecutor(8)
futs = {t: pool.submit(hfrange.fetch, bidx[t], t) for t in targets}

def bf16_to_f32(u16): return (u16.astype(np.uint32) << 16).view(np.float32)
def f32_to_bf16(f):
    u = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

headers = {}
audit = {"scale": scale, "tensors": {}}
t0 = time.time()
for i, t in enumerate(targets):
    w16 = futs.pop(t).result()
    A = aread(pairs[t]["A"]); B = aread(pairs[t]["B"])
    w = bf16_to_f32(w16)
    delta = scale * (B.astype(np.float32) @ A.astype(np.float32))
    assert delta.shape == w.shape, (t, delta.shape, w.shape)
    m16 = f32_to_bf16(w + delta)
    mk = mlx_key(t); mod = mk[:-len(".weight")]; qc = qcfg[mod]
    assert qc["bits"] == 8 and qc.get("mode", "affine") == "affine", (mod, qc)
    wm = mx.array(bf16_to_f32(m16)).astype(mx.bfloat16)  # exact (bf16 -> f32 -> bf16)
    qw, qs, qb = oq._weighted_affine_quantize(wm, qc["group_size"], 8, mx.ones((wm.shape[-1],), mx.float32))
    mx.eval(qw, qs, qb)
    shard = midx[mk]
    assert midx[mod + ".scales"] == shard and midx[mod + ".biases"] == shard
    p = os.path.join(out, shard)
    if p not in headers: headers[p] = st_header(p)
    h, hoff = headers[p]
    with open(p, "r+b") as f:
        for name, arr, dt in ((mk, qw, "U32"), (mod + ".scales", qs, "BF16"), (mod + ".biases", qb, "BF16")):
            meta = h[name]
            assert meta["dtype"] == dt and list(meta["shape"]) == list(arr.shape), (name, meta, arr.shape, arr.dtype)
            raw = np.array(arr.view(mx.uint32) if dt == "U32" else arr.view(mx.uint16), copy=False).tobytes()
            s, e = meta["data_offsets"]; assert len(raw) == e - s
            f.seek(hoff + s); f.write(raw)
    # quality numbers: merged weight vs its 8-bit reconstruction
    deq = mx.dequantize(qw, qs, qb, group_size=qc["group_size"], bits=8).astype(mx.float32)
    wmf = wm.astype(mx.float32)
    qerr = float(mx.sqrt(mx.sum((deq - wmf) ** 2)).item())
    audit["tensors"][t] = {
        "rel_delta": float(np.linalg.norm(delta) / np.linalg.norm(w)),
        "shifted": float(np.mean(m16 != w16)),
        "rel_q8_err": qerr / float(np.linalg.norm(bf16_to_f32(m16))),
        "group_size": qc["group_size"], "shard": shard,
    }
    if i % 20 == 0 or i == len(targets) - 1:
        print(f"[{i+1}/{len(targets)}] {t} {time.time()-t0:.0f}s", flush=True)

v = audit["tensors"].values()
audit["summary"] = {k: sum(x[k] for x in v) / len(v) for k in ("rel_delta", "shifted", "rel_q8_err")}
audit["summary"]["n"] = len(audit["tensors"])
json.dump(audit, open(audit_path, "w"), indent=1)
print(json.dumps(audit["summary"]))
