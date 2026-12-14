"""MLX LoRA adapter from train_sft.py -> PEFT LoRA (adapter_config.json + adapter_model.safetensors).
The adapter is a delta on top of the model it was trained on (e.g. Qwen4-35B-A3B with the Pi-Agent v4 LoRA merged);
say so in the model card.
Mapping (inverse of build_pi.py's merge): MLX Δ = scale * (lora_b.T @ lora_a.T); PEFT Δ = (alpha/r) * (B @ A)
  -> A = lora_a.T [r, in], B = lora_b.T [out, r], alpha = scale * r.
usage: export_peft.py FINAL_DIR OUT_DIR [BASE_MODEL_NAME]
"""
import json, os, sys
import mlx.core as mx
import numpy as np
from safetensors.numpy import save_file
src, out = sys.argv[1], sys.argv[2]
base_name = sys.argv[3] if len(sys.argv) > 3 else "Qwen4-35B-A3B + Pi-Agent v4 LoRA merged"
meta = json.load(open(os.path.join(src, "adapter_meta.json")))
ad = mx.load(os.path.join(src, "adapters.safetensors"))
tensors, targets, r = {}, set(), None
for k in sorted(ad):
    if not k.endswith(".lora_a"): continue
    mod = k[:-len(".lora_a")]                                    # language_model.model.layers.N.xxx
    a = np.array(ad[k].astype(mx.float32)); b = np.array(ad[mod + ".lora_b"].astype(mx.float32))
    r = a.shape[1]
    pk = "base_model.model.model.language_model." + mod[len("language_model.model."):]
    tensors[pk + ".lora_A.weight"] = np.ascontiguousarray(a.T); tensors[pk + ".lora_B.weight"] = np.ascontiguousarray(b.T)
    targets.add(mod.split(".")[-1])
# sanity: PEFT delta == MLX delta for one module
k0 = next(k for k in sorted(ad) if k.endswith(".lora_a")); m0 = k0[:-len(".lora_a")]
d_mlx = meta["scale"] * (np.array(ad[m0 + ".lora_b"].astype(mx.float32)).T @ np.array(ad[k0].astype(mx.float32)).T)
p0 = "base_model.model.model.language_model." + m0[len("language_model.model."):]
d_peft = (meta["scale"] * r / r) * (tensors[p0 + ".lora_B.weight"] @ tensors[p0 + ".lora_A.weight"])
assert np.allclose(d_mlx, d_peft, atol=1e-6), "mapping check failed"
os.makedirs(out, exist_ok=True)
save_file(tensors, os.path.join(out, "adapter_model.safetensors"))
json.dump({"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": r, "lora_alpha": meta["scale"] * r, "lora_dropout": 0.0,
           "bias": "none", "target_modules": sorted(targets),
           "layers_to_transform": sorted({int(k.split(".layers.")[1].split(".")[0]) for k in tensors}),
           "base_model_name_or_path": base_name,
           "inference_mode": True}, open(os.path.join(out, "adapter_config.json"), "w"), indent=1)
print(json.dumps({"modules": len(tensors) // 2, "r": r, "alpha": meta["scale"] * r, "targets": sorted(targets)}))
