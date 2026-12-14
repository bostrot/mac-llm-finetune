"""Shared helpers for LoRA training on Qwen4-35B-A3B oQ builds with oMLX's own (vendored) model code.

- load_for_training(dir): configures oMLX's Qwen4 runtime exactly like serving with SSD N-gram Offload
  (PLE table memory-mapped, MTP off), loads through mlx-vlm, freezes everything, and disables the
  inference-only Metal kernels that have no VJP (depthwise conv); GDN switches to its differentiable
  ops path automatically in model.train(). Sequences must stay below the QSA sparse start (~2048 tokens).
- apply_lora(model): LoRA on exactly the Pi-Agent's 310 targets (10x q/k/v/o, 30x GDN in_proj_qkv/z/a/b + out_proj,
  40x shared_expert gate/up/down). Vision and MTP untouched.
- seq_logprob(model, prompt_ids, resp_ids): summed log p(resp | prompt) (fp32 log-softmax, chunked over the vocab).
"""
import os, sys, json, re
# oMLX ships its own patched mlx-vlm model code; with a Homebrew install it lives here (override with OMLX_SITE_PACKAGES)
OMLX_SP = os.environ.get("OMLX_SITE_PACKAGES", "/opt/homebrew/opt/omlx/libexec/lib/python3.11/site-packages")
if OMLX_SP not in sys.path and os.path.isdir(OMLX_SP): sys.path.append(OMLX_SP)
import mlx.core as mx, mlx.nn as nn
from mlx.utils import tree_flatten

TARGET_RE = re.compile(r"^language_model\.model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|mlp\.shared_expert\.(gate|up|down)_proj)$")

class Tok:
    def __init__(self, processor):
        self.t = getattr(processor, "tokenizer", processor)
    def encode(self, s):
        return self.t.encode(s, add_special_tokens=False)
    def chat_ids(self, messages, response=None, tools=None):
        """Prompt ids (generation prompt, thinking off); with `response`, prompt+response ids incl. the end token."""
        kw = dict(tokenize=True, enable_thinking=False)
        if tools: kw["tools"] = tools
        p = list(self.t.apply_chat_template(messages, add_generation_prompt=True, **kw))
        p = [int(x) for x in (p[0] if p and isinstance(p[0], list) else p)]
        if response is None: return p
        amsg = response if isinstance(response, dict) else {"role": "assistant", "content": response}
        full = self.t.apply_chat_template(messages + [amsg], add_generation_prompt=False, **kw)
        full = [int(x) for x in (full[0] if full and isinstance(full[0], list) else full)]
        # trailing newline after the end token is template formatting, not a target
        if full[:len(p)] == p: return full
        assert isinstance(response, str), "tool-call message did not extend the prompt"
        return p + self.encode(response) + [self.t.convert_tokens_to_ids("<|im_end|>")]

def disable_inference_kernels():
    """Route oMLX's Qwen4 forward through plain MLX ops (all differentiable): the fused Metal kernels
    (hyper-connection mean/write, fused attention prologue/SDPA gate, depthwise conv) have no VJP."""
    from mlx_vlm.models.qwen4_exp import language as L, hc_fused, attn_fused
    if hasattr(L, "_DEPTHWISE_CONV_STATE"): L._DEPTHWISE_CONV_STATE["enabled"] = False
    if hasattr(L, "_EAGER_DISPATCH"): L._EAGER_DISPATCH = False  # mx.async_eval inside forward breaks value_and_grad
    hc_fused._DISABLED = True
    for f in ("compatible", "prefill_compatible", "dense_compatible", "write_enabled", "enabled"):
        if hasattr(hc_fused, f): setattr(hc_fused, f, lambda *a, **k: False)
    attn_fused.MAX_ROWS = 0
    for f in ("ready", "prep_ready", "rows_available"):
        if hasattr(attn_fused, f): setattr(attn_fused, f, lambda *a, **k: False)
    if hasattr(attn_fused, "row_plan"): attn_fused.row_plan = lambda *a, **k: None

def load_for_training(model_dir):
    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime
    mode = configure_qwen4_exp_runtime(model_dir, mode="mmap", mtp_enabled=False)
    from omlx.utils.model_loading import ensure_model_code_trusted
    try: ensure_model_code_trusted(model_dir)
    except TypeError: pass
    import mlx_vlm
    model, processor = mlx_vlm.load(model_dir, trust_remote_code=True, lazy=True)
    disable_inference_kernels()
    model.freeze()
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    dtype = cfg.get("text_config", {}).get("dtype") or cfg.get("dtype") or "bfloat16"
    lm = model.language_model
    def lm_logits(ids):
        out = lm(ids)
        return out.logits if hasattr(out, "logits") else out
    model.lm_logits = lm_logits
    return model, Tok(processor), {"ple_mode": mode, "dtype": dtype}

def apply_lora(model, rank=16, scale=2.0, dropout=0.0, min_layer=0):
    from mlx_vlm.trainer.peft.lora_layers import LoRALinear
    targets = [(n, m) for n, m in model.named_modules() if TARGET_RE.match(n) and isinstance(m, (nn.Linear, nn.QuantizedLinear))
               and int(n.split(".layers.")[1].split(".")[0]) >= min_layer]
    for name, mod in targets:
        parent_name, attr = name.rsplit(".", 1)
        parent = model
        for part in parent_name.split("."):
            parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
        setattr(parent, attr, LoRALinear.from_base(mod, r=rank, dropout=dropout, scale=scale))
    return len(targets)

def lora_params_count(model):
    return sum(v.size for k, v in tree_flatten(model.trainable_parameters()))

def seq_logprob(model, prompt_ids, resp_ids, chunk=256):
    """sum_t log p(resp_t | prompt, resp_<t). prompt_ids/resp_ids: 1-D mx arrays."""
    ids = mx.concatenate([prompt_ids, resp_ids])[None]
    logits = model.lm_logits(ids[:, :-1])
    start = prompt_ids.size - 1
    lg = logits[0, start:]
    tgt = resp_ids
    total = mx.array(0.0, mx.float32)
    for i in range(0, lg.shape[0], chunk):
        l = lg[i:i + chunk].astype(mx.float32)
        lse = mx.logsumexp(l, axis=-1)
        pick = mx.take_along_axis(l, tgt[i:i + chunk][:, None], axis=-1)[:, 0]
        total = total + mx.sum(pick - lse)
    return total

def token_logprobs(model, prompt_ids, resp_ids):
    """Per-token log p(resp_t | ...) as a 1-D fp32 array."""
    ids = mx.concatenate([prompt_ids, resp_ids])[None]
    lg = model.lm_logits(ids[:, :-1])[0, prompt_ids.size - 1:].astype(mx.float32)
    return mx.take_along_axis(lg, resp_ids[:, None], axis=-1)[:, 0] - mx.logsumexp(lg, axis=-1)

def set_lora_scale(model, value):
    """value None restores the trained scale; 0.0 turns every LoRA off (reference = Pi)."""
    from mlx_vlm.trainer.peft.lora_layers import LoRALinear
    for _, m in model.named_modules():
        if isinstance(m, LoRALinear):
            if value is None: m.scale = getattr(m, "_scale0", m.scale)
            else:
                if not hasattr(m, "_scale0"): m._scale0 = m.scale
                m.scale = value

def enable_grad_checkpointing(model):
    """mx.checkpoint around every decoder layer class (one per distinct type)."""
    from mlx_vlm.trainer.core import grad_checkpoint
    seen = set()
    for layer in model.language_model.model.layers:
        if type(layer) not in seen:
            seen.add(type(layer)); grad_checkpoint(layer)
    return [t.__name__ for t in seen]

def set_memory_cap(gb):
    try: mx.set_memory_limit(int(gb * 2**30))
    except AttributeError: mx.metal.set_memory_limit(int(gb * 2**30))

def set_train_layers(model, min_layer):
    """Training mode (differentiable GDN ops path) only where gradients flow: layers >= min_layer.
    Lower layers stay in inference mode and keep their fast kernels (no VJP needed there)."""
    model.train()
    for i, layer in enumerate(model.language_model.model.layers):
        if i < min_layer: layer.eval()
