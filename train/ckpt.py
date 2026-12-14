"""Atomic checkpoints with resume for MLX LoRA training.

save(dir, step, adapters, optimizer, extra): writes dir/step_XXXXXXXX.tmp/ then renames it to step_XXXXXXXX/
  (adapters.safetensors, optimizer.safetensors, state.json incl. data cursor + RNG seed); keeps the last `keep`.
load_latest(dir) -> (step, adapters_dict, optimizer_state_dict, extra) or None. Incomplete .tmp dirs are ignored.
"""
import json, os, shutil, glob
import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

def save(d, step, adapters, optimizer=None, extra=None, keep=3):
    os.makedirs(d, exist_ok=True)
    final = os.path.join(d, f"step_{step:08d}"); tmp = final + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    mx.save_safetensors(os.path.join(tmp, "adapters.safetensors"), dict(tree_flatten(adapters)))
    if optimizer is not None:
        st = dict(tree_flatten(optimizer.state))
        mx.save_safetensors(os.path.join(tmp, "optimizer.safetensors"), {k: v for k, v in st.items() if isinstance(v, mx.array)})
    json.dump({"step": step, **(extra or {})}, open(os.path.join(tmp, "state.json"), "w"))
    os.replace(tmp, final)
    for old in sorted(glob.glob(os.path.join(d, "step_????????")))[:-keep]:
        shutil.rmtree(old, ignore_errors=True)
    return final

def load_latest(d):
    steps = sorted(p for p in glob.glob(os.path.join(d, "step_????????")) if os.path.exists(os.path.join(p, "state.json")))
    if not steps: return None
    p = steps[-1]
    extra = json.load(open(os.path.join(p, "state.json")))
    adapters = tree_unflatten(list(mx.load(os.path.join(p, "adapters.safetensors")).items()))
    opt = os.path.join(p, "optimizer.safetensors")
    opt_state = tree_unflatten(list(mx.load(opt).items())) if os.path.exists(opt) else None
    return extra["step"], adapters, opt_state, extra

class StopFlag:
    """Install once; training loops check `flag.stop` after each step, then save() and exit 0.
    coding/scripts/night.sh sends SIGTERM when the night window ends and waits for the trainer to exit."""
    def __init__(self):
        import signal
        self.stop = False
        signal.signal(signal.SIGTERM, self._h); signal.signal(signal.SIGINT, self._h)
    def _h(self, *a): self.stop = True
