"""Fetch single tensors from HF safetensors shards via HTTP range requests."""
import json, struct, urllib.request, numpy as np, os, concurrent.futures as cf
REPO=os.environ.get("HF_BASE_REPO","Qwen/Qwen4-35B-A3B"); REV=os.environ.get("HF_BASE_REV","c93e56b88723044caa5fb44d752795e41f7a0cc8")
BASE=f"https://huggingface.co/{REPO}/resolve/{REV}/"
_hdr={}
def _get(url, a, b):
    for i in range(6):
        try:
            req=urllib.request.Request(url, headers={"Range":f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                d=r.read()
            if len(d)==b-a+1: return d
        except Exception as e:
            err=e
    raise RuntimeError(f"range fetch failed {url} {a}-{b}")
def header(shard):
    if shard not in _hdr:
        n=struct.unpack("<Q",_get(BASE+shard,0,7))[0]
        _hdr[shard]=(json.loads(_get(BASE+shard,8,8+n-1)), 8+n)
    return _hdr[shard]
def fetch(shard, key):
    h,off=header(shard); m=h[key]; s,e=m["data_offsets"]
    assert m["dtype"]=="BF16"
    return np.frombuffer(_get(BASE+shard,off+s,off+e-1),dtype=np.uint16).reshape(m["shape"])
