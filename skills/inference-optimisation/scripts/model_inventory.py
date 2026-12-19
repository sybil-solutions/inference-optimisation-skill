#!/usr/bin/env python3
"""Inspect a safetensors model directory or GGUF v2/v3 file (headers only, never reads weights)
and emit a ready-to-edit ceiling.py JSON skeleton. Standard library only.

  python3 model_inventory.py /path/to/model_dir_or_file.gguf
"""
import json, math, os, struct, sys
from pathlib import Path

# GGML tensor type -> (block_size_elems, bytes_per_block)
GGML_TYPES = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
}


def classify_tensor(name):
    lo = name.lower()
    if any(k in lo for k in ("mtp", "draft", "nextn", "eagle")):
        return "draft_layer_gb"
    if any(k in lo for k in ("lm_head", "output.weight")):
        return "lm_head_gb"
    if any(k in lo for k in (".experts.", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "block_sparse_moe.experts")):
        return "experts_gb"
    if any(k in lo for k in ("embed_tokens", "token_embd", "wte.")):
        return "embed_gb"
    return "dense_gb"


def _read_safetensors_header(path):
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(hdr_len).decode("utf-8"))


def inventory_safetensors(model_dir):
    root = Path(model_dir)
    idx_path = root / "model.safetensors.index.json"
    if idx_path.is_file():
        with open(idx_path) as f:
            shards = sorted(set(json.load(f).get("weight_map", {}).values()))
        files = [root / s for s in shards]
    else:
        files = sorted(root.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files found in {model_dir}")

    buckets = {"dense_gb": 0, "experts_gb": 0, "lm_head_gb": 0, "draft_layer_gb": 0, "embed_gb": 0}
    seen = set()
    for fp in files:
        hdr = _read_safetensors_header(fp)
        for name, meta in hdr.items():
            if name == "__metadata__" or name in seen:
                continue
            seen.add(name)
            start, end = meta["data_offsets"]
            buckets[classify_tensor(name)] += max(0, end - start)

    cfg = {}
    cfg_path = root / "config.json"
    if cfg_path.is_file():
        with open(cfg_path) as f:
            cfg = json.load(f)

    n_layers = cfg.get("num_hidden_layers", 0)
    n_heads = cfg.get("num_attention_heads", 0)
    n_kv_heads = cfg.get("num_key_value_heads", n_heads)
    hidden = cfg.get("hidden_size", 0)
    head_dim = cfg.get("head_dim") or (hidden // n_heads if n_heads else 0)
    top_k = cfg.get("num_experts_per_tok", 0)
    n_experts = cfg.get("num_local_experts", cfg.get("num_experts", 0))
    kv_bytes = n_layers * 2 * n_kv_heads * head_dim * 2  # assume fp16/bf16 KV unless quantized

    return {
        "source": str(root),
        "format": "safetensors",
        "bandwidth_gbs": 0,
        "peak_tflops": 0,
        "mfu": 0.5,
        "dense_gb": round(buckets["dense_gb"] / 1e9, 9),
        "experts_gb": round(buckets["experts_gb"] / 1e9, 9),
        "lm_head_gb": round(buckets["lm_head_gb"] / 1e9, 9),
        "draft_layer_gb": round(buckets["draft_layer_gb"] / 1e9, 9),
        "top_k": top_k,
        "n_experts": n_experts,
        "attn_layers": n_layers,
        "attn_heads": n_heads,
        "head_dim": head_dim,
        "kv_bytes_per_token": kv_bytes,
        "spec": [{"drafts": 0, "accept": 1.0}],
        "contexts": [4096, 32768, 131072],
        "concurrency": [1, 4],
    }


def _gguf_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def _gguf_skip_val(f, vtype):
    fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if vtype in fixed:
        raw = f.read(fixed[vtype])
        if vtype == 4:
            return struct.unpack("<I", raw)[0]
        if vtype == 5:
            return struct.unpack("<i", raw)[0]
        if vtype == 10:
            return struct.unpack("<Q", raw)[0]
        if vtype == 11:
            return struct.unpack("<q", raw)[0]
        return None
    if vtype == 8:
        return _gguf_str(f)
    if vtype == 9:
        etype = struct.unpack("<I", f.read(4))[0]
        count = struct.unpack("<Q", f.read(8))[0]
        for _ in range(count):
            _gguf_skip_val(f, etype)
        return None
    raise ValueError(f"unknown GGUF metadata value type {vtype}")


def inventory_gguf(gguf_path):
    buckets = {"dense_gb": 0, "experts_gb": 0, "lm_head_gb": 0, "draft_layer_gb": 0, "embed_gb": 0}
    meta = {}
    with open(gguf_path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{gguf_path} is not a GGUF file (bad magic {magic!r})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {version}")
        for _ in range(n_kv):
            key = _gguf_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            val = _gguf_skip_val(f, vtype)
            if val is not None:
                meta[key] = val
        for _ in range(n_tensors):
            name = _gguf_str(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            ttype = struct.unpack("<I", f.read(4))[0]
            f.read(8)  # offset
            elems = math.prod(dims) if dims else 0
            bs, bb = GGML_TYPES.get(ttype, (1, 2))
            n_bytes = ((elems + bs - 1) // bs) * bb
            buckets[classify_tensor(name)] += n_bytes

    arch = meta.get("general.architecture", "")
    n_layers = meta.get(f"{arch}.block_count", 0)
    n_heads = meta.get(f"{arch}.attention.head_count", 0)
    n_kv_heads = meta.get(f"{arch}.attention.head_count_kv", n_heads)
    emb = meta.get(f"{arch}.embedding_length", 0)
    head_dim = meta.get(f"{arch}.attention.key_length") or (emb // n_heads if n_heads else 0)
    kv_bytes = n_layers * 2 * n_kv_heads * head_dim * 2
    return {
        "source": str(gguf_path),
        "format": f"gguf-v{version}",
        "bandwidth_gbs": 0,
        "peak_tflops": 0,
        "mfu": 0.5,
        "dense_gb": round(buckets["dense_gb"] / 1e9, 9),
        "experts_gb": round(buckets["experts_gb"] / 1e9, 9),
        "lm_head_gb": round(buckets["lm_head_gb"] / 1e9, 9),
        "draft_layer_gb": round(buckets["draft_layer_gb"] / 1e9, 9),
        "top_k": meta.get(f"{arch}.expert_used_count", 0),
        "n_experts": meta.get(f"{arch}.expert_count", 0),
        "attn_layers": n_layers,
        "attn_heads": n_heads,
        "head_dim": head_dim,
        "kv_bytes_per_token": kv_bytes,
        "spec": [{"drafts": 0, "accept": 1.0}],
        "contexts": [4096, 32768, 131072],
        "concurrency": [1, 4],
    }


def inventory(path):
    p = Path(path)
    if p.is_file() and p.suffix == ".gguf":
        return inventory_gguf(p)
    if p.is_dir():
        return inventory_safetensors(p)
    raise ValueError(f"expected a safetensors directory or .gguf file: {path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(json.dumps(inventory(sys.argv[1]), indent=2))
