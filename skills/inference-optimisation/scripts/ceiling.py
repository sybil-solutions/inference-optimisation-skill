#!/usr/bin/env python3
"""Theoretical ceilings for decode / prefill / KV from a small JSON of measured hardware and model sizes.

  python3 ceiling.py model.json

Example model.json (Ornith-1.5-35B-A3B EXL3 4bpw on an Arc B390 iGPU; sizes in GB from the checkpoint):
{
  "bandwidth_gbs": 115, "peak_tflops": 36, "mfu": 0.5,
  "dense_gb": 0.758, "experts_gb": 16.26, "top_k": 8, "n_experts": 256, "lm_head_gb": 0.382,
  "active_params_b": 2.43, "attn_layers": 10, "attn_heads": 16, "head_dim": 256,
  "kv_bytes_per_token": 10240, "draft_layer_gb": 0.03, "draft_head_gb": 0.05,
  "spec": [{"drafts": 0, "accept": 1.0}, {"drafts": 1, "accept": 1.74}, {"drafts": 2, "accept": 2.5}],
  "contexts": [4096, 32768, 131072, 262144], "concurrency": [1, 4]
}
Optional fields:
  recurrent_state_gb, state_per_verify_row (for hybrid SSM/GDN models),
  head_dim_qk, head_dim_v (for asymmetric MLA attention),
  draft_kv_bytes_per_token, kv_per_verify_row, extra_flops_per_token.
Dense models: set experts_gb to 0. draft_head_gb is the draft LM head as read per draft step (prune it!).
"""
import json, sys


def attn_flops_per_token(m, pos):
    """Causal attention FLOPs per token at context position `pos`, supporting asymmetric MLA dims."""
    d_qk = m.get("head_dim_qk", m.get("head_dim", 0))
    d_v = m.get("head_dim_v", m.get("head_dim", 0))
    return 2 * m.get("attn_layers", 0) * m.get("attn_heads", 0) * (d_qk + d_v) * pos


def decode_ceiling(m, drafts, accept, ctx=0, n=1):
    """Aggregate decode ceiling (tok/s) bounded by both memory bandwidth and compute roofline."""
    union = 1 - (1 - m["top_k"] / m["n_experts"]) ** ((drafts + 1) * n) if m.get("experts_gb") else 0
    verify = m["dense_gb"] + m["lm_head_gb"] + m.get("experts_gb", 0) * union
    verify += n * m.get("kv_bytes_per_token", 0) * ctx / 1e9 * (drafts + 1 if m.get("kv_per_verify_row") else 1)
    if m.get("recurrent_state_gb"):
        verify += 2 * n * m["recurrent_state_gb"] * (drafts + 1 if m.get("state_per_verify_row") else 1)
    # Draft weights are read once per batched step across all n streams; draft KV (if any) scales with n.
    draft = drafts * (m.get("draft_layer_gb", 0) + m.get("draft_head_gb", m["lm_head_gb"]))
    if drafts and m.get("draft_kv_bytes_per_token"):
        draft += drafts * n * m["draft_kv_bytes_per_token"] * ctx / 1e9
    bw_cap = m["bandwidth_gbs"] / ((verify + draft) / (accept * n))
    if m.get("peak_tflops") and m.get("active_params_b"):
        linear = 2 * m["active_params_b"] * 1e9
        step_flops = (drafts + 1) * n * (linear + attn_flops_per_token(m, ctx) + m.get("extra_flops_per_token", 0))
        if step_flops > 0:
            compute_cap = m.get("mfu", 0.5) * m["peak_tflops"] * 1e12 / step_flops * (accept * n)
            return min(bw_cap, compute_cap)
    return bw_cap


def prefill_ceiling(m, L):
    linear = 2 * m["active_params_b"] * 1e9
    attn = attn_flops_per_token(m, L / 2)
    return m["mfu"] * m["peak_tflops"] * 1e12 / (linear + attn + m.get("extra_flops_per_token", 0))


def main(path):
    with open(path) as f:
        m = json.load(f)
    contexts = m.get("contexts", [0])
    specs = m.get("spec", [{"drafts": 0, "accept": 1.0}])
    print(f"bandwidth {m['bandwidth_gbs']} GB/s, peak {m['peak_tflops']} TFLOPS, MFU {m['mfu']}")
    for n in m.get("concurrency", [1]):
        print(f"\nDecode ceiling, concurrency {n} (aggregate tok/s):")
        print("  drafts accept" + "".join(f"{c // 1024:>8}K" for c in contexts))
        for s in specs:
            row = "".join(f"{decode_ceiling(m, s['drafts'], s['accept'], c, n):9.0f}" for c in contexts)
            print(f"  {s['drafts']:>6} {s['accept']:>6}{row}")
        if len(specs) > 1:
            best = []
            for c in contexts:
                top = max(specs, key=lambda s: decode_ceiling(m, s["drafts"], s["accept"], c, n))
                best.append(f"{c // 1024}K:k*={top['drafts']}")
            print("  Best draft depth:", "  ".join(best))
    print("\nPrefill ceiling (tok/s, practical):")
    for L in m.get("contexts", [4096]):
        print(f"  {L // 1024:>4}K {prefill_ceiling(m, L):8.0f}")
    if m.get("kv_bytes_per_token"):
        max_ctx = max(contexts) if contexts else 262144
        label = f"{max_ctx // 1024}K" if max_ctx and max_ctx % 1024 == 0 else str(max_ctx)
        print(f"\nKV: {m['kv_bytes_per_token'] * max_ctx / 1e9:.2f} GB per {label}-token stream")


if __name__ == "__main__":
    main(sys.argv[1]) if len(sys.argv) > 1 else sys.exit(__doc__)
