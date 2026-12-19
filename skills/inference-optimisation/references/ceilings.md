# Computing theoretical ceilings

Measure the hardware; don't trust the spec sheet. A device-to-device copy of a large buffer gives realistic bandwidth. A large square FP16/BF16 GEMM (4096³ and 8192³) gives realistic compute; the larger one shows thermal and clock drop. Practical ceilings below assume about 100% of *measured* bandwidth and about 50% of measured peak FLOPs.

## Decode (memory bound)

Bytes read per target forward at short context:

```
B_target = dense_weight_bytes                    # attention / linear-attention, shared experts, router, norms
         + expert_bytes × (top_k / n_experts)    # MoE: only routed experts are read
         + lm_head_bytes                         # often 10–25% of the total on large vocabularies!
         + kv_bytes_per_token × context          # grows with context; dominates at long context
         + recurrent_state_bytes × 2             # SSM / GDN state read + write, if hybrid
```

Use the checkpoint's tensor sizes, which already include quantization. Don't use parameter count × bits.

With speculative decoding (k drafts, accepted length `a` tokens per step):

```
verify_bytes ≈ dense + lm_head + expert_bytes × (1 − (1 − top_k/n_experts)^(k+1))   # union of routed experts
draft_bytes  ≈ k × (draft_layer_bytes + draft_lm_head_bytes)                         # prune the draft head!
bytes_per_emitted_token = (verify_bytes + draft_bytes) / a
c1_ceiling = measured_bandwidth / bytes_per_emitted_token
```

For a concurrency of N, dense weights are read once per step for all streams; experts follow the union of all rows' routing; KV is per stream. The aggregate ceiling therefore grows almost linearly with N until the expert union and per-stream KV dominate the bytes.

## Prefill (compute bound)

```
flops_per_token ≈ 2 × active_linear_params
                + 4 × n_full_attn_layers × n_heads × head_dim × position   (causal: average position = L/2)
                + linear-attention / SSM terms
prefill_ceiling(L) ≈ 0.5 × measured_peak_flops / mean_flops_per_token(L)
```

Int8/FP8 tensor cores double the peak for the parts that use them. For MoE, small per-expert row counts at a given chunk size lower GEMM efficiency; that is usually the biggest gap.

## TTFT, startup, KV

- **Short-prompt TTFT floor:** one forward pass (bytes ÷ bandwidth) plus tokenize and schedule. That is typically 30–60 ms on a laptop and a few ms on datacenter GPUs.
- **Startup floor:** weight bytes ÷ disk or page-cache speed, plus allocation. That is about 10 s when kernel JIT, autotune and graph-capture caches persist.
- **KV:** `bytes/token = n_kv_layers × 2 × n_kv_heads × head_dim × bytes_per_elem` (+ the draft layer's own KV). Then `max_full_length_streams = (memory_cap − weights − state − runtime) / (bytes/token × context)`.

## Worked example: Ornith-1.5-35B-A3B (Qwen3.5-MoE hybrid), EXL3 4 bpw, Intel Arc B390 iGPU

**Hardware (measured):**
- 115 GB/s copy bandwidth on 64 GB of LPDDR5X (153.6 GB/s spec).
- 35.8 TFLOPS FP16 at 4096³, dropping to 20 at 8192³.

**Model:** 40 layers: 30 GDN linear-attention plus 10 full-attention. 256 experts, top-8.

| Component | GB / target token |
|---|---:|
| Routed experts: 16.26 GB × 8/256 | 0.508 |
| Dense: GDN 0.515 + full attention 0.137 + shared expert 0.064 + router 0.042 | 0.758 |
| LM head (6-bit, 248K vocab) | 0.382 |
| **Total** | **1.648** |

**Single-user decode ceilings (practical, at 115 GB/s):**

| Mode | GB per emitted token | Ceiling |
|---|---:|---:|
| No speculation | 1.68 | 68 tok/s |
| 1 MTP draft, full draft head, a = 1.85 | 1.38 | 83 tok/s |
| 1 draft, pruned 32K-token draft head | 1.19 | 97 tok/s |
| 2 drafts, a ≈ 2.5 | 1.11 | ~103 tok/s |

The pruned draft head, about 8× fewer head bytes, was worth more than an extra draft.

**What happened in practice:**

- **c1 decode:** it reached ~53 tok/s, about 55% of the ceiling. The model's MTP head accepted only ~14% at depth 2, so the 2-draft row was unreachable. The remaining gap was the quantized GEMV kernels, at ~76 GB/s effective in the verify graph.
- **Prefill:** about 670 tok/s practical at 256K versus 628 achieved. Long-context prefill was close to its ceiling.
- **KV cache:** FP8 KV is 10,240 B/token, so 2.7 GB per 256K stream. Four full-length streams fit in about 11 GB under a 46 GiB cap.

`scripts/ceiling.py` does this arithmetic from a small JSON of component sizes.

## Measured example: NVIDIA RTX PRO 6000 Blackwell (`sm_120`), BF16 vs FP8 vs NVFP4

**Hardware (measured, Driver 595.99.02, CUDA 13.2, vLLM 0.35.0 / PyTorch 2.14.0+cu132 / FlashInfer 0.7.6.post1):**
- **1,468.2 GB/s** median D2D copy bandwidth (1,475.5 GB/s peak; 82% of 1,792 GB/s GDDR7 spec).
- Square GEMM at `8192³` (median): **419.3 TFLOPS** BF16, **367.9 TFLOPS** FP16, **762.7 TFLOPS** FP8→BF16, **738.9 TFLOPS** FP8→FP32 (**1.76×** BF16, confirming full `1.0x` workstation plain-FP8 rate vs GeForce `sm_120` `0.5x` cap; #34).

**Model:** `Qwen3-8B` (dense, 36 layers, 32Q/8KV heads, `head_dim=128`, `max_model_len=40960`, `enable_thinking=false`, `--gpu-memory-utilization 0.28`, interleaved BF16 control drift 0.26%):

| Precision | Checkpoint | c1 decode | % of 4K ceil | c4 agg | Prefill ~3K | Prefill ~21.5K | Long decode @21.5K | TTFT | Needle |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16** | `Qwen/Qwen3-8B` | 94.8 tok/s | 102% | 377.6 tok/s | 23,387 tok/s | 16,118 tok/s | 80.6 tok/s | 22.3 ms | 3/3 |
| **FP8** | `Qwen/Qwen3-8B-FP8` | 153.2 tok/s | 92% | 608.5 tok/s | 33,477 tok/s | 20,016 tok/s | 119.4 tok/s | 14.1 ms | 3/3 |
| **NVFP4** | `nvidia/Qwen3-8B-NVFP4` | 218.1 tok/s | 81% | 872.7 tok/s | 53,211 tok/s | 28,809 tok/s | 182.6 tok/s | 9.9 ms | 3/3 |

At BF16, single-user decode reaches ~98% of measured D2D weight bandwidth; at NVFP4, kernel overhead and the unquantized BF16 `lm_head` (1.25 GB) cap decode at ~81% of the bandwidth ceiling while lifting prefill 2.28× and KV capacity 4.1× (234K vs 57K tokens in the same VRAM cap).
