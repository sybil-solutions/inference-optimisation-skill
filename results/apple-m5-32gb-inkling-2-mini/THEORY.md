# Theoretical Ceilings — Inkling-2-Mini on Apple M5

## Measured Hardware Inventory (`Mac17,4`, MacBook Air M5)

Measured directly on this machine using MLX Metal microbenchmarks (not spec sheet):
- **Chip**: Apple M5 (`applegpu_g17g`), 10 CPU cores (4 Super + 6 Efficiency), 10 GPU cores (Metal 4 / MPP Neural Accelerators)
- **Unified Memory**: 32 GB (`max_recommended_working_set_size = 25.0 GiB`, `max_buffer_length = 18.7 GiB`)
- **Measured Memory Bandwidth**:
  - Device copy/add (1024 MB): **131.6 GB/s** median (`132.1 GB/s` best)
  - Read-only reduction (1024 MB): **130.9 GB/s** median (`134.6 GB/s` best)
- **Measured Compute (FP16 / BF16 GEMM)**:
  - `4096³`: **13.34 TFLOPS** median (`13.79 TFLOPS` best)
  - `8192³` (sustained thermal): **9.72 TFLOPS** median (`9.76 TFLOPS` best)

## Model Architecture (`Inkling-2-Mini`)

- **Physical structure**: 24 physical decoder layers, looped to **48 virtual visits** (layers 0–5 once, layers 6–17 **3×**, layers 18–23 once)
- **Hidden / Vocab**: `hidden_size = 2304`, `vocab_size = 201024` (unpadded `200058`), `24` Q heads / `8` KV heads (`head_dim = 128`)
- **MoE**: 128 routed experts, `top_k = 8`, `intermediate_size = 1152`
- **Attention**: 8 global KV visits + 40 SWA-1024 visits + ShortConv-4

## Exact Byte Accounting & Ceilings

### 1. Strata `Inkling-2-Mini-SQ-15.strata` (14.35 GB / 13.36 GiB)
- **Trunk dense**: `1.018 GB` (per-layer weights: `438.8 MB` BF16 + `425.3 MB` Q8_ROW + `154.2 MB` F32 controllers/norms; layers 6–17 read 3×) → `~2.15 GB` read per token
- **LM head (`S6_K`)**: `0.358 GB`
- **Routed experts (`12.28 GB` total across 3072 experts)**: `8/128 × 48 visits` → `~1.535 GB` active per token
- **Total plain decode bytes/token**: **`~4.04 GB/token`**
- **Plain decode theoretical ceiling** (`131.6 GB/s / 4.04 GB`): **`~32.6 tok/s`**
- **Observed Strata plain decode**: `27.0–27.2 tok/s` (`83%` of plain ceiling)

### 2. Official Weights + `--target-bits 8` + DFlash 2 (Estimated)
- Quantizing BF16/F32 dense trunk + LM head to 8-bit reduces dense+head read bytes by ~30–40% (`~2.85 GB/token` plain → **`~46.2 tok/s`** plain ceiling).
- With DFlash 2 speculative decoding (`drafts = 4..6`, `accept = 3.8..4.8` tokens/step) and grouped MoE verify, practical decode ceiling rises to **`~65–85 tok/s`** (content-dependent: prose/chat lower, code/math higher).

### 3. Prefill & KV Cache Ceilings
- **Prefill practical ceiling** (`0.5 × 9.72..13.34 TFLOPS` / `~10.8 GFLOP/token + attn`): **`~450–618 tok/s`** at 4K, **`~400–550 tok/s`** at 32K.
- **KV cache footprint**:
  - Target global KV (8 visits, FP16): `32 KiB/token` (`1.07 GB` at 32K, `2.15 GB` at 64K) + `~0.17 GB` SWA/ShortConv.
  - Target global KV (FP8 / 8-bit): `16 KiB/token` (`0.54 GB` at 32K, `1.07 GB` at 64K) + `~0.09 GB` SWA/ShortConv.
