# Qwen4-35B-A3B (`UD-Q4_K_XL`) on NVIDIA A100-SXM4-40GB — Theoretical Ceilings

## 1. Hardware Inventory (Measured 2026-12-30)

- **GPU:** `NVIDIA A100-SXM4-40GB` (`42,405,855,232 B` = `39.49 GiB` usable VRAM)
- **Measured Device Copy Bandwidth:** `1,374.26 GB/s` (88.4% of 1,555 GB/s HBM2e spec)
- **Measured FP16 GEMM:** `265.62 TFLOPS` (`4096³`), `263.81 TFLOPS` (`8192³`) (85.1% of 312 TFLOPS spec)
- **Clocks under load:** `1410 MHz SM`, `1215 MHz Mem`, `41–44 °C`
- **Host:** `83.5 GB` High-RAM, 12 vCPUs
- **Engine:** `llama.cpp 1.2.0-dev` (`b13810`, commit `2bbde6cd1`, CUDA 12.8)
- **Model:** `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` (Dynamic v3.5, built-in Q5_K MTP head) + `mmproj-BF16.gguf` (`902.8 MB`)
- **Constraints:** GPU VRAM `< 38 GiB` (`38,912 MiB`), `262,144` (256K) per-slot context, retain `--mmproj`, lossless optimizations only.

## 2. Exact Weight Breakdown (Measured via `gguf.GGUFReader`)

| Category | Exact Bytes | Size (GB) | Placement / Role |
|---|---:|---:|---|
| `routed_experts` (40 main + 1 MTP layer, 256 experts, top-8) | `21,944,598,528` | `21.945 GB` | GPU VRAM (`8/256` active/tok = `0.669 GB` across 40 main layers) |
| `sparse_attn` (10 QSA layers + Gated Residual attn projections) | `1,323,342,848` | `1.323 GB` | GPU VRAM (100% active) |
| `other_dense` (routers, norms, Gated Residual FFN projections) | `316,381,184` | `0.316 GB` | GPU VRAM (100% active) |
| `linear_attn` (30 Gated DeltaNet SSM/conv layers) | `275,618,304` | `0.276 GB` | GPU VRAM (100% active) |
| `shared_expert` (40 layers, 1 shared expert) | `136,192,000` | `0.136 GB` | GPU VRAM (100% active) |
| `lm_head` (`output.weight`, Q8_0, 248,320 vocab) | `540,344,320` | `0.540 GB` | GPU VRAM (100% active) |
| `token_embd` (`token_embd.weight`, Q8_0) | `540,344,320` | `0.540 GB` | GPU VRAM (1-row lookup, ~2 KB/tok) |
| `mtp_builtin` (`blk.40.nextn.*` projection tensors) | `8,724,480` | `0.009 GB` | GPU VRAM (used only during MTP draft) |
| `engram` (`per_layer_token_embd.weight`, IQ4_NL, 10M n-grams) | `11,520,258,048` | `11.520 GB` | CPU RAM (`-ot per_layer_token_embd=CPU`) — sparse row lookup at layer 2 |
| `mmproj-BF16.gguf` (vision encoder) | `902,822,144` | `0.903 GB` | GPU VRAM (idle during text decode) |

**Total GPU-resident weights (with Engram on CPU):** `25.09 GB` (`23.37 GiB`) + `0.90 GB` (`0.84 GiB` mmproj) = **`24.21 GiB`**, leaving `~13.8 GiB` under the `38 GiB` cap for KV cache, GDN recurrent states, compute buffers, and speculative decoding state.

## 3. Theoretical Ceilings

### A. Single-User Decode (`c1`, Short Context, No Draft)
- **Active GPU bytes read per token:**
  - Dense active weights (`40/41` of `sparse_attn + other_dense + linear_attn + shared_expert`): `~2.00 GB`
  - Active routed experts (`8/256 × 40/41 × 21.945 GB`): `0.669 GB`
  - LM head (`output.weight`): `0.540 GB`
  - **Total active bytes/token:** `~3.21 GB/tok`
- **Pure HBM bandwidth ceiling:** `1,374.26 GB/s ÷ 3.21 GB/tok` = **`428 tok/s`**
- **Practical ceiling (no draft):** Qwen4 executes 40 layers of hybrid Gated DeltaNet + 4-branch Gated Residual + 256-expert MoE + CPU engram lookup at layer 2. Even on an 8,000 GB/s B200, mainline `llama.cpp` achieves ~`167 tok/s` without draft (~6 ms/tok launch/dispatch floor). Hence single-token decode is heavily dispatch/latency-bound, making speculative decoding the #1 lever.

### B. Speculative Decoding (`draft-mtp` / `draft-dflash`)
- Each MTP draft step reads 1 layer + `lm_head` (`~0.59 GB` built-in Q5_K or `~0.65 GB` standalone Q8_0), ~18–20% of target active bytes, amortizing both target HBM reads and per-layer launch overhead across `1 + accepted` tokens.

### C. Prefill (`42.9K` Context)
- Active parameters `≈ 3B` → `~6 GFLOPs/tok` dense/MoE compute.
- At 50% of measured A100 FP16 GEMM (`132.8 TFLOPS`): raw GEMM ceiling `~22,000 tok/s` (short prompt); at 48K, sparse attention indexer + MoE routing/dequantization lowers practical ceiling to **`~4,000–7,000 tok/s`**. Increasing `-ub` from `512` to `1024`–`2048` raises average tokens/expert from `16` to `32`–`64`, directly improving Tensor Core tile utilization.

### D. KV Cache & Multi-Slot Budget
- Only **10 of 40 layers** allocate KV cache (30 layers are constant-size Gated DeltaNet recurrent states).
- Per token across 10 QSA layers (F16): `10 × (2 × 2 × 256 × 2 + 128 × 2) = 23,040 B/tok ≈ 22.5 KB/tok`.
- **1 × 256K slot (F16 KV):** `~5.62 GiB` (`~31–33.5 GiB` total VRAM including model, mmproj, MTP, and compute buffer).
- **2 × 256K slots (F16 KV, `-c 524288 -np 2`):** exceeds `38 GiB` cap (`40,289 MiB` measured).
