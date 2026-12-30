# Qwen4-35B-A3B (`UD-Q4_K_XL`) Hill-Climb Plan & Experiment Log (NVIDIA A100-SXM4-40GB)

## Constraints & Targets
- **Hardware:** `NVIDIA A100-SXM4-40GB` (`1,374.26 GB/s` measured copy BW, `265.62 TFLOPS` FP16 GEMM, `83.5 GB` High-RAM).
- **Engine:** `llama.cpp b13810` (commit `2bbde6cd1`, CUDA 12.8).
- **Model:** `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL` + `mmproj-BF16.gguf` (vision retained).
- **Cap & Quality:** GPU VRAM `< 38 GiB` (`38,912 MiB`), `262,144` (256K) per-slot context, lossless optimizations only.
- **Measurement Protocol:** Restart server between configs (cold cache), 2 discarded warmup calls, fixed 6-prompt short decode panel (`max_tokens=256`, `temperature=0.0, seed=42`, `enable_thinking=False`), 42.9K cold prefill + 6 warm 42.9K decodes, `Control -> Candidate -> Control` flanking.

## Baseline (`C0_baseline`) — 2026-12-30
- **Args:** `-c 262144 -np 1 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU -fa on -b 2048 -ub 512` (+ `--mmproj mmproj-BF16.gguf -ngl 99`)
- **Metrics:**
  - `short_decode`: **`100.1 tok/s`** median (`min 94.1`, `max 106.3`)
  - `42.9K cold prefill`: **`4,038.3 tok/s`** (`10,614.9 ms`)
  - `42.9K warm decode`: **`90.6 tok/s`** median (`min 87.3`, `cache_n=42363..42366`)
  - `switch 42.9K->14.2K->42.9K`: **`251.1 ms`** (`cache_n=42369`)
  - `VRAM`: **`31,781 MiB`** (`31.04 GiB`, `1410 MHz`, `44 °C`)
- **Voided initial attempt (gotcha):** Extracting `cudart-llama-*.tar.gz` created a nested subdirectory and overriding `LD_LIBRARY_PATH` dropped `/usr/lib64-nvidia`, causing `llama-server` to silently fall back to CPU (`8.4 tok/s`). Fixed library paths and added hard pre-bench assertions (`CUDA0` present + `VRAM > 10,000 MiB`).

## Batch 1 Results — Levers 1 & 2 (2026-12-30, Flanking Control Noise < ±0.5%)

| Run | Change vs Baseline | Short Decode (med / min) | 42.9K Prefill | 42.9K Decode (med / min) | Draft Acc (short / 48K) | VRAM | Startup | Verdict |
|---|---|---:|---:|---:|---|---:|---:|---|
| `C0_baseline` (cold disk) | Official baseline (`--lazy-mode on`) | 100.1 / 94.1 | 4,038.3 | 90.6 / 87.3 | - | 31,781 MiB | 155.6s (PTX) | Baseline |
| `L1_ctrl_before` (warm) | Same as C0 (warm page cache) | 112.1 / 111.4 | 4,054.8 | 103.2 / 102.7 | - | 31,781 MiB | 9.4s | Control |
| **`L1_lazy_off`** | `--lazy-mode off` (eager RAM engram) | **114.0 / 113.8** | **4,057.3** | **104.3 / 104.1** | - | 31,781 MiB | 23.4s | **ACCEPT** (+13.9% vs cold boot; beats both warm controls +0.7–1.7%, zero regression) |
| `L1_ctrl_after` | Same as C0 | 113.2 / 113.1 | 4,058.0 | 103.9 / 103.6 | - | 31,781 MiB | 9.4s | Control |
| **`L2a_builtin_mtp_n2`** | `+ --spec-type draft-mtp --spec-draft-n-max 2` | **158.4 / 137.7** | 3,916.3 | **154.2 / 135.4** | 888/1276 (69.6%) / 693/867 (79.9%) | **33,129 MiB** | 10.4s | **ACCEPT** (+40.9% short, +48.8% 48K vs warm controls; +58.2% / +70.2% vs cold baseline) |
| `L2b_builtin_mtp_n3` | Built-in MTP `n_max=3` | 151.3 / 133.4 | 3,907.4 | 147.2 / 135.5 | 986/1617 (61.0%) / 767/1114 (68.9%) | 33,129 MiB | 10.4s | **REJECT** (slower than `n_max=2` due to lower draft-3 acceptance) |
| `L2c_mtp_q8_n2` | External `-md mtp-Q8_0` `n_max=2` | 156.6 / 131.5 | 3,899.5 | 150.3 / 127.5 | 889/1274 / 690/873 | 34,519 MiB | 11.8s | **REJECT** (slower than built-in Q5_K & +1,390 MiB VRAM on A100 HBM2e) |
| `L2d_mtp_q8_n3` | External `-md mtp-Q8_0` `n_max=3` | 152.8 / 134.5 | 3,903.6 | 147.9 / 137.5 | 991/1603 / 767/1114 | 34,519 MiB | 11.4s | **REJECT** (slower & higher VRAM) |
| `L2e_dflash_q8_n7` | External `-md dflash-Q8_0` `n_max=7` | 97.5 / 49.0 | 4,060.8 | 106.8 / 98.9 | 829/4822 (17.2%) / 646/3339 (19.3%) | 32,579 MiB | 20.3s | **REJECT** (17.2% acceptance — slower than no draft) |
| `L2f_dflash_q8_n15` | External `-md dflash-Q8_0` `n_max=15` | 104.0 / 90.3 | 4,052.4 | 107.7 / 99.7 | 829/4822 / 646/3339 | 32,589 MiB | 11.5s | **REJECT** (slower than no draft) |
| `L2_ctrl_after` | Same as C0 | 112.4 / 112.1 | 4,049.0 | 103.4 / 102.9 | - | 31,781 MiB | 9.5s | Control |

## Batch 2 Results — Levers 2-fine, 3 & 4 (2026-12-30, Derived from W1 = L1 + L2a)

| Run | Change vs W1 (`lazy-off + mtp n2`) | Short Decode (med / min) | 42.9K Prefill | 42.9K Decode (med / min) | Switch (48K→16K→48K) | VRAM | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `W1_ctrl_before` | `lazy-off + mtp n2` (`-b 2048 -ub 512`) | 159.3 / 138.5 | 3,930.4 | 154.9 / 135.8 | 263.6 ms | 33,129 MiB | Control |
| `L2g_mtp_n1` | `--spec-draft-n-max 1` | 139.0 / 130.2 | 3,930.0 | 130.1 / 119.8 | - | 33,127 MiB | **REJECT** (-12.7% short, -16.0% 48K; `n_max=2` is global peak) |
| `L2h_mtp_n2_bsamp` | `+ --spec-draft-backend-sampling` | 159.6 / 138.6 | 3,927.8 | 155.2 / 136.9 | - | 33,129 MiB | **REJECT (no-op)** (+0.2%, within noise; already default in b13810) |
| `L2i_mtp_n2_pmin04` | `+ --spec-draft-p-min 0.4` | 124.2 / 116.9 | 3,917.2 | 133.2 / 113.3 | - | 33,129 MiB | **REJECT** (-22.0% short; breaks GPU fast path with prob sync) |
| **`L3a_b4096_ub1024`** | `-b 4096 -ub 1024` | **160.7 / 139.8** | **4,834.4** | **153.3 / 133.8** | - | **33,509 MiB** | **ACCEPT** (+23.0% prefill, +0.9–2.2% short, <1% 48K diff, 5.3 GiB headroom) |
| `L3b_b4096_ub2048` | `-b 4096 -ub 2048` | 156.6 / 138.3 | 5,572.5 | 149.4 / 139.9 | - | 34,115 MiB | **REJECT** (+41.8% prefill, but -3.5% 48K decode > 3% gate & coarser 2048-tok GDN checkpoint rollback) |
| **`L4a_cram32g`** | `+ --cache-ram 32768` | **160.4 / 138.8** | 3,922.5 | **155.8 / 136.1** | **264.8 ms** | **33,129 MiB** | **ACCEPT** (0 extra VRAM, 4× larger prompt cache on 83.5 GB High-RAM, beats both controls) |
| `L4b_np2_512k_f16` | `-c 524288 -np 2 --cache-ram 32768` | - | - | - | - | **40,289 MiB** | **REJECT (VRAM CAP)** Exceeds 38,912 MiB cap (unsafe near 40,441 MiB limit) |
| `W1_ctrl_after` | Same as W1 | 157.2 / 137.5 | 3,929.9 | 154.5 / 135.3 | 265.7 ms | 33,129 MiB | Control |

## Final Combined Confirmation (`W_FINAL`) & Qualification Gates — 2026-12-30

- **Confirmed Metrics (`W_FINAL`):**
  - `short_decode`: **`159.2 tok/s`** median (`min 139.2`, `max 177.6`, draft `888/1276 = 69.6%`) — **`+59.0%`** vs cold `C0` (`100.1`), **`+40.6%`** vs warm `C0` (`113.2`)
  - `42.9K cold prefill`: **`4,825.9 tok/s`** (`8,882.5 ms`) — **`+19.5%`** vs `C0` (`4,038.3`), **`+22.8%`** vs `W1` (`3,930.4`)
  - `42.9K warm decode`: **`151.2 tok/s`** median (`min 132.7`) — **`+66.9%`** vs cold `C0` (`90.6`), **`+45.5%`** vs warm `C0` (`103.9`)
  - `switch 42.9K->14.2K->42.9K`: **`348.6 ms`** (`back_cache_n=41857`, `back_prompt_n=1018`)
  - `VRAM`: **`33,509 MiB`** (`32.72 GiB`; peak during 116K + vision + tools: `33,581 MiB` = `32.79 GiB` < `38 GiB` cap)
- **Qualification Gates:**
  1. **116K 3-Needle Retrieval (`116,328` real tokens):** **PASS** (`TV-8842-KILO`, `19-47-83-BLUE`, `418.75 MHz` exact; prefill **`4,372.5 tok/s`**, decode **`136.9 tok/s`**).
  2. **Vision (`--mmproj mmproj-BF16.gguf`):** **PASS** (64×64 red PNG → `'red'`).
  3. **Thinking + Tool Calling (`--jinja`):** **PASS** (`has_reasoning=True`, `get_weather({"city":"Tokyo"})`).
  4. **Greedy equivalence vs `C0`:** 1 near-tie token difference on prompt 0 (`from typing import Optional` vs `\n\nclass LRUCache`), caused by speculative verify `M=3` GEMM vs `M=1` matvec FP accumulation order (weights & F16 KV remain 100% lossless).

## STATUS
- Config-level levers have plateaued on A100-SXM4-40GB under lossless F16 KV + `--mmproj` constraints; further decode gains beyond `~160 tok/s` require custom CUDA kernels (fused Gated DeltaNet / Gated Residual / MoE routing) or lossy weight/KV quantization.
