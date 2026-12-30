# Theoretical Ceilings — NVIDIA A100-SXM4-80GB + Muse-Glimmer-1.5-30B-BF16

## Measured Hardware (2026-12-30, idle GPU, High-RAM host)
- GPU: `NVIDIA A100-SXM4-80GB`, Driver `580.82.07`, Power limit `400 W`
- Host CPUs: `12` vCPUs, Host RAM: `167 GiB` (`162 GiB` available), Disk `/content`: `177 GiB` free
- Device-to-device copy bandwidth (`1 GiB`, min-of-20): **`1,747.6 GB/s`** (median `1,738.9 GB/s`, `85.7%` of `2,039 GB/s` HBM2e spec)
- BF16 GEMM (min-of-15): **`212.4 TFLOPS`** (`4096^3`, `1155 MHz`, `33°C`), **`239.7 TFLOPS`** (`8192^3`, `1350 MHz`, `36°C`, `294 W`)
- FP16 GEMM (min-of-15): **`249.9 TFLOPS`** (`4096^3`, `1395 MHz`), **`278.9 TFLOPS`** (`8192^3`, `1260 MHz`)
- Engine: `llama.cpp b13810` (`commit 2bbde6cd1`, CUDA 12.8)

## Exact Model Footprint (bytes on disk)
- Target (`Muse-Glimmer-1.5-30B-BF16.gguf`): `55,725,521,120 B` (**`55.726 GB`**)
- Vision projector (`mmproj-Muse-Glimmer-1.5-30B-BF16.gguf`): `3,852,786,720 B` (**`3.853 GB`**, idle during text-only turns)
- Draft candidates (all 100% lossless via full BF16 target verification):
  - `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (baseline): `2,959,526,912 B` (**`2.960 GB`**)
  - `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`: `1,883,980,192 B` (**`1.884 GB`**)
  - `dflash-Muse-Glimmer-1.5-30B-BF16.gguf`: `5,558,xxx,xxx B` (**`5.558 GB`**)
- KV cache footprint (F16 KV, 13/52 global-attention layers + 39 SWA layers): **`~13.3 KB/token`** (`+0.64 GB` at 48K, `+1.33 GB` at 100K, `+3.40 GB` at 256K)

## Practical Ceilings (from measured HW)
- **Decode without speculation (`a = 1` emitted tok/step)**:
  - `0K` ctx (`55.73 GB/step`): `1,747.6 / 55.726` = **`31.4 tok/s`**
  - `48K` ctx (`56.37 GB/step`): `1,747.6 / 56.37` = **`31.0 tok/s`**
  - `100K` ctx (`57.06 GB/step`): `1,747.6 / 57.06` = **`30.6 tok/s`**
- **Decode with DFlash speculative decoding** (1 parallel draft pass + 1 full BF16 target verify pass; Ampere BF16 Tensor Core ridge point `239.7 TFLOPS / 1.748 TB/s ≈ 137 FLOPs/byte`, so verify remains bandwidth-bound up to large `M`):
  - With `Q8_0` draft (`58.69 GB/step` @ 0K, `59.33 GB/step` @ 48K; min step time `33.6 ms`):
    - `a = 3.0`: **`89.3 tok/s`** (0K), **`88.4 tok/s`** (48K)
    - `a = 4.0`: **`119.1 tok/s`** (0K), **`117.8 tok/s`** (48K)
    - `a = 5.0`: **`148.9 tok/s`** (0K), **`147.3 tok/s`** (48K)
    - `a = 6.0`: **`178.7 tok/s`** (0K), **`176.7 tok/s`** (48K)
    - `a = 8.0`: **`238.2 tok/s`** (0K), **`235.6 tok/s`** (48K)
  - With `Q4_K_M` draft (`57.61 GB/step` @ 0K; `-1.8%` total step bytes, `-36.4%` draft bytes):
    - `a = 5.0`: **`151.7 tok/s`** (0K)
    - `a = 6.0`: **`182.0 tok/s`** (0K)
- **Prefill (compute-bound, 50% of `239.7 TFLOPS` BF16 = `119.9 TFLOPS`)**:
  - ~56 GFLOPs/token dense linear + ~4–12 GFLOPs/token attention = ~60–68 GFLOPs/token
  - Practical ceiling: **`~1,760–2,000 tok/s`**
- **Memory budget**:
  - Cap: **`< 79,872 MiB` (`78.0 GiB`)** on `81,920 MiB` A100-80GB (`>= 2 GiB` headroom).
  - Baseline (`BF16` target + `BF16` mmproj + `Q8_0` draft + `2 × 256K` KV): `66,790 MiB` (`14.8 GiB` free headroom).
