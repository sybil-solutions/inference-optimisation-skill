# Theoretical Ceilings — NVIDIA A100-SXM4-40GB + Muse-Glimmer-1.5-30B-INT4-Q4_K

## Measured Hardware (2026-12-29, idle GPU, High-RAM host)
- GPU: `NVIDIA A100-SXM4-40GB`, Driver `580.82.07`, Power limit `400 W`
- Host CPUs: `12` vCPUs, Host RAM: `83.5 GB`
- Device-to-device copy bandwidth (1 GiB, min-of-20): **`1,381.5 GB/s`** (88.8% of 1,555 GB/s spec)
- FP16 GEMM (min-of-15): **`215.4 TFLOPS`** (`4096^3`, 1155 MHz, 36°C), **`240.6 TFLOPS`** (`8192^3`, 1320 MHz, 41°C)
- Clocks under `llama-server` load: `1410 MHz`, `53–54°C` (no thermal throttling)

## Exact Model Footprint (bytes on disk)
- Target (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`): `15,686,273,440 B` (`15.686 GB`)
- Draft (`dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`): `1,883,980,192 B` (`1.884 GB`)
- Vision projector (`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`): `1,664,293,760 B` (`1.664 GB`, idle during text-only turns)
- Measured KV cache growth (128K -> 256K): `+1,664 MiB` per 128K tokens ≈ **`13.3 KB/token`** (13/52 global-attention layers + 39 sliding-window layers)

## Practical Ceilings (from measured HW)
- **Decode without speculation (`a = 1`)**:
  - 0K ctx: `1,381.5 / 15.686` = **`88.1 tok/s`**
  - 48K ctx (`+0.64 GB` KV): `1,381.5 / 16.33` = **`84.6 tok/s`**
  - 100K ctx (`+1.33 GB` KV): `1,381.5 / 17.02` = **`81.2 tok/s`**
- **Decode with `draft-dflash2`** (parallel block-diffusion draft `1.884 GB` + target verify `15.686 GB` = `17.57 GB/step` at 0K, `18.21 GB/step` at 48K, `18.90 GB/step` at 100K):
  - At `a = 3.0` emitted tok/step: **`236 tok/s`** (0K), **`228 tok/s`** (48K), **`219 tok/s`** (100K)
  - At `a = 4.0` emitted tok/step: **`314 tok/s`** (0K), **`303 tok/s`** (48K), **`292 tok/s`** (100K)
- **Prefill (compute bound, 50% of 240.6 TFLOPS = `120.3 TFLOPS`)**:
  - ~56 GFLOPs/token dense linear + ~4–12 GFLOPs/token attention = ~60–68 GFLOPs/token
  - Practical ceiling: **`~1,770–2,005 tok/s`** (measured baseline `1,448 tok/s` at 16K = ~72% of practical ceiling, `1,410 tok/s` at 48K = ~75% of practical ceiling)
