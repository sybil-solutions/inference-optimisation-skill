# Inkling-2-Mini on Apple M5 MacBook Air (32 GB)

Cross-engine hill-climb and low-level M5 optimization of Thinking Machines **Inkling-2-Mini** (24 physical → 48 looped decoder visits, 128 routed experts top-8, NVFP4 layers 0–19 / MXFP8 layers 20–23) on a fanless base Apple M5 laptop.

Full reproducible recipes, standalone launchers, M5 microbenchmark scripts, and per-run configs live in [lingengyuan/model-speed-lab](https://github.com/lingengyuan/model-speed-lab).

## Measured Hardware Inventory

- **Machine**: MacBook Air (`Mac17,4`), Apple M5 (`applegpu_g17g`, 10-core GPU, Metal 4), 32 GB unified memory (`25.0 GiB` Metal working set), fanless, AC Power.
- **Measured Memory Bandwidth (MLX Metal, 1024 MB)**: **131.6 GB/s** median device copy/add (`134.6 GB/s` peak read-only) vs 153.6 GB/s spec.
- **Measured Compute (FP16/BF16 GEMM)**: **13.34 TFLOPS** (`4096³`), **9.72 TFLOPS** sustained (`8192³`, fanless thermal steady state).
- **Memory Cap**: `<= 24.5 GiB` (`AGXAccelerator` `In use system memory` + process tree RSS).

## Engines & Versions Tested

- **Strata**: `strata-inkling 0.1.67` (Strata terminal `0.1.68`) on `Inkling-2-Mini-SQ-15.strata` (`14.35 GB`).
- **MTPLX**: `mtplx==2.13.3` (`mlx==0.32.2`) on `Inkling-2-Mini-MTPLX-Optimized-Speed` (`17.2 GB`).
- **mlx-dspark**: `mlx-dspark==0.21.4`, `mlx==0.32.5`, `mlx-vlm==0.8.1` on official `thinkingmachines/Inkling-2-Mini` (`19.53 GB`) + `incoai/Inkling-2-Mini-DFlash2` (`4f9088ea66c21f2b99ed657d1941c306b03e84d2`).

## Results Summary

All `c1_decode` numbers are 6-prompt fixed-panel medians (`bench.py`, server `usage` token counts, AC power, interleaved controls). See [`ledger.jsonl`](ledger.jsonl) for every raw run and [`PLAN.md`](PLAN.md) for all verdicts.

| Configuration | `c1_decode` (`t=0.6`) | `c1_code` (`t=0.6`) | `c1_decode` (`t=1.0`) | `prefill_4k` | 32K / 64K retrieval & warm TTFT | Peak GPU Mem | Notes |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| Strata `0.1.67` baseline (`SQ-15` + DSpark) | 21.04 tok/s | 25.01 tok/s | 19.23 tok/s | 532.4 tok/s | — | 18.49 GiB | Baseline (`--draft dspark --draft-beam 1 --draft-adapt`) |
| Strata `0.1.67` tuned (`--draft off --chunk 2048`) | 25.01 tok/s | 25.22 tok/s | — | **612.2 tok/s** | `0/3` (in 256 tok) | 19.20 GiB | Best zero-download Strata tuning (+18.9%) |
| `MTPLX 2.13.3` (`Optimized-Speed`) | 20.27 tok/s | 22.96 tok/s | — | 363.5 tok/s | — | 21.49 GiB | Rejected (40s startup, slower than `mlx-dspark`) |
| `mlx-dspark` + DFlash 2 (`--target-bits 0`) | 28.34–31.04 tok/s | 35.73 tok/s | — | 432.1 tok/s | — | 20.76 GiB | 100% lossless released weights |
| **`mlx-dspark` + DFlash 2 (`--target-bits 8`, default)** | **33.34 tok/s** | **39.12 tok/s** | **32.95 tok/s** | 429.7 tok/s | **3/3** (`252.8 ms` / `348.9 ms`) | 19.50 GiB | **Recommended winner** (+58.5% at `t=0.6`, +71.3% at `t=1.0`) |
| Stage 2 `C4` (`nvfp4` L20–23 + Hadamard 4-bit attn) | **36.22 tok/s** | **39.89 tok/s** (peak **43.35**) | **32.92 tok/s** (post-64K soak) | 443.5 tok/s | **3/3** (`215.8 ms` / `312.5 ms`) | **17.85 GiB** | Labelled lossy trade; 64K prefill `355.6` vs `267.6 tok/s` |

## Acceptance Gates

Both `mlx-dspark --target-bits 8` (`--prefix-cache-slots 1 --prefix-cache-rungs 0`) and Stage 2 `C4` passed all 5 gates:
- **Load & Chat**: PASS (`17 * 23 = 391`, `finish_reason=stop`).
- **Tools**: PASS (`tool_calls=1`, exact secret code round-trip) once `max_tokens` was raised from `256` to `2048` (Inkling-2-Mini defaults to `reasoning_effort=0.9` and spent ~1,600 chars in reasoning before emitting the tool call).
- **32K (`25,554` tok) & 64K (`51,195` tok) Needles**: `3/3` exact retrieval at both lengths. Adding `--prefix-cache-slots 1 --prefix-cache-rungs 0` eliminated a 64K `memory guard: pressure CRITICAL` eviction (`33.2 GB` allocator peak), cutting 64K warm turn-2 TTFT from `232,069 ms` to `348.9 ms` (`tb8`) and `312.5 ms` (`C4`).

## Key Rejected Levers & Caveats

- **Strata**: `STRATA_METAL_MATH=fast` (`21.93` vs `22.99/22.73`), `STRATA_METAL_SPIN=0` (`21.62` vs `22.73`), `--kv fp8` (`20.00` decode and `-15%` 32K prefill).
- **`mlx-dspark` config**: `--max-draft 4` (`30.55`), `--max-draft auto` (`29.70` median despite `48.13` burst on Prompt 0), `--tree off` (`28.95`), `--mode dspark` (`24.99`).
- **M5 custom kernels**: Microbenchmarking proved stock `mlx 0.32.5` 8-bit `quantized_matmul` on M5 (`applegpu_g17g`) has no M4-Pro small-M cliff (`0.083–0.126 ms` across `M=1..8`), beating both a custom pure-SIMD multi-row Q8 kernel (`0.129–0.189 ms`) and `skinny_qmm(s=8)` (`0.104–0.114 ms`).
- **Draft `lm_head` quantization**: Quantizing DFlash 2's bound BF16 `lm_head` to 4-bit cut head microbench latency from `8.09 → 2.76 ms` (`cap=6`), but `12–15/16` top-K drift plus an extra `261 MB` copy regressed end-to-end decode to `31.25` vs `32.44 / 30.59 tok/s` controls; reusing the 8-bit head was flat (`33.98` vs `33.92 / 35.12`).
- **Thermal droop**: Fanless MacBook Air M5 loses 15–22% under sustained GPU soak (`33.34 → 28.06 tok/s` post-64K on `tb8`; `36.22 → 33.88 tok/s` on `C4`).
- **Quality trade-offs**: `--target-bits 8` introduces ~1.6% near-tie token differences vs released weights. Stage 2 `C4` (`nvfp4` L20–23 + Hadamard 4-bit attention) passed all 5 gates and generated a valid 2,387-char Python `OrderedDict` LRU cache at `reasoning_effort=low`, but failed a `capacity=0` edge-case assertion (`KeyError`).
