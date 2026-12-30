# Muse-Glimmer-1.5-30B (`INT4-Q4_K`) on NVIDIA A100-SXM4-40GB (`llama.cpp b13793`, DFlash 2)

Hill-climb results, measured hardware ceilings, and lossless serving recipe for **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** (with `mmproj` vision retained, `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K` speculative drafter, and **2 × 256K** dedicated KV slots) on a Colab **`NVIDIA A100-SXM4-40GB`** + `83.5 GB` High-RAM host.

## Hardware & Engine
- **GPU:** `NVIDIA A100-SXM4-40GB`, Driver `580.82.07`, Power limit `400 W`, steady `1410 MHz` SM / `53–54 °C` under load.
- **Measured bare-metal ceilings:** `1,381.5 GB/s` device copy bandwidth (88.8% of 1,555 GB/s spec), `215.4 TFLOPS` FP16 GEMM (`4096³`) / `240.6 TFLOPS` (`8192³`).
- **Engine:** `llama.cpp b13526` (baseline) → **`llama.cpp b13793`** (commit `e7cf04479`, CUDA 12.8).
- **Constraints:** VRAM cap `< 38 GiB`, `262,144` (256K) per-slot context, retain `--mmproj`, lossless config levers only.

## Before → After Summary

Measured on `127.0.0.1:18080`, cold server restart between configs, identical fixed 6-prompt panel (`temperature=0.0, seed=42`), flanked by neighbouring controls (`0.1%` control-to-control repeatability).

| Metric | Baseline (`b13526`, `n_max=15`, `1×256K`) | Winner (`b13793`, `n_max=7`, `2×256K + 32G RAM`) | Delta |
|---|---:|---:|---:|
| **Short c1 decode (med / min)** | `109.2 / 90.8 tok/s` | **`121.8 / 108.8 tok/s`** | **`+11.5%` med / `+19.8%` floor** |
| **48K cold prefill** | `1,410.9 tok/s` | **`2,064.0 tok/s`** | **`+46.3%`** (~103% of practical 50% FP16 ceiling) |
| **48K warm decode (med / min)** | `149.2 / 119.9 tok/s` | **`155.8 / 146.6 tok/s`** | **`+4.4%` med / `+22.3%` floor** |
| **Cross-session switch (48K→16K→48K)** | `582.9 ms` (`520` tokens re-prefilled) | **`171.0 ms`** (100% VRAM hit, `11` new tokens) | **`3.4×` faster** (`−70.7%`) |
| **Concurrent 256K slots** | `1 × 256K` | **`2 × 256K`** (`-c 524288 -np 2`) | **2× capacity** |
| **Peak VRAM** | `24,261 MiB` | **`28,565 MiB`** (`27.90 GiB`) | `10.1 GiB` below 38 GiB cap |

## Winning Launch Command

```bash
"<LLAMA_DIR>/llama-server" \
  -m "<MODEL_DIR>/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
  --mmproj "<MODEL_DIR>/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" \
  --image-max-tokens 4096 \
  --model-draft "<MODEL_DIR>/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
  --spec-type draft-dflash --spec-draft-n-max 7 \
  -ngld 999 -ngl 999 -fa on \
  -c 524288 -np 2 --cache-ram 32768 \
  -b 2048 -ub 512 --jinja \
  --host 127.0.0.1 --port 18080 \
  --alias muse-glimmer-1.5-30b
```

## Key Findings (Accepted & Rejected)
- **Accepted — `llama.cpp b13526 → b13793`:** Single biggest prefill win (`1,411 → 2,064 tok/s`, `+46.3%`) plus `+7.0%` short decode (`113.8 → 121.8 tok/s`) and `+5.0%` 48K decode (`148.4 → 155.8 tok/s`).
- **Accepted — `draft-dflash --spec-draft-n-max 7` (`M=8` verify tile):** Beat `n_max=15` (`+4.1%` short med, `+15.8%` 48K floor, acceptance `0.326` vs `0.180`), `n_max=11`, `n_max=5`, and `p_min=0.25`. Reference without speculation (`--spec-type none`) was `52.0` short / `49.8` 48K (confirming `dflash2` delivers `2.1×–3.0×` speedup on Muse-Glimmer).
- **Accepted — Dedicated 2×256K slots (`-c 524288 -np 2 --cache-ram 32768`):** Cut cross-session 48K→16K→48K switch from `582.9 ms` (`520` miss) to `171.0 ms` (100% VRAM hit) while adding `+3.4 GiB` VRAM (`28.6 GiB` total, leaving `10+ GiB` headroom). Unified shared KV (`--kv-unified`) still evicted and re-prefilled 520 tokens.
- **Rejected:** `-b 4096 -ub 1024/2048` (`+1%` prefill, `−4.1%` to `−11.7%` decode regression); `--spec-draft-n-max 11/5/15`; `--spec-draft-p-min 0.25` (`−12.5%` short decode); `-t 12 -tb 12` (`0%` gain).

## Qualification Gates
1. **Long-context 3-needle retrieval (`115,687` real tokens):** PASS (`ALPHA-7391`, `BRAVO-4826`, `CHARLIE-9054` exact; `1,890.4 tok/s` prefill, `171.7 tok/s` decode).
2. **Vision (`--mmproj`):** PASS (solid red PNG → `"red"`).
3. **Greedy equivalence:** Bit-identical `head0` output vs baseline `C0`.

## Files
- [`THEORY.md`](THEORY.md): measured hardware bandwidth/FLOPS and decode/prefill ceilings.
- [`PLAN.md`](PLAN.md): full 4-lever experiment log with neighbouring controls and rejections.
- [`ledger.jsonl`](ledger.jsonl): machine-readable JSONL records for all 18 runs + qualification gates.
- [`best-config.json`](best-config.json): pinned winning configuration.
