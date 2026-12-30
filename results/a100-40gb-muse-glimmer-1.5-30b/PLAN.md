# Hill-Climb Plan & Ledger — NVIDIA A100-SXM4-40GB (`Muse-Glimmer-1.5-30B-INT4-Q4_K`)

## Targets & Constraints
- Targets: c1 decode (short & 48K–64K long context), cold prefill (16K & 48K), cross-session KV cache eviction latency.
- Hard constraints:
  - Keep `--mmproj` enabled (vision capability retained).
  - Keep `262144` (256K) per-slot context capability.
  - Memory cap: `< 38 GiB` VRAM on 40 GiB A100.
  - Lossless only (no quality-degrading trades).

## Experiment Log

### 2026-12-29 — Lever 1: Prefill `-b / -ub` (A/B with neighbour controls)
| Run | Config | pf16 (tok/s) | pf48 (tok/s) | short_dec (tok/s) | long48_dec (tok/s) | VRAM (MiB) | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| L1_ctrl1 | `-b 2048 -ub 512` | 1447.4 | 1410.0 | 158.1 | 156.5 | 24261 | control |
| L1_E1a | `-b 4096 -ub 2048` | 1462.9 | 1423.0 | 135.3 | 150.2 | 26103 | **REJECT** (+1.0% pf, -4.1% long48_dec, -11.7% short_dec) |
| L1_E1b | `-b 4096 -ub 1024` | 1466.8 | 1421.3 | 144.1 | 146.2 | 25049 | **REJECT** (+1.3% pf, -6.7% long48_dec) |
| L1_ctrl2 | `-b 2048 -ub 512` | 1448.1 | 1410.7 | 148.4 | 156.8 | 24261 | control |

**Reason:** `-ub 512` already reaches ~72–75% of A100 practical prefill ceiling (`~2,005 tok/s`). Raising `-ub` to 1024/2048 gained only ~1% prefill while regressing decode by 4–12% and adding 0.8–1.8 GB VRAM. Note: Lever 1 short prompts embedded dynamic run IDs/timestamps, which caused ~5% acceptance variance between controls (`158.1` vs `148.4`). Fixed in Lever 2+ by restarting the server and using an identical fixed 6-prompt panel.

### 2026-12-29 — Lever 2: Speculative Decoding (`--spec-draft-n-max`, `--spec-draft-p-min`, `none` ref)
Fixed identical 6-prompt panel, greedy `temperature=0.0`, `seed=42`. Control repeatability: **`0.1%`** (`109.2` vs `109.3`, `149.2` vs `149.4`).
| Run | Config | short_dec med | short_acc | long48_dec med | long48 mean | long48 min | pf48 | VRAM (MiB) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| L2_ctrl1 | `n_max=15` | 109.2 | 0.180 | 149.2 | 148.0 | 119.9 | 1410.9 | 24261 | control |
| L2_E2a | **`n_max=7`** (`M=8` tile) | **113.7 (+4.1%)** | 0.326 | 146.8 (-1.6%) | **148.6** | **138.9 (+15.8%)** | 1410.4 | 24261 | **ACCEPT** (beats both controls short +4.1%, long within -1.6% <=3% gate, +15.8% worst-case floor) |
| L2_E2b | `n_max=11` (`M=12`) | 102.4 (-6.2%) | 0.227 | 142.7 (-4.4%) | 136.9 | 114.0 | 1410.9 | 24261 | **REJECT** |
| L2_E2c | `n_max=5` (`M=6`) | 110.8 (+1.5%) | 0.405 | 137.9 (-7.6%) | 138.9 | 131.1 | 1410.8 | 24261 | **REJECT** |
| L2_E2d | `n_max=15, p_min=0.25` | 95.5 (-12.5%) | 0.239 | 141.1 (-5.4%) | 137.7 | 109.9 | 1410.3 | 24261 | **REJECT** |
| L2_E2e | `--spec-type none` | 52.0 (-52.4%) | 0.000 | 49.8 (-66.6%) | 49.8 | 49.8 | 1454.9 | 22063 | reference (`dflash2` = 2.1×–3.0× speedup) |
| L2_ctrl2 | `n_max=15` | 109.3 | 0.180 | 149.4 | 148.2 | 119.7 | 1411.0 | 24261 | control |

### 2026-12-29 — Lever 3: Multi-Slot KV Pool, Host RAM Cache & Threads (derived from `n_max=7`)
| Run | Config | Slots | VRAM (MiB) | short_dec | pf48 | evict_a2_cache_n | evict_a2_prompt_ms | evict_a2_wall_ms | long48_dec | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| L3_ctrl1 | `-c 262144 -np 1` | 1×256K | 24261 | 113.9 | 1410.3 | 45901 (520 miss) | 582.9 | 1116.6 | 154.9 | control |
| L3_E3a | `-c 327680 -np 2 --kv-unified --kv-unified-per-slot 262144 --cache-ram 32768` | 2×256K shared | 25273 | 113.2 | 1404.6 | 45901 (520 miss) | 588.3 | 1140.9 | 155.6 | **REJECT** (still reloaded 520 tokens on cross-session switch) |
| **L3_E3b** | **`-c 524288 -np 2 --cache-ram 32768`** | **2×256K dedicated** | **27739** | 112.6 (-1.1%) | 1410.2 | **46410 (100% VRAM hit, 11 new)** | **171.0 (-70.7%)** | **545.1 (-51.2%)** | **157.3 (+1.5%)** | **ACCEPT** (3.4× faster cross-session switch, 2 concurrent 256K slots, +1.5% long48_dec, 13.2 GB VRAM free) |
| L3_E3c | `-c 262144 -np 1 --cache-ram 32768 -t 12 -tb 12` | 1×256K | 24261 | 113.7 | 1406.6 | 45901 | 584.0 | 1122.6 | 154.3 | **REJECT** (0% gain) |

### 2026-12-29 — Lever 4: Engine Upgrade (`llama.cpp b13793` vs `b13526`) + Qualification Gates
Derived from `L3_E3b` (`-c 524288 -np 2 --cache-ram 32768`).
| Run | Build + `n_max` | short_dec med (min) | pf48 (tok/s) | long48_dec med (min) | VRAM (MiB) | Verdict |
|---|---|---:|---:|---:|---:|---|
| L4_ctrl1 | `b13526`, `n=7` | 113.8 (102.3) | 1411.2 | 148.4 (139.6) | 27739 | control |
| **L4_E4a** | **`b13793`, `n=7`** | **121.8 (108.8)** | **2064.0 (+46.3%)** | **155.8 (146.6)** | **28565** | **ACCEPT (WINNER)** |
| L4_E4b | `b13793`, `n=15` | 116.7 (96.6) | 2126.2 | 153.2 (141.2) | 28565 | **REJECT** (slower decode & lower floor than `n=7`) |
| L4_ctrl2 | `b13526`, `n=7` | 113.1 (101.9) | 1410.4 | 147.4 (138.7) | 27739 | control |

## Qualification Gates on Winner (`L4_E4a_b13793_n7`)
- **Long-context 3-needle retrieval (~116K real tokens):** PASS (`prompt_n=115,687`, `pf_tps=1,890.4 tok/s`, `dec_tps=171.7 tok/s`, retrieved `ALPHA-7391`, `BRAVO-4826`, `CHARLIE-9054` exactly).
- **Vision (`--mmproj`) smoke check:** PASS (solid red PNG identified as `"red"`).
- **Greedy equivalence:** `head0` bit-identical to baseline `C0`.

## STATUS
- Prefill reached **`2,064 tok/s`** (~103% of practical 50% FP16 ceiling `2,005 tok/s`).
- Remaining decode gap vs theoretical copy-BW ceiling is inside `sm_80` Q4_K MMQ/MMVQ + `dflash2` CUDA kernels (out of config scope).
