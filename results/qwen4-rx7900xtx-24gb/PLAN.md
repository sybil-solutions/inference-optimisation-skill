# PLAN — Qwen4-35B-A3B, RX 7900 XTX 24 GB, Strata (2026-12-05)

Goal: maximise single-user decode and cold prefill on one RX 7900 XTX for Qwen4-35B-A3B UD-Q4_K_XL
(262,144-token window, int8 KV, MTP), without losing long-context stability. One change per config,
controls on both sides, 6 samples per decode metric, needles at ~50% and ~95% of the window.

## Baseline (harness)

`c1_decode` 132.4 tok/s; prefill (2,809 / 21,543 / 86,153-token prompts) 2,445 / 3,583 / 3,741 tok/s;
TTFT 170 ms; host RAM peak 28.3 GiB. Engine: Strata PR #7774 head + `rdna_gr` geometry patch; `--spec 4`. PLE table: same repo's IQ3_XXS shard 2
(same 10,986 MB table; not hash-verified), MTP from the Q8_0 file, vision through the CPU vision tower.

## Screening (control → candidate → control, 4 samples, skip cN)

| Candidate | c1 ratio | Prefill ratio (2.8K / 21.5K) | Verdict |
|---|---:|---:|---|
| `--spec 3` | 1.035 | 1.07 / 1.01 | keep for combo |
| `--spec 5` | 1.017 (0.93 pre4k) | 0.93 / 0.98 | reject |
| `--spec 6` / `--spec 8` | 0.99 / 1.00 | 1.01 / 1.00 | reject |
| `--spec-min-p 0.3` / `0.7` | 0.99 / failed | — | reject |
| `STRATA_Q8_PACKED=0` | 1.020 | 1.20 / 1.05 | keep for combo |
| `STRATA_MMVF_ROWS=0` | 1.015 | 1.19 / 1.04 | keep for combo |
| `STRATA_TSUM=0` | 0.968 | 1.00 / 1.00 | reject |
| `STRATA_LFUSE=0`, `ATTN_MERGE_V2=0`, `HEAD_MIX_MULTI=0`, `SMALL_UNR=0`, `GR_Q32_G=0`, `GR_Q8_PFS=0`, `EXPDEC=0` | 0.99–1.00 | ±0.01 | reject (noise) |
| `STRATA_PLE_BATCH=0` | 1.003 | **0.87 / 0.83** | reject |
| `STRATA_HC_Q8=0` (bf16 HC) | 0.988 | 1.00 / 1.00 | reject |
| prefill chunk 4,096 / 16,384 / 32,768 | 0.995–1.005 | 0.95–1.00 | reject (8192 stays) |
| KV `k8v4` / `q4_0` | 0.986 / 0.984 | prefill path fails | reject |
| `STRATA_ARGMAX_MULTI=0`, `ATTN_V3=1`, `ATTN_PRE75=1`, `COLD_OVERLAP=0`, `ARENA_FILE_CACHE=0`, `ADAPT_OVERLAP/ASYNC/NOWAIT=1`, `BF16_TC=1`, `QSA_SLOTS=1` | 0.98–1.02 | ±0.02 | reject (noise) |
| context 32K / 128K, `--vram-reserve-mib 128` | 0.99–1.02 | ±0.05 | reject (a duplicate baseline in this phase scored +1.8% → drift) |

## Combo

| Combo | c1 ratio vs controls | Verdict |
|---|---:|---|
| spec3 + Q8_PACKED=0 | 1.001 | no |
| spec3 + MMVF_ROWS=0 | 1.020 | candidate |
| Q8_PACKED=0 + MMVF_ROWS=0 | 1.009 | candidate |
| **spec3 + Q8_PACKED=0 + MMVF_ROWS=0** | **1.033** | **accepted → `qwen4-tuned`** |

## Confirmation (interleaved, 6 samples, 3 pairs)

base 132.37 / 132.42 / 133.00 → median 132.42; tuned 136.47 / 137.50 / 124.57 (one outlier) → median 136.47.
**+3.06% c1**, TTFT 160.1 vs 170.1 ms, prefill +0.8 / +1.3 / +0.9%. Needles: 129,111 tokens **3/3**,
249,472 tokens **3/3**, TTFT 35.1 s / 71.6 s (prefill 3,675 / 3,485 tok/s), decode 145.6 / 134.6 tok/s.

## Second round (plateau)

spec2 −4.2%, min-p 0.4 −1.4%, min-p 0.6 ±0%, `ARGMAX_MULTI=0` −0.4% → plateau on decode.
Official engine env toggles (argmax/q8/mmvf) ±0.8% → plateau on encode.

## Encode: official engine

Same GGUF pack on `strata-q4-lite` 0.1.74.1 (program `strata`): prefill 4,772 (28K direct), 4,548 (120K),
4,201 (245K), 4,283 (21.5K doc), 4,651 (86K doc) tok/s; decode 111–114. Kept as a separate `qwen4-encode` profile.

## VOID runs (measurement bugs, kept for the next hill-climb)

1. **`bench.py` flagged every run ON_BATTERY** on a desktop: `/sys/class/power_supply/hidpp_battery_0`
   (Logitech mouse, `scope=Device`) has `online=0`, and `on_ac()` counted it. Fix (also PR #26): count only
   `scope=System` supplies. 25 minutes of runs voided.
2. **Two phase chains ran concurrently** after a restart (same profile, port 8081), producing start failures
   and GPU contention. Fix: a single serialized driver that stops `hill`/`qwen4-tuned`/`qwen4-encode` before
   each run, plus an exact cleanup script (never `pkill -f` with a pattern that matches the shell).
3. **Memory probe read the wrong column:** the German `free` output puts *used* in `$2`, not `$3`; the first
   phase therefore recorded free memory (0.8–0.9 GiB) instead of used. Fixed before the scored runs; early
   ledger rows keep that value and are not used in any table.
4. `min-p 0.7` run failed one request (partial ledger row) → excluded.

Together the VOID phases cost about 30 minutes of the night.
