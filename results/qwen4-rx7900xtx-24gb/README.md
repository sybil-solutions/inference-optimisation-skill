# Qwen4-35B-A3B on one RX 7900 XTX 24 GB (Strata, RDNA3) — decode and prefill hill-climb

One night of `inference-optimisation` hill-climbing (single-user decode + cold prefill) on
**Qwen4-35B-A3B UD-Q4_K_XL** served by **Strata** on an **AMD Radeon RX 7900 XTX 24 GB (`gfx1100`)**.
Two engines were compared: the community bring-up build (Strata PR #7774 + the geometry-derived `rdna_gr` fix)
and the official Strata 0.2.27 shape engine (`strata-q4-lite` 0.1.74.1).

## Headline

| Metric | Baseline | Tuned | Ratio | How measured |
|---|---:|---:|---:|---|
| c1 decode (512-token panel, T=0) | 132.42 tok/s | **136.47 tok/s** | **+3.06%** | `bench.py`, median of 3 runs × 6 samples, interleaved controls |
| TTFT, short prompt | 170.1 ms | **160.1 ms** | **−5.9%** | same |
| Prefill, 2,809-token cold prompt | 2,445.0 tok/s | 2,464.1 tok/s | +0.8% | `prompt_tokens / TTFT`, unique prompt |
| Prefill, 21,543-token cold prompt | 3,583.0 tok/s | 3,628.2 tok/s | +1.3% | same |
| Prefill, 86,153-token cold prompt | 3,740.8 tok/s | 3,775.6 tok/s | +0.9% | same |
| Long-context recall | — | **3/3 @ 129,111 tok**, **3/3 @ 249,472 tok** | — | 3 random codes at spread depths, answered exactly, 262K int8 KV window |
| Peak host RAM / VRAM | — | 28.3 GiB / 25.3 of 25.75 GB | — | 3 s sampler, `rocm-smi` |

**Tuned launch** (`qwen4-tuned` profile, 262,144-token window, int8 KV, MTP, vision on):

- MTP depth **`--spec 3`** (instead of 4)
- `STRATA_Q8_PACKED=0`
- `STRATA_MMVF_ROWS=0`

**Encode (prefill) winner is the other engine.** The official 0.1.74.1 engine with the same GGUF pack is
**+18–27%** faster at prefill but **−15%** at decode (the 28K/120K/245K columns are the direct depth
script used for both engines, the 21.5K/86K columns are the harness); the two profiles are kept separate:

| Engine (same pack, 262K) | Decode (512-token panel) | Prefill 21.5K | Prefill 86K | Prefill 28K direct | Prefill 120K direct | Prefill 245K direct |
|---|---:|---:|---:|---:|---:|---:|
| custom 0.1.73 + rdna fix, tuned | **136.5** | 3,628 | 3,776 | 3,745 | 3,688 | 3,485 |
| official `strata-q4-lite` 0.1.74.1 | 113–114 | **4,283** | **4,651** | **4,772** | **4,548** | **4,201** |

## Hardware / software

- AMD Radeon RX 7900 XTX 24 GB (`gfx1100`, RDNA3), Ryzen 9 7900X, 30.4 GiB RAM, Omarchy 4.5.0,
  kernel 7.2.15-4-omarchy, ROCm 7.2.4. Host tuning for every number: 320 W cap, −160 mV, 1300 MHz VRAM clock.
- Strata Terminal 0.2.27 (Control 0.1.74.4); model converted from Unsloth
  `Qwen4-35B-A3B-GGUF` UD-Q4_K_XL shard 1 (`qwen4_split_gguf.py` → `iq_pack.py --compat-bf16`),
  MTP sidecar from the Q8_0 file. The PLE table came from the same repo's IQ3_XXS shard 2 (same
  10,986 MB table; not hash-verified across quants), and the official release ships a dedicated PLE file.
  Vision was on through the install's own CPU vision tower (`strata-vision`, mmproj-BF16), but no image
  request contributed to the numbers below.
- Engine for decode: Strata PR #7774 head `ac85058` + a local `rdna_gr` geometry patch
  (`N`/`HC`/`LR` from `kCompiledGeometry`) — the same fix is upstream in the official 0.1.74.1 engine, which
  prints `the rdna read matches the plain read` on this card.
- Engine for encode: official shape component `strata-q4-lite` 0.1.74.1 (program `strata`, the GGUF build).

## Levers that mattered (and the ones that did not)

See `PLAN.md` for every run and `references/levers.md` / `references/gotchas.md` additions in the PR.

Accepted: MTP depth 4→3 (+3.5% screening), `STRATA_Q8_PACKED=0` (+2.0%), `STRATA_MMVF_ROWS=0` (+1.5%);
the combination validated at +3.1% decode with no metric regressed.

Rejected on this card: MTP `--spec` 2/5/6/8; `--spec-min-p` 0.3/0.4/0.6/0.7; `STRATA_TSUM=0` (−3.2%);
`STRATA_PLE_BATCH=0` (prefill −17%); `STRATA_HC_Q8=0` (−1.2%); KV `k8v4`/`q4_0` (decode −1.5%, prefill path
fails); prefill chunks 4,096/16,384/32,768 (neutral); `STRATA_ARGMAX_MULTI=0`, `STRATA_ATTN_V3=1`,
`STRATA_ATTN_PRE75=1`, `STRATA_COLD_OVERLAP=0`, `STRATA_ARENA_FILE_CACHE=0`, `STRATA_ADAPT_OVERLAP/ASYNC/NOWAIT=1`,
`STRATA_BF16_TC=1`, `STRATA_QSA_SLOTS=1`, context 32K/128K, `--vram-reserve-mib 128` (all inside ±2% drift;
a duplicate baseline in the context phase showed +1.8%, which is why those were not accepted).

## Method

`scripts/bench.py` (local copy with the `on_ac()` peripheral-battery fix from PR #26): fixed 512-token prompt
panel, temperature 0, streaming with `include_usage`, token counts from server usage stats, median of N,
cold unique prompts sized with the real tokenizer (actual counts reported), control → candidate → control
interleaving, memory watchdog. A candidate was accepted only if it beat **both** neighbouring controls and
regressed nothing by >3%. Long-context gate: 3 needles at spread depths, 129K and 249K tokens; both 3/3.

## Limits

- RX 7900 XTX bandwidth and matmul throughput were **not measured** (no `rocm-bandwidth-test`/clpeak); the
  decode ceiling is an estimate (150–250 tok/s for one user), the prefill ceiling is anchored on what the
  official engine actually reaches (4.2–4.8k tok/s).
- Single slot (`parallel: 1`); no cN/concurrency measurement.
- spec3 vs spec4 output equivalence was spot-checked (needles 3/3, arithmetic/colour/German sanity), not formally proven.
- No test beyond 249K tokens; 1M is not practical on 24 GB with this quant (int8 KV alone 11.6 GiB).

## Files

- `PLAN.md` — curated experiment log, all verdicts, VOID sections (measurement bugs that cost time)
- `THEORY.md` — ceilings and byte/FLOP arithmetic
- `ledger.jsonl` — raw `bench.py` ledger (156 rows, paths scrubbed)
- `validation-confirm.json` — the interleaved confirmation run
- `launch.sh`, `launch-config.json` — reproduction (paths as `<home>` placeholders)
