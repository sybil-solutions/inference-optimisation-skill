# Muse-Glimmer-1.5-30B (Full `BF16`) on NVIDIA A100-SXM4-80GB (`llama.cpp b13810`, DFlash 2)

Hill-climb results (5 levers, 38 bracketed runs), measured bare-metal ceilings, and lossless serving recipe for full unquantized **`Muse-Glimmer-1.5-30B-BF16.gguf`** (`55.726 GB`), retaining **`mmproj-Muse-Glimmer-1.5-30B-BF16.gguf`** (`3.853 GB` vision), **`dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`** (`2.960 GB` lossless speculative drafter), and **4 × 256K (`1,048,576` tokens)** live VRAM KV slots on a Colab **`NVIDIA A100-SXM4-80GB`** + `167 GiB` High-RAM host.

## Hardware & Engine
- **GPU:** `NVIDIA A100-SXM4-80GB` (`81,920 MiB` HBM2e), Driver `580.82.07`, Power limit `400 W`, steady `1410 MHz` SM / `51–57 °C` under load.
- **Measured bare-metal ceilings:** `1,747.6 GB/s` device copy bandwidth (`85.7%` of `2,039 GB/s` spec), `239.7 TFLOPS` BF16 GEMM (`8192³`) / `278.9 TFLOPS` FP16 GEMM (`8192³`).
- **Engine:** `llama.cpp b13810` (`commit 2bbde6cd1`, CUDA 12.8).
- **Constraints:** VRAM cap `< 78 GiB` (`79,872 MiB`), `262,144` (256K) per-slot context, retain BF16 target & BF16 `--mmproj`, lossless config levers only.

## Before → After Summary

Measured on `127.0.0.1:18080`, fresh server restart between configs, 2-call steady-state warmup, flanked by neighbouring controls (`0.0%–0.3%` control repeatability).

| Metric | Baseline (`n_max=7`, `-np 2`) | Winner v2 (`n_max=15`, `-np 4` 1M KV, `-ctxcp 64`) | Delta | Practical Ceiling |
| --- | ---: | ---: | ---: | ---: |
| **Short c1 decode (med / mean of 6)** | `88.7` / `87.9 tok/s` | **`94.4`** / **`99.4 tok/s`** *(94.9 / 100.0 w/ `-bs` non-grammar)* | **`+6.4%` / `+13.1%`** | `134.3 tok/s` (`a=4.51`, `74%`) |
| **90K–121K agent decode (`effort=high`, tools ON)** | `79.4` / `81.4 tok/s` | **`86.4–92.5`** / **`91.0 tok/s`** | **`+8.8%` to `+11.8%`** | `132 tok/s` |
| **No-speculation BF16 reference** | `29.3 tok/s` | `29.3 tok/s` (`--spec-type none`) | Winner is **`3.4×`** faster | `31.4 tok/s` (`93.3%` copy BW) |
| **Warm SWA slot re-prefill (90K turn)** | `514 tok` (`431 ms`) | **`26 tok` (`222 ms`)** | **`−48.4%` warm TTFT** | — |
| **Live VRAM KV pool** | `2 × 256K` (`512K`) | **`4 × 256K` (`1,048,576` tokens)** | **`2×` slots** (eliminates 40s 98K evictions) | `< 78 GiB` cap |
| **Concurrent `c4` aggregate decode (`t=0.7`)** | — | **`392.1 tok/s`** (`[89.6, 96.7, 85.5, 120.3]`) | 4 active 256K slots | — |
| **Cold prefill (`16K / 48K / 90K / 115K / 220K`)** | `3,272 / 3,088 / 2,759` | **`3,254 / 3,096 / 2,761 / 2,629 / 2,112 tok/s`** | Flat (`~81%` BF16 peak) | `~1,760–2,000` (50% peak) |
| **Peak VRAM (`c4` + vision + tools)** | `67,731 MiB` | **`74,725 MiB`** (`72.97 GiB`) | `5.0 GiB` under `78 GiB` cap | `< 79,872 MiB` cap |

## Key Findings (5 Levers, 38 Runs)
- **Opposite optimal `n_max` vs INT4-Q4_K (`#53`):** Full BF16 weights (`55.73 GB`) stay memory-bandwidth bound across verify batches up to Ampere's BF16 ridge point (`M ≈ 137`), so `--spec-draft-n-max 15` (`block_size=16`) adds only `+8.5%` (`c1`) to `+10.6%` (`c2`) per-step verify time (`step_ms`: `54.1` vs `49.5 ms` @ 90K) while lifting emitted tokens/step by `+18%–22%` on code/SQL/tools (`+8.8%–14.3%` end-to-end). Break-even law: `n_max=15` wins whenever `mlen` gain exceeds `~10%`; only ultra-low-acceptance free-form reasoning (`mlen < 3.0`) slightly favours `n_max=7`.
- **1M-token live VRAM KV pool (`-c 1048576 -np 4`) + denser SWA checkpoints (`-ctxcp 64`):** Real 2-agent production logs showed two 98K full slot evictions (`38–40 s` stalls) when 3rd-session subagents collided with `-np 2`. Each extra full 256K slot costs only `3.4 GiB` VRAM, so `4 × 256K = 1,048,576` tokens fits at `72.97 GiB` with **0.0% `step_ms` or prefill penalty** (`c4` soak hits **`392.1 tok/s` aggregate**), and `-ctxcp 64` cuts warm SWA re-prefill from `514 tok (431 ms)` to `26 tok (222 ms)` at `+0 MiB` VRAM.
- **Grammar disables `-bs` on tool-calling agents:** Server logs revealed `backend sampling is not compatible with grammar, disabling` on every OpenAI `tools` request; `-bs` gives `+0.8–1.1%` on plain non-grammar chat, but is dropped from the default agent recipe for zero warnings and `+0.2 tok/s` cleaner throughput.
- **Step-time verification caught a false-positive `-ub 256` win:** Lowering `-ub` from `512` to `256` appeared `+10%` faster on one greedy 90K prompt due to BF16 reduction-order `mlen` drift, but `step_ms` was identical (`54.1 ms` vs `54.1 ms`) while cold 90K prefill regressed `-10.9%` — rejected.
- **Operational trap & client concurrency sweet spot:** (1) Changing `reasoning_effort` mid-conversation edits the `Reasoning: <level>` system-prompt header at position 0, invalidating 100% of KV cache. (2) In real multi-turn tool-agent sessions (`12.7K–168.8K` ctx, `2K–14K` staggered tool outputs), scaling active clients `c1 → c2 → c3` degrades per-stream token-weighted decode from **`76.9 → 58.4 → 30.8 tok/s` (`−60%`)** (per-request median **`98.2 → 58.6 → 39.6 tok/s`**, `c1` peak **`280.7 tok/s`**, still `103.7 tok/s` at `123.3K`) for only `1.40×` wall-clock gain (`43.9 → 61.3 tok/s`), because staggered long prefills continuously stall sibling DFlash decode. Keep `-np 4 -ctxcp 64` server-side for zero-eviction slot residency (0% `c1` penalty) and run `c1` for interactive speed (`c2` max for batch evals).

## Winning Launch Command

```bash
llama-server \
  -m Muse-Glimmer-1.5-30B-BF16.gguf \
  --mmproj mmproj-Muse-Glimmer-1.5-30B-BF16.gguf \
  --image-max-tokens 4096 \
  --model-draft dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --spec-type draft-dflash \
  --spec-draft-n-max 15 \
  -ngl 999 -ngld 999 -fa on \
  -c 1048576 -np 4 -ctxcp 64 --cache-ram 65536 \
  -b 2048 -ub 512 --jinja --metrics
```

## Qualification Gates (5/5 PASS)
1. **~45% context (`115,225` tokens) 3-needle retrieval:** PASS (`ALPHA-7391, BRAVO-4826, CHARLIE-9054` exact; `2,628.5 tok/s` prefill, `152.1 tok/s` decode).
2. **~86% context (`220,224` tokens) 3-needle retrieval:** PASS (`DELTA-6142, ECHO-8295, FOXTROT-3719` exact; `2,112.3 tok/s` prefill, `137.3 tok/s` decode).
3. **Concurrent `c4` soak (`4 × 256K`, `t=0.7, top_p=0.95`):** PASS (**`392.1 tok/s` aggregate** = `[89.6, 96.7, 85.5, 120.3]`, `74,231 MiB` VRAM).
4. **BF16 Vision (`--mmproj`):** PASS (solid blue PNG → `'Blue'`, `74,269 MiB` VRAM).
5. **Non-greedy thinking + OpenAI tool calling:** PASS (`finish_reason=tool_calls`, `get_weather({"city":"Osaka"})`, `grammar_warns=0`, peak `74,725 MiB` VRAM).
6. **Greedy equivalence:** Bit-identical `head0_sha = c7780a22041f` across `--spec-type none`, baseline (`n=7`), and winner (`n=15`).

## Files
- [`THEORY.md`](THEORY.md): measured hardware bandwidth/FLOPS and decode/prefill ceilings.
- [`PLAN.md`](PLAN.md): full 5-lever (38-run) experiment log with neighbouring controls, `step_ms` analysis, and rejections.
- [`ledger.jsonl`](ledger.jsonl): machine-readable JSONL records for all 38 runs.
- [`best-config.json`](best-config.json): pinned winning configuration and gate summary.
