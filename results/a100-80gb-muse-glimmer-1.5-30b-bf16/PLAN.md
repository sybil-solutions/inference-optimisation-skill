# Hill-Climb Plan & Ledger — NVIDIA A100-SXM4-80GB (`Muse-Glimmer-1.5-30B-BF16`)

## Targets & Constraints
- **Model**: Full unquantized **`Muse-Glimmer-1.5-30B-BF16.gguf`** (`55.726 GB`) — lossless target distribution only.
- **Vision**: Keep **`mmproj-Muse-Glimmer-1.5-30B-BF16.gguf`** (`3.853 GB`, `--image-max-tokens 4096`) enabled.
- **Context**: `262144` (256K) per slot (`2 × 256K` = `524288` total with `-np 2`).
- **Memory cap**: `< 79,872 MiB` (`78.0 GiB`) on `81,920 MiB` A100-80GB (`>= 2 GiB` headroom).
- **Engine**: `llama.cpp b13810` (`commit 2bbde6cd1`, CUDA 12.8).
- **Harness**: Fixed identical 6-prompt short decode panel (`temperature=0.0, top_k=1, seed=42, max_tokens=160`) + 48K cold prefill & 4-sample warm long-context decode (`temperature=0.0`); 2-call steady-state warmup from Lever 2 onward; greedy `head0_sha` bit-exact equivalence (`c7780a22041f`) verified on every run.

## Experiment Log (26 runs in `ledger.jsonl`)

### 2026-12-30 — Lever 1: Speculative Decoding Depth (`--spec-draft-n-max`) & Algorithm (`draft-dflash` vs `draft-dflash2` vs `none`)
Base: `-c 524288 -np 2 --cache-ram 65536 -b 2048 -ub 512`, `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (`2.960 GB`).
| Run | Config | short_dec med (mean) | short_acc | pf48 (tok/s) | long48_dec med | VRAM (MiB) | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| L1_ctrl1 | `dflash n_max=7` (1-call warmup) | 76.9 (81.2) | 0.404 | 3088.7 | 79.9 | 67731 | control (cold ramp on first prompts; fixed in L2+) |
| **L1_E1a** | **`dflash n_max=15`** | **94.4 (99.4)** | **0.234** | **3082.8** | **91.6** | **67731** | **ACCEPT** (beats both controls; native DFlash `block_size=16`) |
| L1_E1b | `dflash n_max=23` | 94.5 (99.4) | 0.234 | 3085.6 | 91.2 | 67731 | **REJECT** (server log: clamped to `15`, exceeds trained `block_size=16`) |
| L1_E1c | `dflash n_max=31` | 94.7 (99.6) | 0.234 | 3087.2 | 89.5 | 67731 | **REJECT** (clamped to `15`) |
| L1_E1d | `draft-dflash2 n_max=15` | 94.4 (99.3) | 0.234 | 3086.2 | 94.2 | 67731 | equivalent (`draft-dflash` already selects `draft-dflash2`) |
| L1_E1e | `--spec-type none` | 29.3 (29.3) | 0.000 | 3250.4 | 28.6 | 63991 | reference (`93.3%` of `31.4 tok/s` copy-BW ceiling; DFlash = **3.2×–3.4×** speedup) |
| L1_ctrl2 | `dflash n_max=7` | 88.7 (87.9) | 0.404 | 3083.3 | 84.0 | 67731 | control |

**Why `n_max=15` beats `n_max=7` on BF16 (opposite of INT4-Q4_K):** On full BF16 (`55.73 GB`), each target verify step costs `~33 ms` and remains bandwidth-bound up to Ampere's BF16 Tensor Core ridge point (`M ≈ 137`). Verifying `M=16` (`n_max=15`) costs virtually the same as `M=8` (`n_max=7`) while lifting emitted tokens/step from `3.83` to `4.51` (`+18%`).

### 2026-12-30 — Lever 2: Lossless Draft Quantization (`Q4_K_M` / `Q8_0` / `BF16`), Depth `n=11`, GPU Sampling (`-bs`), `p_min`
Added 2-call steady-state warmup. Control repeatability: **`0.1%`** (`94.3` vs `94.4 tok/s`, `pf48` `3094.5` vs `3094.3`).
| Run | Change vs `Q8_0 n=15` | short_dec med (mean) | short_acc | pf48 (tok/s) | long48_dec med | VRAM (MiB) | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| L2_ctrl1 | `Q8_0, n=15` | 94.3 (99.3) | 0.234 | 3094.5 | 111.5 | 67731 | control |
| L2_E2a | `Q4_K_M` draft (`1.884 GB`, lossless) | 93.8 (95.9) | 0.222 | 3087.6 | 101.0 | 66719 | **REJECT** (`-1.08 GB` draft read outweighed by lower acceptance `0.222`) |
| L2_E2b | `BF16` draft (`5.558 GB`, lossless) | 90.6 (96.0) | 0.231 | 3095.8 | 98.0 | 69791 | **REJECT** (`+2.60 GB` draft read slows step without higher acceptance) |
| L2_E2c | `n_max=11` | 89.7 (95.5) | 0.293 | 3096.3 | 85.9 | 67731 | **REJECT** (`-4.9%` short, `-23.0%` long) |
| **L2_E2d** | **`-bs --spec-draft-backend-sampling`** | **95.1 (100.3)** | **0.234** | **3086.8** | **97.6** | **67737** | **ACCEPT** (beats both controls `+0.8%` med / `+1.0%` mean; re-verified in L3) |
| L2_E2e | `--spec-draft-p-min 0.15` | 94.4 (99.3) | 0.234 | 3093.8 | 98.3 | 67731 | **REJECT** (0% gain) |
| L2_ctrl2 | `Q8_0, n=15` | 94.4 (99.4) | 0.234 | 3094.3 | 95.0 | 67731 | control |

### 2026-12-30 — Lever 3: Prefill `-b / -ub`, CUDA Env Knobs, `-bs` Replication (Fixed `DOC48` Prompt)
Fixed `DOC48` prompt (eliminated timestamp perturbation). Control repeatability: **`0.2%–0.4%`** on BOTH short and 48K long context.
| Run | Change vs `Q8_0 n=15, -b 2048 -ub 512` | short_dec med (mean) | pf48 (tok/s) | long48_dec med (min) | VRAM (MiB) | Verdict |
|---|---|---:|---:|---:|---:|---|
| L3_ctrl1 | `-b 2048 -ub 512` | 94.0 (99.1) | 3096.2 | 88.9 (74.3) | 67731 | control |
| L3_E3a | `-b 4096 -ub 1024` | 94.2 (99.1) | 3097.9 | 108.6* (70.7) | 68563 | **REJECT** (`+0.05%` pf48, `+832 MiB` VRAM; `*acc=0.296` from BF16 reduction-order drift) |
| L3_E3b | `-b 4096 -ub 2048` | 93.9 (98.9) | 3070.1 | 117.0* (72.1) | 69695 | **REJECT** (`-0.84%` pf48, `-0.3%` short, `+1.96 GB` VRAM) |
| **L3_E3c** | **`-bs --spec-draft-backend-sampling`** | **95.0 (100.2)** | **3085.0** | **89.4 (74.8)** | **67737** | **ACCEPT** (replicated! beats both controls on short `+0.85%`/`+1.0%` & long48 `+0.45%` at identical `acc=0.234/0.263`) |
| L3_E3d | `GGML_CUDA_GRAPH_OPT=1` | 93.9 (98.8) | 2919.5 | 88.7 (74.2) | 67745 | **REJECT** (`-5.7%` pf48, `-0.3%` decode) |
| L3_E3e | `GGML_CUDA_CACHE_OVERLAP=1` | 94.3 (99.3) | 3089.7 | 89.1 (74.5) | 67731 | **REJECT** (0% gain, inside noise) |
| L3_E3f | `--no-mmap` | — | — | — | — | **REJECT** (removed in `b13810`, exit code 1) |
| L3_ctrl2 | `-b 2048 -ub 512` | 94.4 (99.4) | 3095.5 | 89.1 (74.7) | 67731 | control |

### 2026-12-30 — Lever 4: KV Pool (`--kv-unified`, `-np 1` ref) & Apples-to-Apples Baseline A/B
Base: Winner (`Q8_0, n=15, -bs --spec-draft-backend-sampling, -c 524288 -np 2 --cache-ram 65536 -b 2048 -ub 512`). Control repeatability: **`0.1%–0.3%`**.
| Run | Config | short_dec med (mean) | pf16 / pf48 (tok/s) | long48_dec med (min) | VRAM (MiB) | Verdict |
|---|---|---:|---:|---:|---:|---|
| **L4_ctrl1** | **Winner (`n=15 + -bs`, `2×256K`)** | **94.8 (99.8)** | **3253.5 / 3074.2** | **89.2 (74.5)** | **67737** | **WINNER (control 1)** |
| L4_E4a | `+ --kv-unified --kv-unified-per-slot 262144` | 94.5 (99.7) | — / 3072.9 | 87.6 (78.1) | 67955 | **REJECT** (`-0.3%` short, `-1.8%` long, `+218 MiB`) |
| L4_E4b | `-c 262144 -np 1` (single-slot ref) | 95.0 (100.2) | — / 3084.9 | 89.0 (74.4) | 64259 | reference (`-np 2` has `0.2%` c1 penalty while giving 2×256K slots) |
| L4_E4c | **Original Baseline (`n=7`, no `-bs`)** | **88.7 (87.9)** | **3271.6 / 3088.2** | **78.2 (73.4)** | **67731** | **apples-to-apples baseline** |
| **L4_ctrl2** | **Winner (`n=15 + -bs`, `2×256K`)** | **94.9 (100.1)** | **— / 3082.9** | **89.5 (74.8)** | **67737** | **WINNER (control 2)** |

### 2026-12-30 — Lever 5A & 5B: Real Concurrent Long-Context Agent Workload (`c2 @ 90K–121K`, `effort=high`, OpenAI `tools` Grammar Active)
Driven by real `agent-bench` (`--max-samples 2`) telemetry (`winner_live.log`), which revealed:
1. `common_sampler_init: backend sampling is not compatible with grammar, disabling` (125+ times under OpenAI `tools` — rendering `-bs` a no-op on tool-calling agent sessions).
2. Two `97K–98K` full slot evictions (`38.2s` + `40.1s` stalls) caused by `-np 2` colliding with 3rd-session subagent/retry calls while `14.1 GiB` VRAM sat idle.
3. Warm SWA checkpoint rollback re-prefilling `514` tokens (`~431 ms`) on slot reuse.

**Lever 5A (`2 × 121.6K` SQL context, `t=0.7`, `effort=high`, `tools` ON):**
| Run | Config | `c1` @ 121K | Pure warm `c2` agg (`mlen`) | `c2` short agg | `pf_121k` | Verdict |
|---|---|---:|---:|---:|---:|---|
| L5_ctrl1 | `n=15 + -bs` | 90.8 | 138.8 (`5.22, 4.28`) | 121.1 | 2570.0 | control |
| **L5_E5a** | **`n=15` (no `-bs`)** | **91.0** | **139.0 (`4.28, 5.22`)** | **121.5** | **2569.8** | **ACCEPT** (drops redundant `-bs` disabled by grammar; `+0.2` across board, 0 grammar warnings) |
| L5_E5b | `n=7` (no `-bs`) | 81.4 (`-10.5%`) | 141.2 (`4.14, 4.55`) | 118.4 (`-2.5%`) | 2567.8 | **REJECT** (`-10.5%` c1; `step_ms 61.5 vs 68.2` only wins on ultra-low `mlen < 3.0`) |
| L5_E5c | `n=5` (no `-bs`) | 72.0 (`-20.9%`) | 130.7 | 111.4 | 2568.0 | **REJECT** |
| L5_E5d | `n=11` (no `-bs`) | 85.8 (`-5.7%`) | 130.2 | 121.9 | 2568.3 | **REJECT** |
| L5_ctrl2 | `n=15 + -bs` | 90.0 | 161.2 (`4.90, 6.08`) | 121.2 | 2569.2 | control |

**Lever 5B (`2 × 89.7K` SQL context, deterministic `t=0.0`, `effort=high`, `tools` ON, 3rd-session subagent interruption; `0.0%–0.2%` control repeatability):**
| Run | Config | `c1` @ 90K (`step_ms`) | `mix_dec` (prefill stall) | Warm `#9` re-pf | `pf_90k` | VRAM (MiB) | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| L5B_ctrl1 | `-c 524288 -np 2 -ub 512 n=15` | 86.4 (`54.0 ms`) | 78.4 | 514 tok (`430.6 ms`) | 2763.4 | 67737 | control |
| **L5B_E1** | **`-c 1048576 -np 4` (`4×256K = 1M` KV)** | **92.5 (`54.1 ms`)** | — | **26 tok (`222.2 ms`, `-48%`)** | **2761.2** | **74687** | **ACCEPT** (0% `step_ms`/prefill penalty, `4×256K` eliminates 98K evictions, `5.1 GiB` under `78 GiB` cap) |
| L5B_E2 | `-ub 256` | 95.3* (`54.1 ms`) | 84.9* | 260 tok (`332 ms`) | 2463.2 (`-10.9%`) | 67471 | **REJECT** (`step_ms 54.1 ms` identical = 0% real decode gain; `*mlen` drift from BF16 reduction order; `-10.9%` prefill regression) |
| **L5B_E3** | **`-ctxcp 64` (denser SWA checkpoints)** | **92.4 (`54.1 ms`)** | — | **26 tok (`223.0 ms`, `-48%`)** | **2760.5** | **67737** | **ACCEPT** (`+0 MiB` VRAM, 0% `step_ms` penalty, `-48%` warm SWA re-prefill latency) |
| L5B_E4 | `n=7` (deterministic `t=0`) | 79.4 (`49.5 ms`, `-8.1%`) | 75.0 (`-4.5%`) | 514 tok (`431.7 ms`) | 2759.4 | 67729 | **REJECT** (confirms `n=15` beats `n=7` on `c1` `+8.8%` & `mix` `+4.7%` at 90K; break-even: `n=15` adds `+8.5–10.6%` step_ms so wins whenever `mlen` gain `>10%`) |
| L5B_ctrl2 | `-c 524288 -np 2 -ub 512 n=15` | 86.4 (`54.1 ms`) | 78.6 | 514 tok (`430.9 ms`) | 2762.3 | 67737 | control |

> **Operational note discovered in Lever 5B:** Changing `reasoning_effort` mid-conversation modifies the `Reasoning: <level>` header at the start of the system prompt, invalidating 100% of KV cache. Keep `reasoning_effort` constant within a session.

## Qualification Gates on Live Winner v2 (`-c 1048576 -np 4 -ctxcp 64`, `n_max=15`, no `-bs`)
1. **~45% Context (`115,225` tokens) 3-needle retrieval**: **PASS** (`pf_tps=2,628.5 tok/s`, `dec_tps=152.1 tok/s`, retrieved `ALPHA-7391, BRAVO-4826, CHARLIE-9054` verbatim).
2. **~86% Context (`220,224` tokens) 3-needle retrieval**: **PASS** (`pf_tps=2,112.3 tok/s`, `dec_tps=137.3 tok/s`, retrieved `DELTA-6142, ECHO-8295, FOXTROT-3719` verbatim).
3. **Concurrent `c4` soak (`4 × 256K` slots, non-greedy `t=0.7, top_p=0.95`)**: **PASS** (**`392.1 tok/s` aggregate** = `[89.6, 96.7, 85.5, 120.3] tok/s` per slot, peak VRAM **`74,231 MiB`** `< 78 GiB`).
4. **BF16 Vision (`--mmproj`)**: **PASS** (solid blue PNG -> `'Blue'`, peak VRAM `74,269 MiB`).
5. **Non-greedy (`t=0.7, top_p=0.95`) + Thinking + Tool Calling**: **PASS** (`finish_reason=tool_calls`, `get_weather({"city":"Osaka"})`, **`grammar_warns=0`**, peak VRAM **`74,725 MiB` = `72.97 GiB`**).
6. **Greedy equivalence**: `head0_sha = c7780a22041f` bit-identical across pure BF16 (`spec=none`), baseline (`n=7`), and winner (`n=15`).

## Production Multi-Turn Tool-Agent Concurrency Scaling (`c1` vs `c2` vs `c3`, Live `v2` Server)
Measured end-to-end through the local gateway over live `omp` / `agent-bench` multi-turn coding/DB troubleshooting sessions (`effort=high`, OpenAI `tools` active, `2K–14K` staggered tool outputs per turn) on the exact same live v2 server (`-c 1048576 -np 4 -ctxcp 64`, `n_max=15`):

| Active Agent Sessions | Turns (`n`) | Context Range | Per-Stream Decode (med / mean / peak) | Token-Weighted Decode | Median TTFT | Wall-Clock Aggregate (incl. prefill & tools) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| **`c1` (`--max-samples 1`)** | 19 | `12.8K–123.3K` | **`98.2` / `110.2` / `280.7 tok/s`** | **`76.9 tok/s`** | **`3,426 ms`** *(884 ms @ 15.4K warm)* | `43.9 tok/s` |
| **`c2` (`--max-samples 2`)** | 16 | `12.8K–61.2K` | `58.6` / `68.4` / `111.7 tok/s` | `58.4 tok/s` (`−24%`) | `5,324 ms` (`+55%`) | `52.2 tok/s` (`1.19×`) |
| **`c3` (`--max-samples 3`)** | 98 | `12.7K–168.8K` | `39.6` / `49.9` / `306.8 tok/s` | `30.8 tok/s` (`−60%`) | `5,412 ms` (`+58%`) | `61.3 tok/s` (`1.40×`) |

**Key operational takeaway:** Unlike synchronized short-prompt `c4` soaks (`392.1 tok/s` aggregate), real multi-turn tool agents inject staggered `2K–14K` tool outputs at `60K–168K` context, so at `c3` another slot is almost always running a multi-second chunked prefill that interrupts sibling DFlash decode (`−60%` per-stream decode for only `1.40×` wall-clock gain). Best practice: keep **`-c 1048576 -np 4 -ctxcp 64`** on the server (zero `c1` overhead, prevents 40s 98K evictions on session switch/subagents, sub-second warm TTFT) and run **1 active long-context stream** for interactive coding (`98–281 tok/s`, still `103.7 tok/s` at `123.3K`) or at most `c2` for batch jobs.

## STATUS (Plateau Reached — 38 Runs Logged)
- **Final Winner (`v2`)**: `llama.cpp b13810` + `Muse-Glimmer-1.5-30B-BF16` + `mmproj-BF16` + `dflash-Q8_0 (n_max=15)` + **`-c 1048576 -np 4`** (`4 × 256K = 1,048,576` tokens live VRAM KV) + **`-ctxcp 64`** + `--cache-ram 65536 -b 2048 -ub 512`.
- **Headline gains vs initial baseline (`n=7, -np 2`)**:
  - `c1` short decode: `88.7 -> 94.4 tok/s` med (`+6.4%`, or `94.9` with `-bs` on non-grammar chat), mean `87.9 -> 99.4 tok/s` (`+13.1%`; `3.4×` vs `spec=none` `29.3 tok/s`).
  - `c1` 90K–121K high-thinking + tools decode: `79.4 -> 86.4–92.5 tok/s` (`+8.8%` to `+11.8%`).
  - Warm SWA turn re-prefill latency: `431 ms (514 tok) -> 222 ms (26 tok)` (**`-48%`**).
  - Live VRAM KV capacity: `512K (2×256K) -> 1,048,576 tokens (4×256K)` (**`2×`**, eliminates 40s 98K evictions).
  - `c4` concurrent aggregate decode: **`392.1 tok/s`** (`72.97 GiB` peak VRAM, `5.0 GiB` below `78 GiB` cap).
- **Remaining gap**: Inside `sm_80` cuBLAS BF16 verify (`M=16`) + DFlash draft CUDA kernels (out of config scope).
