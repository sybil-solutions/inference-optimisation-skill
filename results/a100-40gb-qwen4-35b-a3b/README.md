# Qwen4-35B-A3B (`UD-Q4_K_XL`) on NVIDIA A100-SXM4-40GB (`llama.cpp b13810`)

Hill-climb results, measured hardware ceilings, and lossless serving recipe for **`unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL`** (with `mmproj-BF16.gguf` vision retained and `262,144` / 256K F16 KV context) on a Colab **`NVIDIA A100-SXM4-40GB`** + `83.5 GB` High-RAM host.

## Hardware & Engine
- **GPU:** `NVIDIA A100-SXM4-40GB` (`39.49 GiB` usable VRAM), steady `1410 MHz` SM / `1215 MHz` Mem under load, `41–44 °C`.
- **Measured bare-metal ceilings:** `1,374.26 GB/s` device copy bandwidth (88.4% of 1,555 GB/s spec), `265.62 TFLOPS` FP16 GEMM (`4096³`) / `263.81 TFLOPS` (`8192³`).
- **Engine:** `llama.cpp 1.2.0-dev` (`b13810`, commit `2bbde6cd1`, CUDA 12.8).
- **Constraints:** VRAM cap `< 38 GiB` (`38,912 MiB`), `262,144` context window, retain `--mmproj mmproj-BF16.gguf`, lossless config levers only.

## Before → After Summary

Measured on `127.0.0.1:18080`, cold server restart between configs, 2 discarded warmup calls, fixed 6-prompt panel (`temperature=0.0, seed=42`, `enable_thinking=False`), flanked by neighbouring controls (control-to-control drift `< ±0.5%`).

| Metric | Cold Baseline (`C0`) | Warm Control (`L1_ctrl`) | Final Winner (`W_FINAL`) | Delta (vs Cold / Warm) |
|---|---:|---:|---:|---:|
| **Short c1 decode (med / min)** | `100.1 / 94.1 tok/s` | `113.2 / 113.1 tok/s` | **`159.2 / 139.2 tok/s`** (max `177.6`) | **`+59.0%` / `+40.6%`** |
| **42.9K cold prefill** | `4,038.3 tok/s` (`10.61s`) | `4,058.0 tok/s` (`10.56s`) | **`4,825.9 tok/s`** (`8.88s`) | **`+19.5%` / `+18.9%`** |
| **42.9K warm decode (med / min)** | `90.6 / 87.3 tok/s` | `103.9 / 103.6 tok/s` | **`151.2 / 132.7 tok/s`** | **`+66.9%` / `+45.5%`** |
| **116.3K long-context gate** | — | — | Prefill **`4,372.5 tok/s`**, decode **`136.9 tok/s`** | 3/3 needles exact |
| **Cross-session switch (42.9K→14.2K→42.9K)** | `251.1 ms` | `263.6 ms` | **`348.6 ms`** (`41,857` cached tokens) | `32 GiB` RAM cache |
| **Peak VRAM** | `31,781 MiB` | `31,781 MiB` | **`33,509 MiB`** (`33,581 MiB` at 116K+vision) | `5.2 GiB` below 38 GiB cap |

## Winning Launch Command

```bash
LD_LIBRARY_PATH="<LLAMA_DIR>:/usr/lib64-nvidia:${LD_LIBRARY_PATH:-}" \
  "<LLAMA_DIR>/llama-server" \
  -m "<MODEL_DIR>/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
  --mmproj "<MODEL_DIR>/mmproj-BF16.gguf" \
  --host 127.0.0.1 --port 18080 \
  --alias qwen4-35b-a3b \
  -ngl 99 -c 262144 -np 1 \
  --load-mode mmap --lazy-mode off -ot per_layer_token_embd=CPU \
  -fa on -b 4096 -ub 1024 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --cache-ram 32768 --jinja --metrics \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0
```

## Key Findings (Accepted & Rejected)
- **Accepted — Engram RAM residency (`--lazy-mode off`):** Pre-faults the `11.52 GB` `per_layer_token_embd` table into host RAM instead of lazy page-faulting from cloud block storage (`100.1 → 114.0 tok/s`, `+13.9%` on fresh boot; beats both warm controls `+0.7–1.7%` for `+14s` one-time startup).
- **Accepted — Built-in Q5_K MTP (`--spec-type draft-mtp --spec-draft-n-max 2`):** Best across all 4 speculation variants (`69.6%` short / `79.9%` 42.9K acceptance, `158.4 / 154.2 tok/s`, `+1.26 GiB` VRAM).
- **Accepted — MoE prefill ubatch (`-b 4096 -ub 1024`):** Doubles tokens/expert (16 → 32 across 256 experts, top-8), lifting 42.9K prefill `+23.0%` (`3,930 → 4,834 tok/s`) with `<1%` decode difference.
- **Accepted — Host prompt cache (`--cache-ram 32768`):** `0` extra VRAM, 4× larger prompt cache for multi-session switching on high-RAM hosts.
- **Rejected:**
  - Built-in MTP `n_max=1` (`139.0 / 130.1 tok/s`) and `n_max=3` (`151.3 / 147.2 tok/s`).
  - Standalone `mtp-Qwen4-35B-A3B-Q8_0.gguf` (`156.6 / 150.3 tok/s`, `+1,390 MiB` VRAM — slower than built-in Q5_K on A100 1.37 TB/s HBM2e, opposite of 8 TB/s B200).
  - External `dflash-Qwen4-35B-A3B-Q8_0.gguf` (`n_max=7 / 15`): only `17.2%` acceptance (`829/4822`), regressing short decode to `97.5 / 104.0 tok/s` (min `49.0`).
  - `--spec-draft-p-min 0.4`: forces probability sync off the GPU fast path, regressing decode `-22%` (`124.2 tok/s`).
  - `-b 4096 -ub 2048`: raises prefill to `5,572.5 tok/s` (`+41.8%`), but regresses 42.9K decode `-3.5%` (`149.4 tok/s`, exceeding the 3% gate) and coarsens Gated DeltaNet recurrent-state cache rollback to 2,048-token boundaries.
  - `-c 524288 -np 2` (2×256K F16 KV): hit `40,289 MiB`, rejected by the `38 GiB` memory cap watchdog.

## Qualification Gates
1. **116K 3-Needle Retrieval (`116,328` tokens):** PASS (`TV-8842-KILO`, `19-47-83-BLUE`, `418.75 MHz` extracted verbatim; `4,372.5 tok/s` prefill, `136.9 tok/s` decode).
2. **Vision (`--mmproj mmproj-BF16.gguf`):** PASS (64×64 red PNG → `'red'`).
3. **Thinking + Tool Calling (`--jinja`):** PASS (`reasoning_content` present + valid `get_weather({"city":"Tokyo"})` tool call).
4. **Greedy equivalence vs `C0`:** 1 near-tie token divergence on prompt 0 (`from typing import Optional` vs `\n\nclass LRUCache`), caused by `M=3` speculative verify GEMM vs `M=1` matvec FP accumulation order; weights and F16 KV remain 100% lossless.

## Files
- [`THEORY.md`](THEORY.md): exact GGUF byte accounting and hardware ceilings.
- [`PLAN.md`](PLAN.md): timestamped experiment log across all 22 runs (controls, winners, rejections).
- [`ledger.jsonl`](ledger.jsonl): raw machine-readable JSONL records (HW probe, all runs, qualification gates).
- [`best-config.json`](best-config.json): pinned winning configuration.
