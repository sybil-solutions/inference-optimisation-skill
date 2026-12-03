# Engine and hardware gotchas

These were found the hard way. Versions matter; re-check on newer releases.

## General

- **A second engine on the same GPU,** or a stray benchmark still running, silently halves results or crashes both. Lock the GPU (`scripts/queue.sh`).
- **Correlate "device lost" crashes with the kernel log before blaming code.** Arc Pro B70 crashes turned out to be PCIe link drops: AER replay timeouts, then link down, 8 times in 3 days. They also spread to other devices on the same root complex.
- **Forced container stops during a long prefill** caused an Intel xe GPU page fault. Always abort, drain, then stop with a timeout.
- **Very large images can crash vision encoders.** Cap the longest edge.
- **Gateway or proxy timeouts** (often 600 s) cut off long-context tests. Test against the engine directly. Retry only on dropped connections, never on timeouts.
- **Shells and agents:** `pkill -f pattern` can kill the shell that runs it, and `pgrep -f` can wait on itself. Kill by PID.
- **Agent restarts** kill child processes. Detach long jobs (`setsid nohup … & disown`) and make them resumable.

## vLLM

- Prefix caching may be off by default for hybrid (SSM/GDN) models. Enable it and check `cached_tokens`.
- On Intel XPU, only `FULL_DECODE_ONLY` graphs worked. Piecewise capture failed with `UR_RESULT_ERROR_OUT_OF_RESOURCES`, and so did dynamic per-batch draft length, which forces piecewise graphs.
- With MTP, streaming sends several tokens per chunk. Use usage stats for token counts.
- mmap loading can be very slow; use `--safetensors-load-strategy eager`.
- On unified memory, `gpu_memory_utilization` is compared against free host RAM, and values near 0.985 are refused.

## SGLang

- **Speculative-decoding acceptance counters** update only when a request finishes.
- **Hybrid models need `--max-mamba-cache-size`** large enough for N requests plus speculative state. Otherwise concurrency silently stays at 1. A value of 4 was too small for even one request with speculation.
- **The XPU backend (0.5.x) had several bugs, patched in a plugin:**
  - verify was greedy-only at any temperature;
  - a stale GDN wrapper;
  - CUDA-only guards on mamba scatter;
  - missing fp8 descale in extend;
  - an fp8 Q cast in decode.
  - Prefill graphs are not supported by the XPU attention backend.
- **`--num-continuous-decode-steps` had no effect** with speculative decoding on.
- **Shared-expert fusion** is only enabled for some backends.
- **Large prefill-graph captures (2,048 tokens) used 6.3 GB and crashed;** capture up to 256–512.

## llama.cpp / GGML

- Quantized KV (q8_0) can be much slower on models with few KV layers.
- MTP/draft support can fall below the no-draft baseline on hard prompts.
- Check work-group sizes in backend kernels: a work-group of 1 in a SYCL copy kernel cost 7.8×.

## ExLlama / TabbyAPI

- On ROCm, HIP graphs leaked until crash. Disabling them was stable at 115.6 tok/s.
- A busy host CPU costs GPU decode on laptops: 107 → 75 tok/s.

## Hardware

- **Intel Xe (Arc), PyTorch XPU:**
  - `torch.topk` segfaulted on wide inputs (above about 2–8K). Use staged top-k or Gumbel-max with `multinomial`.
  - Split-K partial stores need uncached stores plus a clean fence on Xe3.
  - `UR_RESULT_ERROR_OUT_OF_RESOURCES` means too-large or piecewise graphs.
- **Intel integrated GPUs and other unified-memory devices:** GPU memory is invisible to cgroups; see `methodology.md`. Battery and power profiles move results 8–10%.
- **Apple silicon (Metal unified memory, measured across 8 GB M2 Air, 16 GB M1 Pro, and 128 GB M5 Max):**
  - **Default GPU wired cap (`iogpu.wired_limit_mb=0`):** macOS defaults to ~67% wired limit on ≤24 GB Macs (~5.33 GiB on 8 GB, ~10.67 GiB on 16 GB) and ~75% on ≥32 GB Macs (~96 GiB on 128 GB). Crossing it throws `kIOGPUCommandBufferCallbackErrorOutOfMemory` during prefill even while total RAM looks free (e.g., a 3.91 GiB 4-bit model OOM'd at 64K `f16` KV on 8 GB M2 Air; an 11.66 GB file OOM'd on 16 GB M1 Pro). Record `sysctl -n iogpu.wired_limit_mb` and watch `vm_stat` swapouts alongside `ioreg` `"In use system memory"`.
  - **2-bit / complex k-quant ALU trap on older Apple GPUs:** On lower-TFLOP/s GPUs (M1 Pro, 4.78 TFLOP/s), unpacking complex k-quants can be slower than reading uniform 4-bit weights: `Groot-19B-A3B` ran faster on `Q4_0` (44.7–47.6 tok/s) than `Q2_K` (40.4) or `Q3_K_M` (34.9).
  - **MoE speculation can lose even at 80–90% acceptance:** On bandwidth-limited Apple GPUs (M1 Pro), `Groot-19B-A3B` MTP hit 79–91% draft acceptance yet decoded 9.5% slower (31.6 vs 34.9 tok/s) because verifying 2 tokens activates a wider union of routed experts; dense `Gemma 4 12B` gained +15.6% (18.0 → 20.8 tok/s) on the same chip.
  - **Greedy `temperature=0.0` loops on thinking models:** On `Gemma 4 26B-A4B`, greedy `T=0.0` caused circular 6,144-token reasoning loops (68.8 vs 90.6 at recommended `T=1.0, p=0.95, k=64`). Always verify recommended sampling and separate truncation failures from quality loss.
  - **Orphaned child workers & iCloud eviction:** Without Linux cgroups, killing only a parent launcher PID on timeout leaves server workers holding wired memory and corrupts subsequent runs — kill the entire process group (`kill -- -PGID`). Never store model weights under iCloud-synced `~/Documents` without a `.nosync` suffix or macOS will evict shards mid-campaign.
  - **Latency levers can break long-context recall silently:** `oMLX 0.8.4` `chunked_prefill: true` cut 2-client 56K TTFT from 18.80 s to 2.10 s while dropping 1/3 needles on the preempted prompt; never accept a scheduling lever without re-running concurrent needle recall.
  - **Engine version regressions:** `oMLX 0.8.4` regressed 320B SSD-offloaded `GLM-5.3-Flash` full-32K decode from 48.1 to 11.8 tok/s vs `0.8.0`. Pin engine builds and A/B upgrades against the prior version.
- **NVIDIA Ampere has no FP8 units;** INT4 (AWQ/GPTQ/EXL) wins when bandwidth-bound.
- **Hybrid GDN/SSM state dtype:** fp16 state produced `!!!` garbage on one SGLang XPU build, while another engine stored it in fp16 without issue. Verify output after changing the state dtype.
