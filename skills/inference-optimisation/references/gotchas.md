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

## Gufo / ROCm (AMD Strix Halo / RDNA 3.5 `gfx1151`)

- **File-level `-mwavefrontsize64` silently breaks wave32 kernels.** Putting wave32 kernels in a `.hip.cpp` compiled with `-mwavefrontsize64` compiled them as `wf=64` with 32 dead lanes (`vgpr=116`) and zero speedup. Moving them to a separate translation unit without `-mwavefrontsize64` recovered +8.2% on `moe_gu` (`max_err = 0`).
- **Uncached GPU grammar masking can be slower than CPU masking.** Falling back to per-step trie evaluation spiked candidate-prep latency from 0.5 to 10.5 ms/round and regressed constrained agent decode by 19% until backed by a 512-entry bitmask LRU cache.
- **Over-pruning the draft LM head backfires when fallback hits the full head.** Shrinking a 98K `Q4_K` draft vocab to 49K or 32K dropped small-head hit rate from 48/48 to 19/48, falling back to the 248K `Q8_0` head (`mtp_heads` 9.6 → 22.1 ms) and slowing decode across C1 and C3.
- **Gate low-LDS WMMA decode kernels by K-chunk width.** Packed-K16 `Q8_0` WMMA sped up short-K projections 1.44–1.58× (`hc_up`, `shexp_down`) but regressed `lm_head` (`K=2560`) by 0.895× (3.2 → 3.6 ms) until gated to `chunk <= 24`.
- **Measure real copy bandwidth and empirical MoE expert reuse on UMA.** Spec sheet bandwidth (256 GB/s) overstates `hipMemcpyDeviceToDevice` copy BW on Strix Halo (214.6 GB/s), though hand-written CU-mode + `slc` + 6-deep rolling ASM reads (`bw_read_cu_deep`) reach 236.0 GB/s (92.2% of pin BW). Meanwhile speculative batches reuse experts heavily (`69.8/512` unique vs `116/512` i.i.d.), so an i.i.d. ceiling model understates what C1 can reach.
- **Track unified-memory footprint via host-PID `drm-resident-gtt/vram` + `VmRSS`** (`/proc/<pid>/fdinfo`); container cgroup memory misses GPU GTT residency.
- **Never place `asm volatile` materialization barriers inside unrolled inner load loops.** Adding `asm volatile("" : "+v"(v))` inside an unrolled 8-row `Q5_1` MoE `down` loop blocked LLVM's MachineScheduler from overlapping `global_load_b64` across rows and cost −8.1% on C1 greedy decode (`52.61 → 48.68 tok/s`); removing it kept 3/3 bit-exact SHA parity (`MAX_ERR = 0` on silicon).
- **Custom dense `Linear` hooks (`format_state != nullptr`) disable `gufo`'s fused residual+quantize epilogue.** Intercepting `ssm_out`/`attn_out` (either zero-copy Q8_0 or Q4_K copies) regressed C1/C3 by −8.9% to −12.7% on `gufo 0.38.1`; keeping `GUFO_SQ4K_DENSE=none` with lossless MoE kernel upgrades beat dense interception on both throughput and exact parity.
- **Don't split an already-sorted adjacent-wave MoE `down` kernel into extra launches/barriers.** When `quantize_q8_1_by_expert` sorts slots so duplicate experts land in adjacent waves of one WG (sharing L0 with 0 barriers), splitting `down` into 3 launches + LDS staging regressed decode by −9.8% (`+15 ms/rd`), whereas upgrading the single-launch `Q5_1` kernel in-place cut full-C3 `ms/round` by −9–14%.
- **On `gfx1151`, fine-grained HW WG scheduling beats persistent grids, and `-mcumode` is not a blanket win.** Persistent grids (`80/160/320` WGs) trailed hardware WG scheduling (`1024–2048` WGs) by 7–15% on cold-MALL Q4_0 GEMV; compiling a mixed 48-kernel MoE translation unit with `-mcumode` regressed C1 by −8.8% because WGP-shaped kernels lost cross-CU LDS/occupancy balance.
- **Separate async disk-cache eviction noise and `T=0.6` MTP acceptance variance from kernel speed.** On `gufo` with disk prefix caching enabled, 140–724 MB background checkpoint evictions can transiently dip single requests by 10–15%; always check server `ms/round` (`(duration_ms - ttft_ms) / draft_rounds`) and pair `bench.py` with a deterministic `T=0.0` greedy parity/speed probe.

## Hardware

- **Intel Xe (Arc), PyTorch XPU:**
  - `torch.topk` segfaulted on wide inputs (above about 2–8K). Use staged top-k or Gumbel-max with `multinomial`.
  - Split-K partial stores need uncached stores plus a clean fence on Xe3.
  - `UR_RESULT_ERROR_OUT_OF_RESOURCES` means too-large or piecewise graphs.
- **Intel integrated GPUs and other unified-memory devices:** GPU memory is invisible to cgroups; see `methodology.md`. Battery and power profiles move results 8–10%.
- **Apple silicon:** bandwidth-poor chips (base M-series) lose with deep speculation. The GPU wired-memory limit (`iogpu.wired_limit_mb`) caps usable memory.
- **NVIDIA Ampere has no FP8 units;** INT4 (AWQ/GPTQ/EXL) wins when bandwidth-bound.
- **Hybrid GDN/SSM state dtype:** fp16 state produced `!!!` garbage on one SGLang XPU build, while another engine stored it in fp16 without issue. Verify output after changing the state dtype.
