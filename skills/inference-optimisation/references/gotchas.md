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
- **A background disk writer costs about 18% of decode when weights are mmapped.** Interleaved controls drifted 31.69 → 25.96 → 25.80 tok/s the moment an unrelated 160 GB download started, and the two later ones agree within 0.6%, so it was not noise: page-cache pressure evicts mmapped weight pages. Eager loading is immune. Void the batch and rerun on a quiet host.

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

- Quantized KV (q8_0) can be much slower on models with few KV layers. The penalty tracks the KV-layer fraction, not the dtype: on Qwen4-35B-A3B, which has KV in every layer, `q8_0` KV was part of the best 128K config and dropping to `q4_0` was −3.1% — the VRAM it freed bought three more expert layers, which only got back to parity.
- **`-dev` has to be explicit when a second Vulkan device enumerates.** On a desktop with a discrete AMD card and an Intel iGPU, RADV and ANV both appear, and the iGPU silently takes layers. Pass `-dev Vulkan0` and check which device the log reports.
- **Vision needs `--mmproj`,** a separate file in the same weights repository that is easy to miss. Without it the server loads and answers text normally, so the gap only shows up when an image is sent.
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
- **Apple silicon:** bandwidth-poor chips (base M-series) lose with deep speculation. The GPU wired-memory limit (`iogpu.wired_limit_mb`) caps usable memory.
- **NVIDIA Ampere has no FP8 units;** INT4 (AWQ/GPTQ/EXL) wins when bandwidth-bound.
- **AMD RDNA4 (gfx1201) on RADV / Mesa 26.3.1:** i-quant formats decode slower than k-quants in the GEMV path (IQ3_S was 8.6% slower than the *larger* IQ4_XS), so pick k-quants first. Host ROCm is not needed for the llama.cpp Vulkan backend, which matters on immutable distributions where layering packages is unwelcome.
- **`nvme format --lbaf` on an Intel Optane P4800X (firmware E2010650) does not change the sector format, and takes the drive offline.** The firmware advertises 4096 B as "Relative Performance: Best" and 512 B as "Good", so switching looks worthwhile. First attempt: EIO after the kernel's 60 s admin timeout. With `nvme_core.admin_timeout=1200` it ran 10m42s and exited 0 — and then the namespace reported 0 B, the controller stopped answering admin commands, and the kernel logged `Disabling device after reset failure: -4`. Recovered with a PCIe hot-remove plus bus rescan (`/sys/bus/pci/devices/<bdf>/remove`, then `/sys/bus/pci/rescan`). The drive was healthy afterwards with 0 media errors — and the sector format was unchanged. Benchmark at the format you have.
- **Hybrid GDN/SSM state dtype:** fp16 state produced `!!!` garbage on one SGLang XPU build, while another engine stored it in fp16 without issue. Verify output after changing the state dtype.
