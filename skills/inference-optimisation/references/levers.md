# Levers, by area, with measured evidence

Each lever is tagged:

- **[G]**: general.
- **[S: stack]**: seen on one stack; check whether it applies to yours.

The numbers come from real hill-climbs (see the README's results). Use them as priors, not promises.

## Startup and TTFT

- **[G] Persist every JIT, compile and autotune cache across restarts:** the SYCL/NEO/Triton/Inductor caches, the DeepGEMM cache and `~/.cache`.
  - Arc B390 / SGLang: 113 s → 43 s.
  - 4× RTX PRO 6000 / vLLM: about 22 min → 7 min on later starts.
- **[S: vLLM] mmap weight loading ran at about 60 MB/s on some filesystems:** 26 min for 27 GB. `--safetensors-load-strategy eager` brought it down to seconds.
- **[G] Use one compile worker** (`TORCHINDUCTOR_COMPILE_THREADS=1`) on memory-tight machines. Compile workers held about 6 GiB of transient memory.
- **[G] TTFT for short prompts is mostly scheduling and one forward pass.** Look at tokenizer, chat-template and sampler overheads before kernels.

## Decode

- **[G] Decode graphs (CUDA/XPU graph capture) are the first lever.**
  - Arc Pro B70: 14.4 → 28.4 tok/s.
  - SGLang XPU: 16 → 32 tok/s.
  - vLLM INT4: 11 → 27 tok/s.
- **[G] Speculative decoding, measured per step.**
  - **Prune the draft LM head's vocabulary** to the most-used blocks. The target still verifies against the full vocabulary, so output is unchanged.
    - B70 / vLLM: c1 37.9 → 48.2 (+27%), with 512 of 1,940 blocks (98.6% coverage).
    - B390 / SGLang: +14%, with 256 blocks.
    - [S: llama.cpp HIP, gfx1030] The rule held with a DFlash2 drafter on Inkling 2 Mini: 45,000 of 201,024 head rows, +2.3% greedy and +2.4% T0.8 panel, 2 interleaved reps, target output identical. The gain is small here because the draft head was small against the step (0.67 ms of a 20 to 24 ms step). Expect the gain to scale with the draft head's share of step time. [Data](https://github.com/andyguzmaneth/inkling-rx6800-hillclimb/blob/main/results/speculative.md).
  - **The best draft length depends on concurrency and context:**
    - B70: k=4 won at c1, k=3 at c4, k=2 at c16 (+11%, because more streams fit).
    - B390 at 128K: 1 draft ran 29.6 tok/s vs 15.5 for 3 drafts, although 3 drafts won at short context.
    - Sweep the draft length per workload.
    - [S: llama.cpp HIP, gfx1030] Held for a DFlash2 drafter: n_max 3 won at every stage, from stock clock to the final build. n_max 4 to 7 dropped prose and Spanish prompts to 46 to 51 tok/s, below the 55 tok/s no-draft control. n_max 3 never fell below it.
  - [S: llama.cpp HIP, gfx1030] **Probabilistic draft acceptance at T > 0** (`--spec-draft-sampling probabilistic`) raised the T0.8 chat panel by 7.0% (D/P/D/P/D: 115.3 / 123.3 / 115.3 / 123.5 / 115.2). Greedy did not change. It changes the sampled text, so treat it as a sampling change and gate it. It keeps the target distribution in theory, but we checked that by code reading only, and a pre-registered 3-seed gate rule failed on GSM by 0.33 problems. [Data](https://github.com/andyguzmaneth/inkling-rx6800-hillclimb/blob/main/results/speculative.md).
  - [S: llama.cpp HIP, gfx1030] **Check the draft model's compute buffer.** A DFlash2 drafter (it has an encoder) reserved logits for min(ubatch, 2048) rows at 1.53 MiB per row: 1,213 MiB at the target's ubatch of 768. `--spec-draft-n-ubatch 128` cut it by 1,011 MiB with identical output and no measured speed change (prefill 4K to 60K and decode within 0.5%). That freed the room to go from 32K to 64K context with f16 KV. [Data](https://github.com/andyguzmaneth/inkling-rx6800-hillclimb/blob/main/results/speculative.md).
  - **Some MTP heads are weak beyond depth 1.** Ornith-1.5 accepted ~14% at depth 2, so its best was one draft. Measure acceptance per depth.
  - **On bandwidth-poor devices or hard prompts, speculation can lose:**
    - Apple M4: 6.35 → 3.25 tok/s with 3 MTP drafts.
    - llama.cpp MTP on hard prompts: 36.7 vs 45.4 without it.
  - **Verify must use decode-style attention.** Sending k-query verifies to the prefill kernel made step time grow 3.5 ms per 1K tokens of context (47 → 104 ms at 16K). Running each verify row as a decode query: SGLang B70 c1 went 75.7 (vLLM) → 82.6 tok/s.
  - **Keep sampling on the GPU.** A CPU sampler added about 3 ms per step: +10% c1 on B390 when moved to the GPU.
    - [S: llama.cpp HIP, gfx1030] Exception, when the host sampler is already cheap: measure the host sampler cost per step first. With a fast exact host top-k, host sampling took about 160 us per step. A device top-64 kernel cut that to 5 to 10 us, but the kernel cost 0.188 ms per verify graph. Result, interleaved R/C/C/R: panel with drafter -0.14 to -0.23%, no-drafter decode at 64K -8.6% (cause of the larger loss not diagnosed). Output identical. How to tell: compare the host sampler's time per step with the added kernel time before you move it. [Data](https://github.com/andyguzmaneth/inkling-rx6800-hillclimb/blob/main/results/gpu-sampling.md).
- **[G] Use fewer bytes per weight when bandwidth-bound.** Pick a quant format the hardware decodes natively. On an RTX 3090, AWQ-INT4 beat FP8 because Ampere has no FP8 units.
- **[G] Kernel thread counts and split-K tuned for one card are wrong for another.**
  - B70: 4096 → 1024 threads took code c1 from 48.5 to 56.9.
  - B390: 256 threads was a small win over defaults copied from a larger card.
- **[G] Under graphs, fusing small kernels rarely helps.** Three separate fusion attempts on B390 (fused GEMV, shared-expert fusion, fold attention) were correct and gave 0% gain. The time is inside the big kernels.
  - [S: llama.cpp HIP, gfx1030] Exception, when decode is dispatch-bound: fusion was the main lever. Inkling 2 Mini (looped MoE, 48 layer visits per token) on an RX 6800 under HIP graphs, sclk fixed at 2000 MHz: no-drafter decode 51.5 → 94.6 tok/s over five integration rounds, mostly from fusions that removed launches (2,587 → 859 per decode graph). The rest came from mat-vec kernel and host-path work. Each accepted fusion was output-identical and gave +0.2 to +7.2%. The baseline ran at about 10 to 12% of the bandwidth ceiling.
  - How to tell: count kernels per token and multiply by the per-launch gap, then compare with the step time. Here the gap between dependent kernels in a HIP graph was 2.6 us (device timestamps), and each removed launch was worth 2.9 to 4.0 us in practice. Mid-run that was about 1,670 launches x 2.8 us = 4.7 ms of a 16 ms token. After the fusions it was 859 x 2.6 us = 2.2 ms of 10.6 ms. A second sign: decode tok/s moved almost linearly with shader clock (2344 / 2000 / 1700 / 1500 MHz: 55.4 / 51.5 / 47.7 / 44.5), while the bandwidth floor was about 4 ms of a 19.4 ms token. If the launch-gap share is small, the rule above applies. [Data](https://github.com/andyguzmaneth/inkling-rx6800-hillclimb/blob/main/results/stages.md).
- **[G] KV cache dtype is a trade.**
  - FP8 KV halves memory, but halved attention throughput on one flash-attention kernel (39 vs 69–74 TFLOPS). Dequantizing blocks to fp16 with an LSE merge recovered it: 128K prefill 760 → 1,059 tok/s.
  - On a model with KV in only 16 of 64 layers, q8_0 KV went from 45.4 to 27.0 tok/s on llama.cpp.
    - [S: llama.cpp HIP, gfx1030] On a model with full-context KV in 4 of 24 layers (the rest sliding-window), the slowdown came from the attention kernels, not from the dtype. q8_0 on the global layers only: no-drafter decode at fill -16% at 30K and -24% at 60K, and +450 MiB of compute buffer at 112K. The 4-token verify kernel converted the whole quantized KV to f16 on every step (that is the extra buffer). The 1-token kernel read the 34-byte q8_0 blocks with 2-byte loads. A flash-attention kernel that reads q8_0 blocks directly (no conversion, no extra buffer): +7.2% at 60K without the drafter, +14.2% with it, -3% at 2K, -688 MiB VRAM at 64K. One sample per cell so far. It is lossy (top-1 logprob diff up to 0.30 on a 30K prompt, text differs from token 4 on one wiki prompt) and not yet gated. [Data](https://github.com/andyguzmaneth/inkling-rx6800-hillclimb/blob/main/results/kv-q8-fa.md).

## Concurrency and memory

- **[G] For hybrid SSM/GDN/Mamba models, state slots and page size cap concurrency, not KV tokens.**
  - SGLang refused to schedule more than 1 request until `--max-mamba-cache-size` was raised.
  - Keeping vLLM's exact 1,600-token block instead of rounding to 2,048 raised c16 from 10 to 14 streams, +17% aggregate.
- **[G] Size the KV pool to N × context deliberately, and prove it with a concurrent full-length soak.** B390: 264K → 1.05M tokens (4 × 256K); the soak found 4/4 needles at a 36.8 GiB peak.
- **[G] Enable prefix caching explicitly** and confirm `cached_tokens` > 0. Some engines disable it silently for hybrid models.
  - 66K-token turn-2 TTFT: 36 s → 0.45 s.
  - 32K-token turn-2 TTFT: 29 s → 0.95 s.
- **[G] Memory outside the framework allocator causes OOMs.** Examples: a library scratchpad, a new primitive per shape, allocator fragmentation. Route scratchpads through the allocator, pad shapes to a few buckets, and use `expandable_segments:True`.
- **[G] Leave headroom.** Over-allocating device memory on Arc livelocked the machine; keep ≥1.5 GB free. vLLM on unified memory checks `gpu_memory_utilization` against free *host* RAM.

## Prefill

- **[G] Chunk size trades prefill throughput against decode stalls for other users.**
  - B70: 8,192 → 2,048 cut the worst stall from 7.1 s to 1.95 s for −4% decode; 4,096 was the compromise.
  - B390: 1,024 → 4,096 combined with INT8 GEMMs was +50% at 32K.
- **[G] Swap in a faster attention library before writing one.**
  - oneDNN fused SDPA: +7–18% over FA2 at 4K–254K.
  - A hand-written flash attention reached only 48 vs 61 TFLOPS.
- **[G] Int8/fp8 prefill GEMMs, a labelled lossy trade.** In a Hadamard-rotated domain, per-row scales suffice. All linears ran 1.89× faster with NLL +0.17% and top-1 agreement 97.2%; decode stayed bit-exact. Prefill is often compute bound, so this pays.
- **[G] Grouped MoE GEMMs: avoid padding cliffs and reuse decoded weights.**
  - Intermediate block sizes for M = 17–48 rows: −5%.
  - A 64-row M-block, which halves weight decode per row: +7% end-to-end prefill on B390, bit-exact.
  - An NT=2 tile fix: +22% at c16 on B70.
- **[G] Profile by stage first.** In one 32K prefill, GEMMs were 40% and already at the int8 ceiling, so further GEMM work was pointless.

## Kernel work (after config levers plateau)

- Write a bit-exact or tight-tolerance test against the old kernel at every row count M you serve.
  - A "−4%" kernel once produced wrong outputs that a two-path test missed.
  - A 4-level lossless check: weights bit-identical → each layer vs fp64 → graph vs eager → model KL.
- Read the ISA. On B70, stride-3 register regions turned into per-element moves; making them planar took the LM head from 4.05 to 1.72 ms.
- Check memory-model fences on new GPU generations. Split-K partial stores on Xe3 needed L1-uncached stores plus a cache-clean fence. Without them, results were silently wrong at some M.
- Measured and rejected on Intel Xe (try with care elsewhere):
  - fused single-kernel linear (serialized tail);
  - software pipelining or prefetch (register spills, M=16 39 → 86 ms);
  - lookup-table codebooks (4× slower than ALU decode);
  - LSC prefetch (noise);
  - async scheduling (0%).
