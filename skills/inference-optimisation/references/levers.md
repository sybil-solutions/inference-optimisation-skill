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
  - **The best draft length depends on concurrency and context:**
    - RDNA4 (RX 9070 XT) / llama.cpp Vulkan, Qwen4-35B-A3B UD-IQ4_XS at 128K, c1: 43.34 (k=1), **47.40 (k=2)**, 45.41 (k=3), 40.77 (k=4), 34.86 (k=6) tok/s. Clean unimodal; the engine's default of 3 was 4% off the peak.
    - B70: k=4 won at c1, k=3 at c4, k=2 at c16 (+11%, because more streams fit).
    - B390 at 128K: 1 draft ran 29.6 tok/s vs 15.5 for 3 drafts, although 3 drafts won at short context.
    - Sweep the draft length per workload.
  - **Some MTP heads are weak beyond depth 1.** Ornith-1.5 accepted ~14% at depth 2, so its best was one draft. Measure acceptance per depth.
  - **MTP does not transfer between models, even on the same machine and engine.** RX 9070 XT / llama.cpp Vulkan build 13043: the same lever is **+48%** on Qwen4-35B-A3B (31.69 → 47.40) and **−16.6%** on Qwen3.8-Flash-Next (13.89 → 11.59), 3 interleaved reps each. Resident memory rose by exactly the draft's own weight (35.73 → 39.55 GiB) while disk traffic stayed flat, so it is overhead the model's acceptance rate does not repay, not thrashing. "Enable MTP" is not advice.
  - **On bandwidth-poor devices or hard prompts, speculation can lose:**
    - Apple M4: 6.35 → 3.25 tok/s with 3 MTP drafts.
    - llama.cpp MTP on hard prompts: 36.7 vs 45.4 without it.
  - **Verify must use decode-style attention.** Sending k-query verifies to the prefill kernel made step time grow 3.5 ms per 1K tokens of context (47 → 104 ms at 16K). Running each verify row as a decode query: SGLang B70 c1 went 75.7 (vLLM) → 82.6 tok/s.
  - **Keep sampling on the GPU.** A CPU sampler added about 3 ms per step: +10% c1 on B390 when moved to the GPU.
- **[G] Use fewer bytes per weight when bandwidth-bound.** Pick a quant format the hardware decodes natively. On an RTX 3090, AWQ-INT4 beat FP8 because Ampere has no FP8 units.
  - **But smaller is not automatically faster.** On RADV / RDNA4, Qwen4-35B-A3B UD-IQ3_S ran **8.6% slower** than UD-IQ4_XS (43.34 vs 47.40 tok/s) while being 2.2 GB smaller and having a *higher* bandwidth ceiling (71 vs 59 tok/s). i-quant dequantisation in the GEMV kernels costs more than the bytes it saves. A decode ceiling that assumes pure bandwidth-bound behaviour will mislead you here.
- **[G] Kernel thread counts and split-K tuned for one card are wrong for another.**
  - B70: 4096 → 1024 threads took code c1 from 48.5 to 56.9.
  - B390: 256 threads was a small win over defaults copied from a larger card.
- **[G] Under graphs, fusing small kernels rarely helps.** Three separate fusion attempts on B390 (fused GEMV, shared-expert fusion, fold attention) were correct and gave 0% gain. The time is inside the big kernels.
- **[G] KV cache dtype is a trade.**
  - FP8 KV halves memory, but halved attention throughput on one flash-attention kernel (39 vs 69–74 TFLOPS). Dequantizing blocks to fp16 with an LSE merge recovered it: 128K prefill 760 → 1,059 tok/s.
  - On a model with KV in only 16 of 64 layers, q8_0 KV went from 45.4 to 27.0 tok/s on llama.cpp.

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
- **[G] For top-k MoE, aggregate throughput scales far worse than the stream count.** Dense weights are read once per step for all streams, but the *union* of routed experts grows with N: at top-8 of 256, four streams can touch up to 32 experts per step. Qwen4-35B-A3B on RDNA4: c1 45.81 → **c4 aggregate 56.96 tok/s, only 1.24×** for four streams. The same card can be a strong single-user server and a weak multi-user one; say which in a recipe.

## Storage and the offload tier

- **[G] While the working set fits, the medium is irrelevant. Once the model streams, NVMe QD1 latency predicts decode and peak bandwidth does not.** RX 9070 XT / 62 GiB DDR5 / llama.cpp Vulkan build 13043, the same checkpoint byte-for-byte on an Intel Optane P4800X (Gen3 x4) and a WD SN850P (Gen4 NAND), caches dropped before each run, arms interleaved, 3 reps, host RAM capped with a cgroup limit.
  - Qwen3.8-Flash-Next UD-IQ1_S (66.4 GB), **48 GB cap — fits:** NAND 14.28 vs Optane 14.54 tok/s. 1.8% apart, inside one arm's own spread.
  - The same file, **24 GB cap — streams:** 2.70 vs **10.18 tok/s (3.8×)**, at 95.7 vs 437.1 MB/s of disk read while decoding.
  - GLM-5.3-Flash UD-IQ1_S (93 GB) at a 48 GB cap, where streaming is unavoidable: 1.00 vs **3.37 tok/s (3.4×)**. Optane was also far steadier: 3% run-to-run spread against the NAND drive's 23%, which shows up directly as jitter in an interactive session.
  - **The NAND drive wins every deep-queue microbenchmark on this machine and still loses the real workload by 4×:** seq 1M QD32 6.9 vs 2.4 GB/s, rand 4K QD32×4 804K vs 524K IOPS. On-demand tensor reading is latency-bound at **shallow** queue depth, the one regime where Optane leads — rand 4K QD1 33.0K vs 12.2K IOPS, p99 55.6 vs 187.4 µs.
  - So: **benchmark the access pattern, not the spec sheet.** If the engine issues a few dependent reads per token, QD1 latency is the number that predicts tok/s. Confounds, stated: different filesystems (ext4 vs btrfs) and different PCIe generations.
- **[G] "Bigger than RAM" does not mean "disk-bound".** Top-k routing keeps the hot expert set far smaller than the file. That 66.4 GB checkpoint served 14.3 tok/s with only ~35.7 GiB resident and 1–4 MB/s of disk traffic. Measure the resident working set before sizing an offload tier, and before concluding a model does not fit.
- Raw data for both of the above, with the configs, the fio protocol and the full experiment log: [khasinski/qwen4-rdna4-optane](https://github.com/khasinski/qwen4-rdna4-optane).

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
