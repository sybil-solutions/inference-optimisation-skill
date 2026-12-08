# Measurement methodology

Most "wins" and "regressions" in inference tuning are measurement errors. In every case below, a check like this changed a conclusion.

## Counting

- **Count tokens with the tokenizer or the server's usage stats, not streamed chunks.** With speculative decoding, engines emit several tokens per SSE chunk; counting chunks under-reported MTP decode. Use `stream_options: {include_usage: true}` or `continuous_usage_stats`, or re-tokenize the output.
- **Size prompts with the real tokenizer.** "Random word" documents were ~3.5 tokens per word, not ~1.3–1.9, so nominal "32K/128K" cells were really 58K/232K.
- **Build prompts before the clock starts.** Make them unique per run, with a random prefix, so prefix caching cannot hit, unless you are measuring cache hits deliberately.
- **Decode tok/s:** completion tokens after the first token ÷ time since the first token.
- **Prefill tok/s:** prompt tokens ÷ TTFT on a cold, unique prompt. Report cold and warm (cache-hit) separately; never publish a cache-hit prefill as prefill.
- **Concurrent throughput (cN):** total completion tokens across N streams ÷ wall time from first start to last finish. Per-stream sums overstate it when streams don't overlap. Verify the server actually ran N at once (`max_running`, state slots).

## Noise

- Expect ±5–10% run-to-run. Sources include:
  - thermals and clocks;
    - [S: llama.cpp HIP, gfx1030] Log board power and mean clock per job. With the shader clock capped at 2000 MHz and a 186 W board cap, per-job logs showed a mean clock of 1969 to 1985 MHz and peaks of 160 to 168 W. So every job ran at the same clock and none hit the power cap. [Data](https://github.com/andyguzmaneth/inkling-rx6800-hillclimb/blob/main/results/power.md).
  - power source (a laptop on battery or a balanced profile ran 8–10% slower);
  - background CPU load (a laptop RTX 4080 went 107 → 75 tok/s under light CPU load);
    - [S: llama.cpp HIP, gfx1030] It also hits a desktop GPU when the server is partly host-bound (sampling, graph launch, drafter glue). An unrelated CPU job at load average 15 to 18 on 16 vCPUs took a chat panel from 129.8 to 109.5 tok/s and moved the same binary up to 2x between reps (76.9 vs 39.7 tok/s). We voided that batch. After that the GPU queue logged the load average at the start and end of every job, and a speed job with load >= 4 was void and rerun. [Data](https://github.com/andyguzmaneth/inkling-rx6800-hillclimb/blob/main/results/methodology-traps.md).
  - prompt content, because acceptance depends on text type.
- Take ≥6 decode samples and use the median. Use a fixed, seeded prompt panel; random prompts moved acceptance from 2.4 to 3.7 and made c1 comparisons pure noise.
- **Interleave runs:** control, candidate, control. Compare a candidate only with its neighbours. Drift over an hour can exceed the effect you are measuring: the same config measured 53.8 and then 49.5 an hour apart.
- **When comparing engines,** run them on the same card on the same day, back to back. Accept "B is faster" only if a bootstrap 95% CI of median(B)/median(A) is above 1.0.
- Discard cold first runs and the first boot after a JIT cache miss (36 vs 90 tok/s on one vLLM boot).
- Microbenchmarks need interleaved min-of-N timing; clock ramp-up made one kernel look 2.5× slower than it was.

## Speculative decoding specifics

- Judge per-step time (ms per verify step) and accepted length separately. tok/s = a ÷ step_time.
- Higher acceptance can be slower: a 7-token draft accepted 3.26 vs MTP's 2.85, yet ran 11–14% slower.
- Acceptance counters may only update on request completion, so a short window sees a biased sample. Probe whole requests.
- Acceptance depends on content and temperature. Code and greedy decoding draft far better than sampled prose. Report the panel, temperature and thinking mode with every number.
  - [S: llama.cpp HIP, gfx1030] Repetitive benchmark prompts inflate speculative decode. Same server and args, greedy: one sentence repeated 48 times gave 186.8 tok/s, the 6-prompt chat panel 129.8, and 60K tokens of real source code 100.7 (that one is also slower from context depth). Do not compare a repeated-sentence number with a chat or code number. [Data](https://github.com/andyguzmaneth/inkling-rx6800-hillclimb/blob/main/results/methodology-traps.md).
- A greedy equivalence check (spec on vs off) can diverge because of numerics: different kernels for M=1 vs M=k rows. Compare logits at the divergence point before calling it a bug. A top-2 tie of 0.016 nats is not a bug.

## Long context

- A fixed decode window can end inside a long prefill. Use a dedicated long-context run: a cold request, then a warm same-document request.
- Retrieval needles (3 random codes at different depths, answered exactly) prove the whole context works. Speed alone doesn't.
- [S: llama.cpp HIP, gfx1030] **Equivalence checks need at least one prompt longer than one ubatch.** Changes to `-ub`/`-b` passed every short check (text, top-5 logprobs, 9 prompts of 122 to 363 tokens), because those prompts fit in one ubatch. On a 30K-token prompt both candidates differed from the control (first different token at 41 and 92), while the control against itself was identical. [Data](https://github.com/andyguzmaneth/inkling-rx6800-hillclimb/blob/main/results/prefill-sweep.md).
- [S: llama.cpp HIP, gfx1030] **Profile decode per op at depth before you pick a long-context lever.** On a model with 4 global-attention layers (8 visits per token), the global flash attention was 97 to 99% of the slowdown from 2K to 60K. Kernel ms per decode graph: 16.41 / 18.63 / 20.87 at 2K / 30K / 60K, global attention 0.40 / 2.57 / 4.75. Sliding-window attention, MoE and dense layers were flat. That pointed at KV bytes per global visit, not at the rest of the model. [Data](https://github.com/andyguzmaneth/inkling-rx6800-hillclimb/blob/main/results/depth-profile.md).

## Output sanity

- Flag looping output (repeated shingles), failed requests, an idle GPU (<60% busy in the window), prefill inside the decode window, and KV-bound admission. A 117 tok/s "record" was a model emitting a numbered list in a loop.

## Memory

- On unified memory (Apple, Intel/AMD iGPU, GB10/Spark-class), GPU allocations bypass cgroup accounting. A MemAvailable delta showed 14 GiB where the real footprint was 29.4 GiB.
- Sum driver residency (Linux DRM: `drm-resident-*` in `/proc/<pid>/fdinfo`, deduplicated by `drm-client-id`) plus cgroup `anon`.
- Track the peak with a ~1–5 s sampler, and kill the run at the cap.

## Profiling

- Profile with graphs off to get a per-kernel breakdown, but remember that graphs change launch overhead. Time the graph replay itself for the real step time.
  - [S: llama.cpp HIP, gfx1030] Size host gaps without a tracer. bpftrace uprobes on the HIP runtime showed a 40 to 54 ms stall at every graph re-capture, estimated at +2.2% panel. Client-side stream timestamps and in-process timers showed 6 to 8 ms (about 7x less). The fix was built and gave 0. Use the tracer for call counts and order, not for durations. [Data](https://github.com/andyguzmaneth/inkling-rx6800-hillclimb/blob/main/results/methodology-traps.md).
- Profile prefill by stage (GEMM, attention, MoE, linear attention, norms/Hadamards) before picking the next lever.
- Debug builds that remove work (e.g. skipping dequantization) change code generation, so they are not valid lower bounds.
- Read the ISA or assembly when a kernel is "at the limit". Register-region moves, spills and serialized tails hide there.
