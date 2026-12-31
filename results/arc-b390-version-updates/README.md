# Driver and engine updates on an Intel Arc B390

Core Ultra X7 358H, Arc B390 iGPU, 64 GB LPDDR5X, Fedora 45. Qwen4-35B-A3B, one user, `scripts/bench.py`: decode is the median of 6 prompts of 512 tokens, prefill is one cold prompt per run. On AC power, thinking off. The table gives the median of the runs; every run is in [`runs.jsonl`](runs.jsonl), with its group.

| Change | Runs (before / after) | Decode tok/s | Prefill 2.8K tok/s | Prefill 21.5K tok/s |
|---|---|---|---|---|
| Mesa 26.2.8 → 26.3.2 (llama.cpp Vulkan `845648f8a`) | 2 / 2 | 32.9 → 32.5 | 545 → 651 | 491 → 572 |
| compute-runtime 26.31 → 26.44 (OpenVINO Model Server `2027.0.0.6f8c07800`) | 1 / 5 | 36.5 → 38.5 | 1,095 → 1,266 | 1,299 → 1,393 |
| Same, with `ENABLE_MMAP=false` on both sides | 1 / 1 | 37.0 → 36.6 | 1,116 → 1,079 | 1,251 → 1,242 |
| llama.cpp `845648f8a` (2026-12-06) → `ca717f305` (2026-12-21), Vulkan, Mesa 26.3.2 | 2 / 2 | 31.3 → 33.0 | 646 → 418 | 567 → 398 |

- llama.cpp: `unsloth/Qwen4-35B-A3B-GGUF@85a51187d937d87d799be9a10fa30732ee31432c`, UD-Q4_K_XL, 2 MTP drafts.
- Model Server: `OpenVINO/Qwen4-35B-A3B-int4-ov@229407d7251ede6aee358a1bc2930b81673905eb`, 1 MTP draft, image `openvino/model_server@sha256:c2ef0467b8267fcc779d07502c0e35952fffaa0a93f6ef69b48178a106fb97a8` (weekly).
- In `runs.jsonl`, `prefill_4096` and `prefill_32768` are nominal sizes; the real token counts are next to them.
- The Mesa runs are 5 days apart, with the same binary and flags. Two more 26.3.2 runs are in the file but not in the table, because another job was using the CPU: decode 30.4 and 31.2, prefill 612 and 599, then 560 and 422. The other two comparisons were each run on a single day, but not strictly as control, candidate, control.
- The compute-runtime result is inconclusive: the first pair shows a gain, the second does not, and each has a single run on the old version. The new image is this image with three packages updated: compute-runtime 26.44.40734.8, IGC 2.43.9 and gmmlib 22.10.2.
- The cause of the llama.cpp prefill drop was not looked for.
