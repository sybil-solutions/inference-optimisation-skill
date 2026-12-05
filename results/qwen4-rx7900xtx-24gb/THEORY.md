# THEORY — ceilings and arithmetic

## Hardware
- RX 7900 XTX 24 GB (`gfx1100`): 25.75 GB nominal VRAM, 960 GB/s spec bandwidth (**not measured**: no
  `rocm-bandwidth-test`/clpeak on the host), ~122 TFLOPS FP16 spec.
- Measured during the run: 25.3 GB VRAM used, 28.3 GiB host RAM peak.

## Decode
- Active parameters per token ~3B; weight mix: gate/up IQ3_S (~3.44 bpw), down Q5_K (~5.5 bpw), dense
  Q8/BF16 → **~1.6–1.9 GB read per token** without speculation; with MTP `--spec 3` ~3–3.5 tokens per
  verified step → ~0.5 GB per emitted token.
- Naive bandwidth ceiling at 750 GB/s: ~1,400 tok/s. Small GEMV kernels on RDNA3 reach only ~10–25% of peak
  bandwidth, so the practical c1 ceiling is an **estimate of 150–250 tok/s**. Measured 136.5 → ~55–90% of it.
- The hill-climb confirmed the gap is kernel efficiency, not bandwidth: KV-format changes that reduce bytes
  (`k8v4`, `q4_0`) did **not** speed decode up (they cost 1.5%), and MTP depth was the only real decode lever.

## Prefill
- 2 × 3B active = 6 GFLOP/token (+attention at depth).
- The official engine reaches 4,201–4,772 tok/s at 28K–245K contexts; at 30 TFLOPS effective that is a
  plausible ~70–95% of a practical ceiling. Use 4.5–5k tok/s as the reference ceiling on this card.
- Our custom build reaches 3,485–3,776 tok/s → ~15–22% below the official engine; no config lever closed that
  gap (chunk sizes and env switches were neutral). The difference is the engine's kernel build, not a knob.

## KV
- int8: 10,560 B KV + 1,280 B indexer per token = **11.6 KiB/token** → 2.89 GiB at 256K, 11.6 GiB at 1M.
- k8v4: 9.44 KiB/token; q4_0: 7.04 KiB/token. Both decode slower here and the prefill path failed in the
  harness, so they were rejected regardless of the memory saving.
