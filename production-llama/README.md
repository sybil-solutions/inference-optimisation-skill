# production-llama

One OpenAI-compatible port serving both production models with lazy loading,
using the router mode built into the pinned llama.cpp engine (base c59af87).

- **qwen4** — the gemini-v4 production model (`m4q40 + dq2` Pure, multilang
  shortlist, MTP draft, `--spec-draft-n-max 7`). Always hot (`load-on-startup`).
  Serving configuration is byte-identical to the launchd service it replaced.
- **glimmer-1.5-30b** — Muse Glimmer 1.5 30B with the stock DFlash-2 draft
  (7 proposals). Lazy: zero memory until a request names it.

Deployed 2026-12-20 behind the same address and API key the single-model
qwen4 service used, so existing clients needed no change.

## Layout

```
production-llama/
├── router/
│   ├── llama-server      # NOT in git: gemini-v4 release binary (see .gitignore)
│   ├── router-server     # wrapper exporting the frozen Q4_* profile, then exec
│   ├── models.ini        # router catalog: per-model flags and lazy/hot policy
│   ├── draft.ids         # Qwen4 MTP shortlist (Q4_MTP_IDS target)
│   ├── litellm.yaml.example   # client-side LiteLLM fronting config
│   ├── manifest.json     # provenance of the release the binary was built from
│   └── source.patch      # the gemini-v4 patch applied to c59af87
├── config/llama-router.conf   # router flags: port, api key, models-max, margin
├── scripts/launch-llama-router.sh
├── scripts/probe.py            # streaming tok/s probe (TTFT + decode rate)
└── launchd/com.cmtz.llama-router.plist   # template with __REPO__/__HOME__
```

All paths inside the bundle are relative to the bundle root (`base_dir`,
computed by the launch script), so any checkout is deployable: install the
plist pointing at this tree, copy the release binary into `router/`, and go.
Model weights stay at their absolute paths outside the bundle (`~/models/…`,
`~/src/qwen4-throughput/glimmer/weights/…`).

## How it works

`llama-server` started with `--models-preset` (no `-m`) runs as a router. It
holds no GPU memory itself and spawns one child `llama-server` per loaded
model; children bind internal loopback ports and the router proxies by the
`"model"` field of each request.

- **Lazy load**: a request naming an unloaded model loads it first (~2 s warm
  page cache, up to ~18 s cold). `--models-max 2` allows both resident.
- **Eviction**: with `--models-memory-margin 6144` (MiB), an incoming model
  first unloads idle LRU models until it fits with 6 GiB left free. A model
  actively serving is never unloaded.
- **Environment**: children inherit the router's environment. `router-server`
  exports the gemini-v4 `Q4_*` profile — every one of those transforms is
  gated on `LLM_ARCH_QWEN4EXP`, so they apply to the qwen4 child and are
  provably inert for the Glimmer child (checked in `source.patch`).
- **Auth**: `--api-key-file` is enforced at the router; children strip it.
  Clients keep using the same key and port as before.

Memory envelope (measured at cutover): qwen4 23.2 GiB alone; 39.9 GiB with
both models resident — under the 55 GiB host guard.

## Client model ids

| Model | id to send as `"model"` |
|---|---|
| qwen4 (prod) | `/Users/cmtz/models/qwen4-m4pro/Qwen4-35B-A3B-M4Pro-Q4_0-engram_q5_0.gguf` |
| glimmer | `glimmer-1.5-30b` |

See `router/litellm.yaml.example` for a LiteLLM fronting config that exposes
them as `qwen4` and `glimmer`.

## Cutover results (2026-12-20)

Outage was ~8 s (warm page cache). Verified with streaming probes
(`scripts/probe.py`): qwen4 pooled 135 tok/s (135.8 / 103.3 / 161.8 per
request, TTFT 0.17–0.30 s; engine-side reference 154.2), glimmer 26 tok/s
client-side with Meta's recommended sampling (engine-side stock-DFlash-2
reference 34.96), both answered sanity checks correctly, and
`POST /models/unload` returned the host from 39.9 → 23.2 GiB instantly.
See `cutover-verification.png`.

## Operation

```sh
# Foreground / dry run
bash production-llama/scripts/launch-llama-router.sh --dry-run
bash production-llama/scripts/launch-llama-router.sh

# Router endpoints (auth as before)
curl -H "Authorization: Bearer $KEY" http://100.77.249.110:8080/models
curl -X POST -H "Authorization: Bearer $KEY" http://100.77.249.110:8080/models/load   -d '{"model":"glimmer-1.5-30b"}'
curl -X POST -H "Authorization: Bearer $KEY" http://100.77.249.110:8080/models/unload -d '{"model":"glimmer-1.5-30b"}'

# Edit router/models.ini, then hot-reload the catalog (running models unaffected)
curl -H "Authorization: Bearer $KEY" "http://100.77.249.110:8080/models?reload=1"
```

## Cutover and rollback

Install: replace the `com.cmtz.qwen4` agent with `com.cmtz.llama-router`
(filled-in `launchd/` template). Rollback is the reverse swap — the old
agent, bundle and config remain untouched as the anchor.

## Notes and caveats

- **LiteLLM health checks**: keep them on the modelless `/health` endpoint;
  a health check that names a model will load it.
- **Benchmark windows**: a lazy glimmer load is multi-GB disk + GPU work.
  Do not send glimmer traffic while a lab benchmark runs; the lab's flock
  does not gate the router. `--no-models-autoload` or `/models/unload`
  before a window.
- **Glimmer speed**: children run the release binary, so Glimmer serves with
  stock DFlash-2 (~35 tok/s engine-side, ~2.3× plain). The lab's fast kernels
  are a separate experimental build; merging them into serving needs lab
  validation first.
- **HF cache**: any models under `~/Library/Caches/llama.cpp` also appear in
  the router catalog and are loadable on request; the memory margin gates
  them.
- **Logs**: router logs to `~/Library/Logs/llama-router/`.
