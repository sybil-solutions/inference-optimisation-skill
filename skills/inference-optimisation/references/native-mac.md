# Native Mac recipes and the GitOps stub

Use installed native engines on a Mac. Pin and record their versions, your model revision,
and the Metal device inventory before comparing runs. These are starting configurations,
not validated performance results. No containers or privilege escalation are needed.

## llama.cpp with Metal

Install a Metal-enabled `llama-server` on your trusted `PATH`. The upstream
[server reference](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
describes the native flags. Copy `examples/config-llamacpp-mac.json` into the experiment's
`configs/` directory and set the absolute GGUF path. The example uses two slots sharing
an 8192-token context budget; verify actual per-slot capacity with your pinned version.
Use `python3 scripts/bench.py run configs/llamacpp.json` from a skill copy, or pass the
absolute path to `bench.py` from another experiment directory.

## MLX-LM

Install a pinned `mlx-lm` package in your chosen environment and activate it so that
`mlx_lm.server` is on `PATH`. See the upstream
[MLX server reference](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/SERVER.md).
Copy `examples/config-mlx-mac.json`, set both model paths to your downloaded MLX model,
and run it with the same harness. Start at concurrency 1; only increase it after proving
that your pinned server can execute concurrent requests and report streamed usage.

## Shared setup

- Set `memory.cap_gib` for your machine; the example's 24 GiB is a placeholder, not
  a safe default for every Mac. The whole-system probe includes other apps. Leave
  headroom for macOS and consult the Metal recommended working set when available.
- The harness launches the foreground server asynchronously, waits for `/v1/models`,
  and stops its own child process after the run. Avoid other clients during a run.
- Server output is suppressed to prevent credential echoes. Diagnose engine startup
  separately without credentials; the harness reports a health timeout on startup failure.
- `BENCH_API_KEY` configures client authentication only. Configure matching server-side
  authentication separately using that engine's supported secret mechanism. Do not add
  a token to a JSON command. For engines without auth support, leave the key unset and
  keep the example's loopback binding.
- `nohup bash scripts/queue.sh ctl cand ctl > queue.log 2>&1 < /dev/null &` detaches the
  queue on macOS and Linux. Run from your experiment directory with the appropriate
  script path. Queue locks are local to one host, not a distributed GPU lock.

## Kubernetes: Argo CD only

`examples/kubernetes/` contains Kubernetes JSON manifests (Deployment and ClusterIP
Service). `examples/argocd-application.json` is a separate Argo CD Application stub.
These are review material for an approved GitOps repository, not native Mac GPU recipes.
They do not expose a public endpoint or grant benchmark subprocess access to a cluster.

The Deployment deliberately has **zero replicas**, an unusable placeholder image digest,
and a placeholder weights PVC. The Application has **no automated sync policy**, and its
repository, project and revision require replacement. Do not enable autosync on a parent
Application while reviewing these stubs. Adapt image, resources, node/accelerator settings,
weights, authentication and namespace policy for the real Linux cluster in reviewed Git.
Have Argo CD reconcile only an explicitly approved, pinned revision; choose replicas and
sync manually through the existing Argo CD workflow after approval. Do not deploy directly
from the benchmark harness. Existing cluster endpoints can use `config-existing-server.json`
once an operator has made them reachable; omit launch/stop commands.
