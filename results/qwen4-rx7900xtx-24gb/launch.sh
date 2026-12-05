#!/bin/sh
# Reproduce the tuned Qwen4-35B-A3B profile on Strata (RX 7900 XTX, 24 GB, gfx1100).
# Requires: Strata Terminal 0.2.27+, a Qwen4-35B-A3B UD-Q4_K_XL trunk view + pack, PLE shard 2, MTP sidecar.
# Paths are placeholders: replace <home> and the model filenames with yours. The config's "vision" block
# points at the CPU `strata-vision` tower from the installed Terminal (<checkout>/build-vision/bin); drop or
# replace that block if you do not need image input — the speed numbers here never used it.
set -eu
STRATA=${STRATA:-strata}
PROFILE=${PROFILE:-qwen4-tuned}
$STRATA profile create "$PROFILE" --from-config "$(dirname "$0")/launch-config.json" || \
  $STRATA profile use-config "$PROFILE" --from-config "$(dirname "$0")/launch-config.json"
$STRATA runtime start --profile "$PROFILE" --wait 900
curl -s http://127.0.0.1:8081/health
