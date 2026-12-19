#!/usr/bin/env bash
# Serialized GPU queue: runs bench.py on each config in order, one GPU job at a time across all callers.
#   queue.sh ctl-a cand ctl-b            # interleave controls around each candidate
#   BENCH_FLAGS="--long 131072" queue.sh cand
# Detach long queues so they survive agent/terminal restarts:
#   setsid nohup bash queue.sh ctl-a cand ctl-b > queue.log 2>&1 < /dev/null & disown
# Self-hosted / shared-GPU mode (when the agent runs against the same GPU it tunes):
#   QUEUE_STOP_HOST_CMD="systemctl --user stop llm" \
#   QUEUE_RESTORE_HOST_CMD="systemctl --user start llm" \
#   QUEUE_RESTORE_HEALTH_URL="http://127.0.0.1:8000/v1/models" \
#   queue.sh ctl-a cand ctl-b
# Optional env vars:
#   QUEUE_LOCK, QUEUE_LOCK_MODE (auto|flock|mkdir), QUEUE_RESTORE_TIMEOUT_S (default 180), BENCH, BENCH_FLAGS.
# Run from your experiment directory (the one holding configs/ and ledger.jsonl).
set -uo pipefail

LOCK=${QUEUE_LOCK:-/tmp/inference-hillclimb.lock}
LOCK_MODE=${QUEUE_LOCK_MODE:-auto}
OWNER_FILE=""
LOCK_DIR=""
USE_MKDIR=0
RESTORE_NEEDED=0
CLEANED=0
QUEUE_RC=0
CONFIGS="$*"

check_health() {
  local url=$1 timeout=${2:-180} deadline
  deadline=$(( $(date +%s) + timeout ))
  while [ "$(date +%s)" -le "$deadline" ]; do
    if command -v curl >/dev/null 2>&1; then
      curl -sf --max-time 5 "$url" >/dev/null 2>&1 && return 0
    else
      python3 -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5).read()" "$url" >/dev/null 2>&1 && return 0
    fi
    sleep 1
  done
  return 1
}

acquire_lock() {
  if [ "$LOCK_MODE" = "mkdir" ] || { [ "$LOCK_MODE" = "auto" ] && ! command -v flock >/dev/null 2>&1; }; then
    USE_MKDIR=1
    LOCK_DIR="${LOCK}.d"
    OWNER_FILE="${LOCK_DIR}/owner"
    while ! mkdir "$LOCK_DIR" 2>/dev/null; do
      if [ -r "$OWNER_FILE" ]; then
        local owner_pid
        owner_pid=$(awk -F= '/^pid=/{print $2}' "$OWNER_FILE" 2>/dev/null || true)
        if [ -n "$owner_pid" ] && ! kill -0 "$owner_pid" 2>/dev/null; then
          rm -rf "$LOCK_DIR" 2>/dev/null || true
          continue
        fi
      fi
      sleep 0.1
    done
  else
    OWNER_FILE="${LOCK}.owner"
    exec 9>"$LOCK"
    flock 9
  fi
  {
    echo "pid=$$"
    echo "started_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "configs=$CONFIGS"
  } > "$OWNER_FILE" 2>/dev/null || true
}

cleanup() {
  local ec=$?
  if [ "$CLEANED" -eq 1 ]; then
    return
  fi
  CLEANED=1
  if [ "$ec" -ne 0 ] && [ "$QUEUE_RC" -eq 0 ]; then
    QUEUE_RC=$ec
  fi
  if [ "$RESTORE_NEEDED" -eq 1 ] && [ -n "${QUEUE_RESTORE_HOST_CMD:-}" ]; then
    echo "restoring host server..."
    bash -c "$QUEUE_RESTORE_HOST_CMD" || {
      echo "ERROR: QUEUE_RESTORE_HOST_CMD failed" >&2
      [ "$QUEUE_RC" -eq 0 ] && QUEUE_RC=1
    }
    if [ -n "${QUEUE_RESTORE_HEALTH_URL:-}" ]; then
      if ! check_health "$QUEUE_RESTORE_HEALTH_URL" "${QUEUE_RESTORE_TIMEOUT_S:-180}"; then
        echo "ERROR: host server did not become healthy at $QUEUE_RESTORE_HEALTH_URL" >&2
        [ "$QUEUE_RC" -eq 0 ] && QUEUE_RC=1
      fi
    fi
  fi
  [ -n "$OWNER_FILE" ] && rm -f "$OWNER_FILE" 2>/dev/null || true
  [ "$USE_MKDIR" -eq 1 ] && [ -n "$LOCK_DIR" ] && rmdir "$LOCK_DIR" 2>/dev/null || true
  exit "$QUEUE_RC"
}

acquire_lock
trap cleanup EXIT
trap 'QUEUE_RC=130; exit 130' INT
trap 'QUEUE_RC=143; exit 143' TERM

if [ -n "${QUEUE_RESTORE_HOST_CMD:-}" ]; then
  RESTORE_NEEDED=1
fi
if [ -n "${QUEUE_STOP_HOST_CMD:-}" ]; then
  echo "stopping host server..."
  if ! bash -c "$QUEUE_STOP_HOST_CMD"; then
    echo "ERROR: QUEUE_STOP_HOST_CMD failed" >&2
    QUEUE_RC=1
    exit 1
  fi
fi

BENCH_SCRIPT=${BENCH:-$(dirname "$0")/bench.py}
for n in "$@"; do
  # shellcheck disable=SC2086
  python3 "$BENCH_SCRIPT" run "configs/$n.json" ${BENCH_FLAGS:-} > "runs-$n.log" 2>&1
  rc=$?
  if [ "$rc" -eq 0 ] && grep -Eq '"ok":[[:space:]]*false' "runs-$n.log"; then
    rc=1
  fi
  echo "done $n (rc=$rc): $(tail -c 300 "runs-$n.log" | tr '\n' ' ' | cut -c1-200)"
  if [ "$rc" -ne 0 ] && [ "$QUEUE_RC" -eq 0 ]; then
    QUEUE_RC=$rc
  fi
done

if [ "$QUEUE_RC" -ne 0 ]; then
  echo "QUEUE_FAILED rc=$QUEUE_RC $*" >&2
  exit "$QUEUE_RC"
fi
echo QUEUE_DONE "$@"
