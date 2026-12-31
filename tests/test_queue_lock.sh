#!/usr/bin/env bash
# Regression test for queue.sh: concurrent queues do not overlap, and the lock
# is released when its holder exits.
# Issue #1: flock(1) is missing on macOS, so the fallback path runs there. Run from anywhere:
#   bash tests/test_queue_lock.sh
set -u
cd "$(dirname "$0")/.."
Q="$(pwd)/skills/inference-optimisation/scripts/queue.sh"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
export QUEUE_LOCK="$TMP/queue.lock"
export TRACE="$TMP/trace"
export BENCH="$TMP/bench.py"

mkdir -p "$TMP/configs"
echo '{}' > "$TMP/configs/one.json"
echo '{}' > "$TMP/configs/two.json"
# A stand-in bench that appends its start and end to a shared trace, slow enough to
# overlap visibly if the lock does not serialize.
cat > "$TMP/bench.py" <<'PY'
import os, sys, time
with open(os.environ["TRACE"], "a") as f:
    f.write(f"start {sys.argv[2]} {time.time()}\n")
    f.flush()
    time.sleep(2)
    f.write(f"end {sys.argv[2]} {time.time()}\n")
PY

fail=0
overlap() {
  python3 - "$TRACE" <<'PY'
import sys
active = None
for line in open(sys.argv[1]):
    event, job, _ = line.split()
    if event == "start":
        if active is not None:
            sys.exit("FAIL: two benches overlapped")
        active = job
    elif active != job:
        sys.exit("FAIL: unmatched bench completion")
    else:
        active = None
if active is not None:
    sys.exit("FAIL: incomplete bench")
PY
}

echo "1. two concurrent queues serialize"
(cd "$TMP" && bash "$Q" one > q1.log 2>&1) &
p1=$!
(cd "$TMP" && bash "$Q" two > q2.log 2>&1) &
p2=$!
wait "$p1" || fail=1; wait "$p2" || fail=1
overlap || fail=1
grep -q "QUEUE_DONE" "$TMP/q1.log" && grep -q "QUEUE_DONE" "$TMP/q2.log" || { echo "FAIL: a queue did not finish"; fail=1; }

echo "2. a queue waits for a holder and continues after the holder exits"
: > "$TRACE"
python3 - "$QUEUE_LOCK" "$TMP/held" <<'PYLOCK' &
import fcntl, pathlib, sys, time
with open(sys.argv[1], "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    pathlib.Path(sys.argv[2]).touch()
    time.sleep(30)
PYLOCK
holder=$!
for i in $(seq 1 100); do [ -e "$TMP/held" ] && break; sleep 0.05; done
if [ ! -e "$TMP/held" ]; then kill "$holder" 2>/dev/null; exit 1; fi
(cd "$TMP" && bash "$Q" one > q3.log 2>&1) &
queued=$!
sleep 1
[ ! -s "$TRACE" ] || { echo "FAIL: queue ran while the lock was held"; fail=1; }
kill "$holder"
wait "$holder" 2>/dev/null
wait "$queued" || fail=1
grep -q "QUEUE_DONE" "$TMP/q3.log" || fail=1
overlap || fail=1

[ "$fail" -eq 0 ] && echo "ALL LOCK TESTS PASSED" || exit 1
