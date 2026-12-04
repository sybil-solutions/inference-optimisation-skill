#!/usr/bin/env bash
# Serialized queue, macOS and Linux: queue.sh ctl cand ctl
# BENCH_FLAGS="--long 131072" queue.sh cand
# Detach: nohup bash queue.sh ctl cand ctl > queue.log 2>&1 < /dev/null &
# Run from the experiment directory containing configs/ and ledger.jsonl.
exec python3 "$(dirname "$0")/run_queue.py" "$@"
