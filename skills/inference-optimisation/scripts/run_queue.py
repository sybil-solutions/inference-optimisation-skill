#!/usr/bin/env python3
"""Serialized POSIX queue (macOS/Linux). Kernel locks are released on exit, even after a crash."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys


@contextmanager
def gpu_lock(path):
    # Keep the inode: unlinking the file would let callers lock different files.
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.lockf(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)  # Also releases the lock; no stale PID or timeout heuristics.


def main(names):
    bench = os.environ.get("BENCH", str(Path(__file__).with_name("bench.py")))
    flags = shlex.split(os.environ.get("BENCH_FLAGS", ""))
    failed = False
    with gpu_lock(os.environ.get("QUEUE_LOCK", "/tmp/inference-hillclimb.lock")):
        for name in names:
            if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
                raise ValueError("config names may contain only letters, digits, underscores and hyphens")
            with open(f"runs-{name}.log", "w") as output:
                result = subprocess.run([sys.executable, bench, "run", f"configs/{name}.json", *flags],
                                        stdout=output, stderr=subprocess.STDOUT, shell=False)
            failed |= result.returncode != 0
            print(f"done: exit {result.returncode}", flush=True)
    print("QUEUE_DONE", flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
