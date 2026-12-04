#!/usr/bin/env python3
"""Print whole-system non-reclaimable unified-memory bytes for the Mac watchdog.

Includes wired/active/compressed memory and other processes, not just the model.
This is a vm_stat estimate, not Metal per-process allocation accounting or the
GPU's recommendedMaxWorkingSetSize. Leave OS headroom in the configured cap.
"""
import re
import subprocess


def memory_bytes(total, stats):
    total = int(total.strip())
    match = re.search(r"page size of (\d+) bytes", stats)
    if total <= 0 or not match:
        raise ValueError("invalid memory inventory")
    page_size = int(match[1])
    pages = dict((name, int(value)) for name, value in re.findall(r"^([^:\n]+):\s*(\d+)\.", stats, re.M))
    reclaimable = sum(pages[name] for name in ("Pages free", "Pages inactive", "Pages speculative"))
    used = total - reclaimable * page_size
    if page_size <= 0 or not 0 <= used <= total:
        raise ValueError("inconsistent memory counters")
    return used


def probe():
    total = subprocess.run(["sysctl", "-n", "hw.memsize"], check=True,
                           capture_output=True, text=True, timeout=10, shell=False).stdout
    stats = subprocess.run(["vm_stat"], check=True,
                           capture_output=True, text=True, timeout=10, shell=False).stdout
    return memory_bytes(total, stats)


if __name__ == "__main__":
    try:
        print(probe())
    except Exception:
        raise SystemExit("macOS memory probe failed")
