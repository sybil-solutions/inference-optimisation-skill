#!/usr/bin/env bash
# Print the real memory footprint (bytes) of a containerised or bare-metal model server,
# for bench.py's memory watchdog. Compatible with bash 3.2+ (macOS and Linux).
#   mem.sh CONTAINER [auto|unified|discrete]
#   mem.sh --pid PID [auto|unified|discrete]
# Discrete NVIDIA GPU: sums nvidia-smi used memory of target processes (safe on [N/A] unified memory).
# AMD discrete GPU: falls back to amd-smi / rocm-smi when available.
# Unified memory (Intel/AMD iGPU, Linux DRM drivers): sums drm-resident-* (deduplicated by drm-client-id
#   with B/KiB/MiB/GiB unit scaling) over target processes + cgroup/RSS anon.
# macOS (Apple Silicon): sums process-tree RSS + IOAccelerator "In use system memory" when available.
# Reading other users' fdinfo needs root: run the watchdog with passwordless sudo for this script,
# or as root. Never embed a password here.
set -euo pipefail

PROC_ROOT=${MEM_SH_PROC_ROOT:-/proc}
CGROUP_ROOT=${MEM_SH_CGROUP_ROOT:-/sys/fs/cgroup}

collect_tree_pids() {
  local root_pid=$1
  local all="$root_pid"
  local queue="$root_pid"
  local next="" p c
  while [ -n "$queue" ]; do
    next=""
    for p in $queue; do
      if command -v pgrep >/dev/null 2>&1; then
        c=$(pgrep -P "$p" 2>/dev/null | tr '\n' ' ' || true)
      else
        c=$(ps -eo pid=,ppid= 2>/dev/null | awk -v pp="$p" '$2==pp{print $1}' | tr '\n' ' ' || true)
      fi
      if [ -n "$c" ]; then
        all="$all $c"
        next="$next $c"
      fi
    done
    queue="$next"
  done
  echo "$all" | awk '{for(i=1;i<=NF;i++) if(!seen[$i]++){printf "%s%s",(c++?" ":""),$i}}'
}

sum_drm_bytes() {
  # Deduplicate by drm-client-id and scale B/KiB/MiB/GiB units in one awk pass (bash 3.2 safe).
  local files="" p f
  for p in $1; do
    for f in "$PROC_ROOT/$p/fdinfo/"*; do
      [ -r "$f" ] && files="$files $f"
    done
  done
  [ -z "$files" ] && { echo 0; return; }
  # shellcheck disable=SC2086
  awk '
    BEGIN { total = 0; cid = ""; sum = 0 }
    function flush() {
      if (cid != "" && !(cid in seen)) {
        seen[cid] = 1
        total += sum
      }
      cid = ""
      sum = 0
    }
    FNR == 1 && NR > 1 { flush() }
    /^drm-client-id:/ { cid = $2 }
    /^drm-resident-/ {
      val = $2 + 0
      unit = $3
      mult = 1024
      if (unit == "B") mult = 1
      else if (unit == "KiB" || unit == "kB" || unit == "KB") mult = 1024
      else if (unit == "MiB" || unit == "MB") mult = 1048576
      else if (unit == "GiB" || unit == "GB") mult = 1073741824
      sum += val * mult
    }
    END { flush(); printf "%.0f\n", total }
  ' $files 2>/dev/null || echo 0
}

sum_nvidia_bytes() {
  local target_pids=" $1 "
  local out
  out=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true)
  [ -z "$out" ] && { echo 0; return; }
  printf '%s\n' "$out" | awk -F',' -v tpids="$target_pids" '
    BEGIN { total = 0 }
    {
      pid = $1; gsub(/^[ \t]+|[ \t]+$/, "", pid)
      mem = $2; gsub(/^[ \t]+|[ \t]+$/, "", mem)
      if (index(tpids, " " pid " ") > 0 && mem ~ /^[0-9]+(\.[0-9]+)?$/) {
        total += mem * 1048576
      }
    }
    END { printf "%.0f\n", total }
  '
}

sum_amd_bytes() {
  local target_pids=" $1 "
  local out
  if command -v amd-smi >/dev/null 2>&1; then
    out=$(amd-smi process --csv 2>/dev/null || true)
    if [ -n "$out" ]; then
      printf '%s\n' "$out" | awk -F',' -v tpids="$target_pids" '
        BEGIN { total = 0 }
        {
          pid = $1; gsub(/^[ \t"]+|[ \t"]+$/, "", pid)
          mem = $3; gsub(/^[ \t"]+|[ \t"]+$/, "", mem)
          if (index(tpids, " " pid " ") > 0 && mem ~ /^[0-9]+(\.[0-9]+)?$/) {
            total += mem * 1048576
          }
        }
        END { printf "%.0f\n", total }
      '
      return
    fi
  fi
  if command -v rocm-smi >/dev/null 2>&1; then
    out=$(rocm-smi --showpidgpus --csv 2>/dev/null || true)
    if [ -n "$out" ]; then
      echo 0
      return
    fi
  fi
  echo 0
}

sum_rss_bytes() {
  local pids=$1
  local plist rss
  plist=$(echo "$pids" | tr ' ' ',')
  rss=$(ps -o rss= -p "$plist" 2>/dev/null || true)
  [ -z "$rss" ] && { echo 0; return; }
  printf '%s\n' "$rss" | awk '{s+=$1} END{printf "%.0f\n", (s+0)*1024}'
}

sum_macos_gpu_bytes() {
  if command -v ioreg >/dev/null 2>&1; then
    ioreg -rc IOAccelerator 2>/dev/null | sed -n 's/.*"In use system memory"=\([0-9][0-9]*\).*/\1/p' | awk '$1+0>max{max=$1+0} END{printf "%.0f\n", max+0}'
  else
    echo 0
  fi
}

if [ "${1:-}" = "--pid" ]; then
  root_pid=${2:?pid required}
  mode=${3:-auto}
  pids=$(collect_tree_pids "$root_pid")
  [ -z "$pids" ] && { echo 0; exit 0; }
  anon=$(sum_rss_bytes "$pids")
else
  c=${1:?container name or --pid PID}
  mode=${2:-auto}
  pids=$(docker top "$c" -eo pid 2>/dev/null | tail -n +2 | tr '\n' ' ' || true)
  [ -z "$pids" ] && { echo 0; exit 0; }
  cid=$(docker inspect -f '{{.Id}}' "$c" 2>/dev/null || true)
  anon=0
  if [ -n "$cid" ]; then
    cg=$(ls -d "$CGROUP_ROOT/system.slice/docker-$cid.scope" "$CGROUP_ROOT/docker/$cid" 2>/dev/null | head -1 || true)
    if [ -n "$cg" ] && [ -r "$cg/memory.stat" ]; then
      anon=$(awk '/^anon /{print $2}' "$cg/memory.stat" 2>/dev/null || echo 0)
    else
      anon=$(sum_rss_bytes "$pids")
    fi
  else
    anon=$(sum_rss_bytes "$pids")
  fi
fi

gpu=0
if [ "$mode" = "drm" ]; then
  gpu=$(sum_drm_bytes "$pids")
elif [ "$mode" = "unified" ]; then
  gpu=$(sum_drm_bytes "$pids")
  if [ "$gpu" = "0" ] && [ "$(uname -s)" = "Darwin" ]; then
    gpu=$(sum_macos_gpu_bytes)
  fi
elif command -v nvidia-smi >/dev/null 2>&1; then
  gpu=$(sum_nvidia_bytes "$pids")
elif [ "$(uname -s)" = "Darwin" ]; then
  gpu=$(sum_macos_gpu_bytes)
elif command -v amd-smi >/dev/null 2>&1 || command -v rocm-smi >/dev/null 2>&1; then
  gpu=$(sum_amd_bytes "$pids")
else
  gpu=$(sum_drm_bytes "$pids")
fi

awk -v g="${gpu:-0}" -v a="${anon:-0}" 'BEGIN { printf "%.0f\n", g + a }'
