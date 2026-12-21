#!/bin/bash
set -euo pipefail
base_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../config/llama-router.conf
source "$base_dir/config/llama-router.conf"
# Clean environment keeps inherited LLAMA_* settings from overriding defaults.
command=(/usr/bin/env -i "HOME=$HOME" PATH=/usr/bin:/bin:/usr/sbin:/sbin
  "$server" "${server_args[@]}")
case "${1:-}" in
  --dry-run)
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
    ;;
  '') ;;
  *) printf 'Usage: %s [--dry-run]\n' "$0" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || exit 2
[[ -x "$server" && -r "$key_file" ]] || { echo 'Missing binary or key file.' >&2; exit 1; }
# Validate without printing or storing any key content. Reject comment-only files.
[[ -r "$key_file" ]] && /usr/bin/grep -qE '^[^#[:space:]]' "$key_file" || {
  echo 'A readable API-key file with a nonempty key is required.' >&2; exit 1;
}
exec "${command[@]}"
