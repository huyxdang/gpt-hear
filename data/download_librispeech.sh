#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: %s [output-directory]\n' "${0##*/}"
}

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
esac

if (( $# > 1 )); then
  usage >&2
  exit 2
fi

if ! command -v aria2c >/dev/null 2>&1; then
  printf 'Install aria2 first (macOS: brew install aria2; Debian/Ubuntu: sudo apt install aria2).\n' >&2
  exit 1
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
output_dir=${1:-"$script_dir/librispeech"}
mkdir -p -- "$output_dir"

eu_mirror=https://openslr.trmal.net/resources/12
eu_backup=https://openslr.elda.org/resources/12

archive() {
  local filename=$1 checksum=$2
  printf '%s/%s\t%s/%s\n  out=%s\n  checksum=md5=%s\n' \
    "$eu_mirror" "$filename" "$eu_backup" "$filename" "$filename" "$checksum"
}

# Published checksums: https://openslr.trmal.net/resources/12/md5sum.txt
{
  archive train-clean-100.tar.gz 2a93770f6d5c6c964bc36631d331a522
  archive dev-clean.tar.gz 42e2234ba48799c1f50f24a7926300a1
  archive test-clean.tar.gz 32fa31d27d2e1cad72775fee3f4849a9
} | aria2c \
  --no-conf=true \
  --dir="$output_dir" \
  --input-file=- \
  --max-concurrent-downloads=3 \
  --split=16 \
  --max-connection-per-server=8 \
  --min-split-size=4M \
  --uri-selector=adaptive \
  --check-integrity=true \
  --auto-file-renaming=false \
  --max-tries=5 \
  --retry-wait=2
