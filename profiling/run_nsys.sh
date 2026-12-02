#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <output-basename> <command> [args...]" >&2
  exit 2
fi

output_base=$1
shift
mkdir -p "$(dirname "$output_base")"

nsys profile \
  --force-overwrite=true \
  --trace=cuda,nvtx,osrt \
  --sample=none \
  --cpuctxsw=none \
  --output="$output_base" \
  "$@"
