#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <nsys-report> <output-basename> [nvtx-range]" >&2
  exit 2
fi

input_report=$1
output_base=$2
nvtx_range=${3:-attention_region}
mkdir -p "$(dirname "$output_base")"

nsys stats \
  --filter-nvtx "$nvtx_range" \
  --report cuda_gpu_kern_sum \
  --format csv \
  --force-overwrite=true \
  --output "$output_base" \
  "$input_report"
