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

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec "${PYTHON:-python3}" "$script_dir/summarize_nsys.py" \
  "$input_report" \
  --output "${output_base}_cuda_gpu_kern_sum.csv" \
  --nvtx-range "$nvtx_range"
