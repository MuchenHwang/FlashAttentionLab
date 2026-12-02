# FlashAttentionLab

Reproducible attention experiments for comparing explicit score-matrix
attention, compiler fusion, and Flash Attention.

## Setup

```bash
uv sync
```

## Environment Check

The command needs access to the host NVIDIA device when running inside the
current sandbox:

```bash
.venv/bin/python benchmarks/check_environment.py \
  --output results/raw/environment.json
```

## Experiment 1

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/benchmark_comparison.py \
  --config configs/experiment1.yaml \
  --output results/raw/experiment1_attention.csv \
  --figure-dir results/figures
```

For a short correctness and timing smoke run:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/benchmark_comparison.py \
  --sequence-lengths 512 \
  --output results/raw/experiment1_smoke.csv
```

Correctness checks against an FP32 reference run before latency and peak-memory
measurement. Failed configurations are retained in the CSV rather than omitted.

## Profiling

The wrappers preserve separate normal-latency and profiler runs:

```bash
profiling/run_nsys.sh results/raw/nsys_attention \
  .venv/bin/python benchmarks/benchmark_comparison.py \
  --sequence-lengths 512 --variants flash_attention

profiling/run_ncu.sh results/raw/ncu_attention \
  .venv/bin/python benchmarks/benchmark_comparison.py \
  --sequence-lengths 512 --variants flash_attention
```

Nsight profiling adds substantial overhead. Its runtimes must not be used as
the final latency data.

Summarize kernels inside the marked attention range:

```bash
profiling/summarize_nsys.sh \
  results/raw/nsys_attention.nsys-rep \
  results/processed/nsys_kernels
```

## Experiment 2: Triton Tile Sweep

The simplified Triton implementation keeps online-softmax statistics and the
output accumulator on chip while iterating over K/V blocks:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/benchmark_tiles.py \
  --config configs/experiment2.yaml \
  --output results/raw/experiment2_tiles.csv
```

The sweep records failed resource configurations as CSV rows. Register and
shared-memory values come from Triton's compiled-kernel metadata. Achieved
occupancy and active-warp metrics require Nsight Compute.

## Experiment 3: Hardware Profiling

Inspect the generated NCU command without running it:

```bash
.venv/bin/python benchmarks/benchmark_profiling.py --dry-run
```

Run representative cases after confirming that a GPU has sufficient free
memory:

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/benchmark_profiling.py \
  --config configs/experiment3.yaml
```

The script queries metrics supported by the installed NCU version, preserves
raw CSV in `results/raw/profiling/`, and writes a wide summary table to
`results/processed/experiment3_metrics.csv`.
