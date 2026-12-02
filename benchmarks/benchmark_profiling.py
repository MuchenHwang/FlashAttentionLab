"""Run representative Attention cases under Nsight Compute and parse metrics."""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from flashattentionlab.profiling import parse_ncu_csv, parse_supported_metrics


# `ncu --query-metrics` only reports metrics from the hardware counter domains.
# Launch-domain metrics such as `launch__registers_per_thread` are valid
# `--metrics` arguments but are never listed there, so they are added
# explicitly and validated against the GPU separately.
LAUNCH_METRICS = frozenset(
    {
        "launch__registers_per_thread",
        "launch__registers_per_thread_allocated",
        "launch__shared_mem_per_block",
        "launch__shared_mem_per_block_static",
        "launch__shared_mem_per_block_dynamic",
        "launch__shared_mem_per_block_driver",
        "launch__grid_size",
        "launch__block_size",
        "launch__thread_count",
        "launch__waves_per_multiprocessor",
        "launch__occupancy_limit_registers",
        "launch__occupancy_limit_shared_mem",
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiment3.yaml")
    )
    parser.add_argument("--ncu", type=str, default=None)
    parser.add_argument("--case", type=str, default=None)
    parser.add_argument(
        "--raw-dir", type=Path, default=Path("results/raw/profiling")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/processed/experiment3_metrics.csv"),
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=Path("results/figures"),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return config


def find_ncu(explicit_path: str | None) -> str:
    if explicit_path:
        return explicit_path
    discovered = shutil.which("ncu")
    if discovered:
        return discovered
    fallback = Path("/usr/local/cuda/bin/ncu")
    if fallback.is_file():
        return str(fallback)
    raise FileNotFoundError("Nsight Compute (ncu) was not found")


def discover_metrics(ncu_path: str, raw_dir: Path) -> set[str]:
    completed = subprocess.run(
        [ncu_path, "--query-metrics", "--query-metrics-mode", "all"],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    output = completed.stdout + completed.stderr
    raw_dir.mkdir(parents=True, exist_ok=True)
    if completed.returncode != 0 or "==ERROR==" in output:
        (raw_dir / "available_metrics.txt").write_text(output, encoding="utf-8")
        raise RuntimeError(
            f"ncu --query-metrics failed with code {completed.returncode}: "
            f"{output.strip()}"
        )
    supported = set(parse_supported_metrics(output))
    if not supported:
        (raw_dir / "available_metrics.txt").write_text(output, encoding="utf-8")
        raise RuntimeError(
            "ncu --query-metrics returned no parsable metrics; "
            f"inspect {raw_dir / 'available_metrics.txt'}"
        )
    # Only the metric names are kept: the full `--query-metrics-mode all`
    # listing is several hundred thousand lines wide.
    (raw_dir / "available_metrics.txt").write_text(
        "\n".join(sorted(supported)) + "\n", encoding="utf-8"
    )
    return supported


def target_command(case: dict[str, Any]) -> list[str]:
    return [
        sys.executable,
        str(Path(__file__).with_name("profile_attention.py")),
        "--implementation",
        str(case["implementation"]),
        "--batch-size",
        str(case["batch_size"]),
        "--heads",
        str(case["number_of_heads"]),
        "--sequence-length",
        str(case["sequence_length"]),
        "--head-dim",
        str(case["head_dim"]),
        "--block-m",
        str(case.get("block_m", 64)),
        "--block-n",
        str(case.get("block_n", 64)),
        "--num-warps",
        str(case.get("num_warps", 4)),
        "--num-stages",
        str(case.get("num_stages", 2)),
        "--warmup",
        str(case.get("warmup", 5)),
    ]


def build_ncu_command(
    ncu_path: str,
    case: dict[str, Any],
    metrics: list[str],
    nvtx_range: str,
) -> list[str]:
    return [
        ncu_path,
        "--target-processes",
        "all",
        "--csv",
        "--nvtx",
        "--nvtx-include",
        f"{nvtx_range}/",
        "--metrics",
        ",".join(metrics),
        *target_command(case),
    ]


def flatten_metrics(
    case: dict[str, Any], metric_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "case": case["name"],
        "implementation": case["implementation"],
        "batch_size": case["batch_size"],
        "number_of_heads": case["number_of_heads"],
        "sequence_length": case["sequence_length"],
        "head_dim": case["head_dim"],
        "block_m": case.get("block_m"),
        "block_n": case.get("block_n"),
        "num_warps": case.get("num_warps"),
        "num_stages": case.get("num_stages"),
    }
    for metric in metric_rows:
        row[str(metric["metric"])] = metric["value"]
    return row


def plot_metrics(frame: pd.DataFrame, figure_dir: Path) -> None:
    if frame.empty:
        return

    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    metric_plots = (
        (
            "dram__bytes.sum",
            "DRAM traffic (GiB)",
            lambda values: values / (1024**3),
            "experiment3_dram_bytes.png",
        ),
        (
            "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active",
            "Tensor-core utilization (%)",
            lambda values: values,
            "experiment3_tensor_utilization.png",
        ),
        (
            "sm__warps_active.avg.pct_of_peak_sustained_active",
            "Achieved occupancy (%)",
            lambda values: values,
            "experiment3_occupancy.png",
        ),
    )
    for metric, label, transform, filename in metric_plots:
        if metric not in frame.columns:
            continue
        values = pd.to_numeric(frame[metric], errors="coerce")
        valid = values.notna()
        if not valid.any():
            continue
        selected = frame.loc[valid, ["case", "implementation"]].copy()
        selected["value"] = transform(values.loc[valid])
        fig, axis = plt.subplots(figsize=(10, 4.8))
        axis.bar(selected["case"], selected["value"])
        axis.set_ylabel(label)
        axis.tick_params(axis="x", rotation=35)
        axis.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(figure_dir / filename, dpi=180)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    cases = list(config["cases"])
    if args.case:
        cases = [case for case in cases if case["name"] == args.case]
        if not cases:
            raise ValueError(f"Unknown profiling case: {args.case}")

    ncu_path = find_ncu(args.ncu)
    args.raw_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        for case in cases:
            command = build_ncu_command(
                ncu_path,
                case,
                list(config["metrics"]),
                str(config["nvtx_range"]),
            )
            print(" ".join(command))
        return

    available = discover_metrics(ncu_path, args.raw_dir)
    available |= LAUNCH_METRICS
    metrics = [metric for metric in config["metrics"] if metric in available]
    missing = sorted(set(config["metrics"]).difference(metrics))
    if not metrics:
        raise RuntimeError("None of the configured NCU metrics are supported")
    if missing:
        print(f"Skipping unsupported NCU metrics: {', '.join(missing)}")

    processed_rows: list[dict[str, Any]] = []
    for case in cases:
        command = build_ncu_command(
            ncu_path,
            case,
            metrics,
            str(config["nvtx_range"]),
        )
        print(f"Profiling {case['name']}...")
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )
        raw_path = args.raw_dir / f"{case['name']}.csv"
        raw_path.write_text(completed.stdout, encoding="utf-8")
        error_path = args.raw_dir / f"{case['name']}.stderr.txt"
        error_path.write_text(completed.stderr, encoding="utf-8")
        if completed.returncode != 0:
            print(
                f"Profiling failed for {case['name']}; see {error_path}",
                file=sys.stderr,
            )
            continue

        metric_rows = parse_ncu_csv(completed.stdout)
        if not metric_rows:
            print(f"No metric rows parsed for {case['name']}", file=sys.stderr)
            continue
        processed_rows.append(flatten_metrics(case, metric_rows))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result_frame = pd.DataFrame(processed_rows)
    pd.DataFrame(processed_rows).to_csv(
        args.output,
        index=False,
        quoting=csv.QUOTE_MINIMAL,
    )
    plot_metrics(result_frame, args.figure_dir)
    print(f"Wrote processed NCU metrics to {args.output}")


if __name__ == "__main__":
    main()
