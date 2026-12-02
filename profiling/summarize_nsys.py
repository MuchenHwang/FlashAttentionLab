"""Summarise the CUDA kernels that run inside a given NVTX range.

`nsys stats --filter-nvtx ... --report cuda_gpu_kern_sum` does not work on
WSL2: NVTX ranges are timestamped with the CPU clock while GPU activity is
timestamped with the GPU clock, so the two can never be compared directly.
The `nvtx_gpu_proj_trace` report performs the projection itself and yields
the GPU-side start time of every NVTX range, which can then be joined
against `cuda_gpu_trace` to recover the kernels that belong to the range.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path, help="input .nsys-rep file")
    parser.add_argument(
        "--output", type=Path, required=True, help="output CSV path"
    )
    parser.add_argument("--nvtx-range", type=str, default="attention_region")
    return parser.parse_args()


def run_nsys_stats(report: Path, report_name: str, output: Path) -> Path:
    """Export one nsys report as CSV and return the written path."""
    subprocess.run(
        [
            "nsys",
            "stats",
            "--report",
            report_name,
            "--format",
            "csv",
            "--force-export=true",
            "--force-overwrite=true",
            "--output",
            str(output),
            str(report),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    # nsys appends the report name to the requested output basename.
    return output.with_name(f"{output.name}_{report_name}.csv")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def projected_windows(path: Path, nvtx_range: str) -> list[tuple[int, int]]:
    """Return the (start, end) GPU-time windows projected for the NVTX range."""
    windows: list[tuple[int, int]] = []
    for row in read_rows(path):
        name = (row.get("Name") or "").lstrip(":")
        if name != nvtx_range:
            continue
        start = int(row["Projected Start (ns)"])
        duration = int(row["Projected Duration (ns)"])
        windows.append((start, start + duration))
    return windows


def summarise(
    kernels: list[dict[str, str]], windows: list[tuple[int, int]]
) -> list[dict[str, object]]:
    """Aggregate the kernels whose GPU time falls inside a projected window."""
    matched: dict[str, dict[str, object]] = {}

    for row in kernels:
        start = int(row["Start (ns)"])
        duration = int(row["Duration (ns)"])
        end = start + duration
        if not any(win_start <= end and start <= win_end for win_start, win_end in windows):
            continue

        name = row["Name"]
        entry = matched.setdefault(
            name,
            {
                "kernel_name": name,
                "instances": 0,
                "total_time_ns": 0,
                "min_time_ns": None,
                "max_time_ns": 0,
            },
        )
        entry["instances"] += 1
        entry["total_time_ns"] += duration
        entry["max_time_ns"] = max(entry["max_time_ns"], duration)
        if entry["min_time_ns"] is None or duration < entry["min_time_ns"]:
            entry["min_time_ns"] = duration

    summary = []
    for entry in matched.values():
        instances = entry["instances"]
        summary.append(
            {
                "kernel_name": entry["kernel_name"],
                "instances": instances,
                "total_time_ns": entry["total_time_ns"],
                "avg_time_ns": entry["total_time_ns"] / instances,
                "min_time_ns": entry["min_time_ns"],
                "max_time_ns": entry["max_time_ns"],
            }
        )
    summary.sort(key=lambda item: item["total_time_ns"], reverse=True)
    return summary


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    projection_csv = run_nsys_stats(
        args.report,
        "nvtx_gpu_proj_trace",
        args.output.with_name(f"{args.output.stem}_projection"),
    )
    trace_csv = run_nsys_stats(
        args.report,
        "cuda_gpu_trace",
        args.output.with_name(f"{args.output.stem}_trace"),
    )

    windows = projected_windows(projection_csv, args.nvtx_range)
    if not windows:
        raise SystemExit(
            f"NVTX range {args.nvtx_range!r} was not found in {args.report}"
        )

    kernels = read_rows(trace_csv)
    summary = summarise(kernels, windows)

    if not summary:
        raise SystemExit(
            f"No CUDA kernels were found inside NVTX range {args.nvtx_range!r}"
        )

    fieldnames = [
        "kernel_name",
        "instances",
        "total_time_ns",
        "avg_time_ns",
        "min_time_ns",
        "max_time_ns",
    ]
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary)

    print(f"Wrote {len(summary)} kernel(s) to {args.output}")


if __name__ == "__main__":
    main()
