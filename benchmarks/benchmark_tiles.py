"""Sweep Triton Flash Attention tile sizes and record resource usage."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache" / "triton"))

import pandas as pd
import torch
import yaml

from flashattentionlab.attention import flash_attention, reference_attention
from flashattentionlab.benchmark import (
    compare_outputs,
    measure_latency,
    measure_peak_memory_bytes,
    timed_first_call,
)
from flashattentionlab.environment import collect_environment
from flashattentionlab.triton_flash_attention import TritonFlashAttention


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiment2.yaml"))
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--sequence-length", type=int, default=None)
    parser.add_argument("--block-m", type=str, default=None)
    parser.add_argument("--block-n", type=str, default=None)
    parser.add_argument("--num-warps", type=str, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/raw/experiment2_tiles.csv"),
    )
    parser.add_argument(
        "--metadata-output",
        type=Path,
        default=Path("results/raw/experiment2_environment.yaml"),
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=Path("results/figures"),
    )
    return parser.parse_args()


def parse_int_list(value: str | None, default: list[int]) -> list[int]:
    if value is None:
        return default
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return config


def base_row(
    *,
    label: str,
    sequence_length: int,
    batch_size: int,
    heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: str,
    block_m: int | None,
    block_n: int | None,
    num_warps: int | None,
    num_stages: int | None,
) -> dict[str, Any]:
    return {
        "label": label,
        "sequence_length": sequence_length,
        "batch_size": batch_size,
        "number_of_heads": heads,
        "head_dim": head_dim,
        "dtype": str(dtype).removeprefix("torch."),
        "device": device,
        "block_m": block_m,
        "block_n": block_n,
        "num_warps": num_warps,
        "num_stages": num_stages,
        "status": "error",
        "error": None,
    }


def add_measurements(
    row: dict[str, Any],
    fn: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    reference: torch.Tensor,
    *,
    atol: float,
    rtol: float,
    warmup: int,
    repeats: int,
) -> None:
    output, initialization_seconds = timed_first_call(fn, q, k, v)
    errors = compare_outputs(output, reference)
    row.update(
        {
            "initialization_seconds": initialization_seconds,
            "max_abs_error": errors.max_abs_error,
            "mean_abs_error": errors.mean_abs_error,
            "all_finite": errors.all_finite,
            "within_tolerance": torch.allclose(
                output.float(), reference, atol=atol, rtol=rtol
            ),
        }
    )
    del output
    torch.cuda.empty_cache()

    latency = measure_latency(fn, q, k, v, warmup=warmup, repeats=repeats)
    peak_memory = measure_peak_memory_bytes(fn, q, k, v)
    row.update(
        {
            "status": "ok",
            "latency_median_ms": latency.median_ms,
            "latency_p10_ms": latency.p10_ms,
            "latency_p90_ms": latency.p90_ms,
            "peak_memory_mib": peak_memory / (1024**2),
        }
    )


def plot_latency_heatmaps(frame: pd.DataFrame, figure_dir: Path) -> None:
    successful = frame[
        (frame["status"] == "ok") & frame["block_m"].notna()
    ].copy()
    if successful.empty:
        return

    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    warp_values = sorted(successful["num_warps"].dropna().unique())
    fig, axes = plt.subplots(
        1,
        len(warp_values),
        figsize=(5.4 * len(warp_values), 4.4),
        squeeze=False,
    )
    for axis, num_warps in zip(axes[0], warp_values, strict=True):
        group = successful[successful["num_warps"] == num_warps]
        pivot = group.pivot_table(
            index="block_m",
            columns="block_n",
            values="latency_median_ms",
            aggfunc="min",
        ).sort_index(ascending=False)
        image = axis.imshow(pivot.to_numpy(), aspect="auto")
        axis.set_xticks(
            range(len(pivot.columns)), [int(value) for value in pivot.columns]
        )
        axis.set_yticks(
            range(len(pivot.index)), [int(value) for value in pivot.index]
        )
        axis.set_xlabel("BLOCK_N")
        axis.set_ylabel("BLOCK_M")
        axis.set_title(f"num_warps={int(num_warps)}")
        for row in range(pivot.shape[0]):
            for column in range(pivot.shape[1]):
                value = pivot.iat[row, column]
                if pd.notna(value):
                    axis.text(
                        column,
                        row,
                        f"{value:.3f}",
                        ha="center",
                        va="center",
                    )
        fig.colorbar(image, ax=axis, label="Median latency (ms)")
    fig.tight_layout()
    fig.savefig(figure_dir / "experiment2_latency_heatmap.png", dpi=180)
    plt.close(fig)


def plot_resources(frame: pd.DataFrame, figure_dir: Path) -> None:
    successful = frame[
        (frame["status"] == "ok") & frame["block_m"].notna()
    ].copy()
    if successful.empty:
        return

    import matplotlib.pyplot as plt

    successful["tile_elements"] = successful["block_m"] * successful["block_n"]
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for column, (metric, label) in enumerate(
        (
            ("registers_per_thread", "Registers per thread"),
            ("shared_memory_bytes", "Shared memory per CTA (bytes)"),
        )
    ):
        axis = axes[column]
        for warp_count, group in successful.groupby("num_warps"):
            axis.scatter(
                group["tile_elements"],
                group[metric],
                label=f"num_warps={warp_count}",
                alpha=0.8,
            )
        axis.set_xlabel("BLOCK_M x BLOCK_N")
        axis.set_ylabel(label)
        axis.grid(True, alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "experiment2_tile_resources.png", dpi=180)
    plt.close(fig)


def plot_best_worst(frame: pd.DataFrame, figure_dir: Path) -> None:
    successful = frame[
        (frame["status"] == "ok") & frame["block_m"].notna()
    ].copy()
    if len(successful) < 2:
        return

    import matplotlib.pyplot as plt

    successful["label"] = successful.apply(
        lambda row: (
            f"M={int(row['block_m'])}, N={int(row['block_n'])}, "
            f"W={int(row['num_warps'])}"
        ),
        axis=1,
    )
    best = successful.nsmallest(1, "latency_median_ms").iloc[0]
    worst = successful.nlargest(1, "latency_median_ms").iloc[0]
    selected = pd.DataFrame([best, worst])
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(7.2, 4.5))
    axis.bar(selected["label"], selected["latency_median_ms"])
    axis.set_ylabel("Median latency (ms)")
    axis.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "experiment2_best_worst.png", dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if not torch.cuda.is_available():
        sys.exit("CUDA is unavailable; run this benchmark with NVIDIA access")

    device = torch.device(f"cuda:{args.device_index}")
    torch.cuda.set_device(device)
    dtype = getattr(torch, config["dtype"])
    batch_size = int(config["batch_size"])
    heads = int(config["number_of_heads"])
    head_dim = int(config["head_dim"])
    sequence_length = int(args.sequence_length or config["sequence_length"])
    block_m_values = parse_int_list(args.block_m, config["block_m"])
    block_n_values = parse_int_list(args.block_n, config["block_n"])
    num_warps_values = parse_int_list(args.num_warps, config["num_warps"])
    num_stages = int(config["num_stages"])
    warmup = int(config["warmup"])
    repeats = int(config["repeats"])
    atol = float(config["correctness"]["atol"])
    rtol = float(config["correctness"]["rtol"])

    torch.manual_seed(int(config["seed"]))
    shape = (batch_size, heads, sequence_length, head_dim)
    q = torch.randn(shape, device=device, dtype=dtype)
    k = torch.randn(shape, device=device, dtype=dtype)
    v = torch.randn(shape, device=device, dtype=dtype)
    reference = reference_attention(q, k, v, is_causal=False)
    device_name = torch.cuda.get_device_name(device)
    rows: list[dict[str, Any]] = []

    for block_m in block_m_values:
        for block_n in block_n_values:
            for num_warps in num_warps_values:
                label = f"triton_m{block_m}_n{block_n}_w{num_warps}"
                row = base_row(
                    label=label,
                    sequence_length=sequence_length,
                    batch_size=batch_size,
                    heads=heads,
                    head_dim=head_dim,
                    dtype=dtype,
                    device=device_name,
                    block_m=block_m,
                    block_n=block_n,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
                try:
                    attention = TritonFlashAttention(
                        block_m=block_m,
                        block_n=block_n,
                        num_warps=num_warps,
                        num_stages=num_stages,
                    )
                    add_measurements(
                        row,
                        attention,
                        q,
                        k,
                        v,
                        reference,
                        atol=atol,
                        rtol=rtol,
                        warmup=warmup,
                        repeats=repeats,
                    )
                    row.update(attention.resources().to_dict())
                except Exception as error:
                    row["error"] = f"{type(error).__name__}: {error}"
                    torch.cuda.empty_cache()

                rows.append(row)
                print(
                    f"{label:32s} status={row['status']} "
                    f"latency_ms={row.get('latency_median_ms')}"
                )

    if bool(config.get("include_sdpa_baseline", True)):
        row = base_row(
            label="sdpa_flash_baseline",
            sequence_length=sequence_length,
            batch_size=batch_size,
            heads=heads,
            head_dim=head_dim,
            dtype=dtype,
            device=device_name,
            block_m=None,
            block_n=None,
            num_warps=None,
            num_stages=None,
        )
        try:
            add_measurements(
                row,
                flash_attention,
                q,
                k,
                v,
                reference,
                atol=atol,
                rtol=rtol,
                warmup=warmup,
                repeats=repeats,
            )
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
        rows.append(row)

    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)

    args.metadata_output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "config": config,
        "environment": collect_environment().to_dict(),
    }
    args.metadata_output.write_text(
        yaml.safe_dump(metadata, sort_keys=False),
        encoding="utf-8",
    )

    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    plot_latency_heatmaps(frame, args.figure_dir)
    plot_resources(frame, args.figure_dir)
    plot_best_worst(frame, args.figure_dir)
    print(f"Wrote raw tile results to {args.output}")
    print(f"Wrote tile figures to {args.figure_dir}")


if __name__ == "__main__":
    main()
