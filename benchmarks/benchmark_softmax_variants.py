"""Compare Online Softmax variants in speed and numerical robustness.

The three variants differ only in how the exponentials are scaled:

``online``
    Shift by the running maximum and rescale the accumulator whenever the
    maximum grows. Every exponential is bounded by one.
``deferred_unshifted``
    No shift at all: O and l both accumulate ``exp(x)`` and the result is
    ``O / l``. Mathematically identical, but the exponentials are unbounded.
``deferred_scaled``
    O accumulates ``exp(x)`` while l keeps the online correction; the final
    division by ``exp(m)`` restores the scale.

Scaling ``q`` by ``alpha`` scales every score by ``alpha`` and therefore
exercises the range of the exponentials, which is what separates the
numerically safe variant from the unbounded ones.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from flashattentionlab.attention import reference_attention
from flashattentionlab.benchmark import compare_outputs, measure_latency
from flashattentionlab.triton_flash_attention import TritonFlashAttention

MODES = ("online", "deferred_unshifted", "deferred_scaled")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, default=Path("results/figures"))
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--block-m", type=int, default=64)
    parser.add_argument("--block-n", type=int, default=64)
    parser.add_argument("--num-warps", type=int, default=4)
    parser.add_argument("--num-stages", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument(
        "--sequence-lengths",
        type=str,
        default="512,2048,4096",
        help="comma separated sequence lengths",
    )
    parser.add_argument(
        "--alphas",
        type=str,
        default="1,1.5,2,2.5,3,4,5,6,8,10",
        help="comma separated score multipliers applied to q",
    )
    return parser.parse_args()


def parse_floats(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def plot_results(frame: pd.DataFrame, figure_dir: Path) -> None:
    if frame.empty:
        return

    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)

    # Latency against alpha: the unbounded variants are never slower, so the
    # interesting axis is how the cost scales with the sequence length.
    for sequence_length in sorted(frame["sequence_length"].unique()):
        subset = frame[frame["sequence_length"] == sequence_length]
        fig, axis = plt.subplots(figsize=(9, 4.8))
        for mode in MODES:
            rows = subset[subset["mode"] == mode].sort_values("alpha")
            if rows.empty:
                continue
            axis.plot(
                rows["alpha"],
                rows["latency_median_ms"],
                marker="o",
                label=mode,
            )
        axis.set_xlabel("score multiplier alpha")
        axis.set_ylabel("Median latency (ms)")
        axis.set_title(f"N={sequence_length}")
        axis.set_xscale("log")
        axis.grid(True, alpha=0.25)
        axis.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / f"softmax_variants_latency_n{sequence_length}.png", dpi=180)
        plt.close(fig)

    # Error against alpha: this is where the variants separate.
    for sequence_length in sorted(frame["sequence_length"].unique()):
        subset = frame[frame["sequence_length"] == sequence_length]
        fig, axis = plt.subplots(figsize=(9, 4.8))
        for mode in MODES:
            rows = subset[subset["mode"] == mode].sort_values("alpha")
            if rows.empty:
                continue
            errors = rows["max_abs_error"].where(rows["all_finite"], float("nan"))
            axis.semilogy(rows["alpha"], errors, marker="o", label=mode)
            # Mark the first alpha at which this variant breaks down.
            broken = rows[~rows["all_finite"]]
            if not broken.empty:
                first = broken["alpha"].min()
                color = axis.lines[-1].get_color()
                axis.axvline(first, color=color, linestyle=":", alpha=0.8)
                axis.annotate(
                    f"breaks at alpha={first:g}",
                    xy=(first, 0.30 + 0.07 * MODES.index(mode)),
                    xycoords=("data", "axes fraction"),
                    fontsize=8,
                    color=color,
                    ha="right",
                )
        axis.set_xlabel("score multiplier alpha")
        axis.set_ylabel("max abs error vs FP32 reference")
        axis.set_title(f"N={sequence_length}")
        axis.set_xscale("log")
        axis.grid(True, alpha=0.25)
        axis.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / f"softmax_variants_error_n{sequence_length}.png", dpi=180)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA is unavailable; run this benchmark with NVIDIA access")

    device = torch.device(f"cuda:{args.device_index}")
    torch.cuda.set_device(device)
    sequence_lengths = [int(item) for item in args.sequence_lengths.split(",")]
    alphas = parse_floats(args.alphas)
    device_name = torch.cuda.get_device_name(device)
    rows: list[dict[str, Any]] = []

    for sequence_length in sequence_lengths:
        torch.manual_seed(2026)
        shape = (args.batch_size, args.heads, sequence_length, args.head_dim)
        k = torch.randn(shape, device=device, dtype=torch.float16)
        v = torch.randn_like(k)
        base_q = torch.randn(shape, device=device, dtype=torch.float16)

        for alpha in alphas:
            q = (base_q.float() * alpha).to(torch.float16)
            reference = reference_attention(q, k, v, is_causal=False)

            for mode in MODES:
                row: dict[str, Any] = {
                    "mode": mode,
                    "alpha": alpha,
                    "sequence_length": sequence_length,
                    "batch_size": args.batch_size,
                    "number_of_heads": args.heads,
                    "head_dim": args.head_dim,
                    "block_m": args.block_m,
                    "block_n": args.block_n,
                    "num_warps": args.num_warps,
                    "num_stages": args.num_stages,
                    "device": device_name,
                    "status": "error",
                    "error": None,
                }
                try:
                    attention = TritonFlashAttention(
                        block_m=args.block_m,
                        block_n=args.block_n,
                        num_warps=args.num_warps,
                        num_stages=args.num_stages,
                        mode=mode,
                    )
                    output = attention(q, k, v)
                    errors = compare_outputs(output, reference)
                    row.update(
                        {
                            "max_abs_error": errors.max_abs_error,
                            "mean_abs_error": errors.mean_abs_error,
                            "all_finite": errors.all_finite,
                        }
                    )
                    del output
                    torch.cuda.empty_cache()

                    latency = measure_latency(
                        attention,
                        q,
                        k,
                        v,
                        warmup=args.warmup,
                        repeats=args.repeats,
                    )
                    row.update(
                        {
                            "status": "ok",
                            "latency_median_ms": latency.median_ms,
                            "latency_p10_ms": latency.p10_ms,
                            "latency_p90_ms": latency.p90_ms,
                        }
                    )
                except Exception as error:
                    row["error"] = f"{type(error).__name__}: {error}"
                    torch.cuda.empty_cache()

                rows.append(row)
                print(
                    f"N={sequence_length} alpha={alpha:<6g} {mode:<20s} "
                    f"status={row['status']} "
                    f"err={row.get('max_abs_error')} "
                    f"finite={row.get('all_finite')} "
                    f"latency_ms={row.get('latency_median_ms')}"
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0].keys()), quoting=csv.QUOTE_MINIMAL
        )
        writer.writeheader()
        writer.writerows(rows)

    plot_results(pd.DataFrame(rows), args.figure_dir)
    print(f"Wrote raw results to {args.output}")


if __name__ == "__main__":
    main()
