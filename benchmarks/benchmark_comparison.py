"""Benchmark naive, compiled, and Flash Attention implementations."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / ".cache" / "torchinductor"))
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / ".cache" / "triton"))

import pandas as pd
import torch
import yaml

from flashattentionlab.attention import (
    flash_attention,
    make_compiled_attention,
    naive_attention,
    reference_attention,
)
from flashattentionlab.benchmark import (
    compare_outputs,
    measure_latency,
    measure_peak_memory_bytes,
    timed_first_call,
)
from flashattentionlab.environment import collect_environment


VARIANT_NAMES = ("naive", "torch_compile", "flash_attention")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/experiment1.yaml"))
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument(
        "--sequence-lengths",
        type=str,
        default=None,
        help="Optional comma-separated override, useful for a short smoke run.",
    )
    parser.add_argument(
        "--variants",
        type=str,
        default=None,
        help=f"Optional comma-separated subset of {', '.join(VARIANT_NAMES)}.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/raw/experiment1_attention.csv"),
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=Path("results/figures"),
    )
    parser.add_argument(
        "--metadata-output",
        type=Path,
        default=Path("results/raw/experiment1_environment.json"),
    )
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return config


def parse_csv_option(value: str | None) -> list[str] | None:
    if value is None:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def build_variants() -> dict[str, Any]:
    compiled = make_compiled_attention()
    return {
        "naive": naive_attention,
        "torch_compile": compiled,
        "flash_attention": flash_attention,
    }


def prepare_plot_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)


def plot_successful_results(frame: pd.DataFrame, figure_dir: Path) -> None:
    successful = frame[frame["status"] == "ok"].copy()
    if successful.empty:
        return

    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    for metric, unit, filename in (
        ("latency_median_ms", "Latency (ms)", "experiment1_latency.png"),
        ("peak_memory_mib", "Additional peak memory (MiB)", "experiment1_memory.png"),
    ):
        fig, axis = plt.subplots(figsize=(7.2, 4.5))
        for variant, group in successful.groupby("variant", sort=False):
            group = group.sort_values("sequence_length")
            axis.plot(
                group["sequence_length"],
                group[metric],
                marker="o",
                label=variant,
            )
        axis.set_xlabel("Sequence length N")
        axis.set_ylabel(unit)
        axis.set_xscale("log", base=2)
        axis.grid(True, which="both", alpha=0.25)
        axis.legend()
        fig.tight_layout()
        fig.savefig(figure_dir / filename, dpi=180)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    sequence_lengths = [
        int(value)
        for value in (
            parse_csv_option(args.sequence_lengths)
            or config["sequence_lengths"]
        )
    ]
    variant_names = parse_csv_option(args.variants) or list(VARIANT_NAMES)
    unknown_variants = sorted(set(variant_names).difference(VARIANT_NAMES))
    if unknown_variants:
        raise ValueError(f"Unknown variants: {unknown_variants}")

    if not torch.cuda.is_available():
        sys.exit(
            "CUDA is unavailable in this process. Run the command with access "
            "to the NVIDIA device, then retry."
        )

    device = torch.device(f"cuda:{args.device_index}")
    torch.cuda.set_device(device)
    dtype = getattr(torch, config["dtype"])
    batch_size = int(config["batch_size"])
    heads = int(config["number_of_heads"])
    head_dim = int(config["head_dim"])
    warmup = int(config["warmup"])
    repeats = int(config["repeats"])
    atol = float(config["correctness"]["atol"])
    rtol = float(config["correctness"]["rtol"])

    variants = build_variants()
    rows: list[dict[str, Any]] = []

    for sequence_length in sequence_lengths:
        torch.manual_seed(int(config["seed"]))
        shape = (batch_size, heads, sequence_length, head_dim)
        q = torch.randn(shape, device=device, dtype=dtype)
        k = torch.randn(shape, device=device, dtype=dtype)
        v = torch.randn(shape, device=device, dtype=dtype)

        reference = reference_attention(q, k, v, is_causal=False)
        for variant_name in variant_names:
            row: dict[str, Any] = {
                "variant": variant_name,
                "sequence_length": sequence_length,
                "batch_size": batch_size,
                "number_of_heads": heads,
                "head_dim": head_dim,
                "dtype": str(dtype).removeprefix("torch."),
                "device": torch.cuda.get_device_name(device),
                "status": "error",
                "error": None,
            }

            try:
                output, initialization_seconds = timed_first_call(
                    variants[variant_name], q, k, v
                )
                metrics = compare_outputs(output, reference)
                row.update(
                    {
                        "max_abs_error": metrics.max_abs_error,
                        "mean_abs_error": metrics.mean_abs_error,
                        "all_finite": metrics.all_finite,
                        "initialization_seconds": initialization_seconds,
                        "within_tolerance": torch.allclose(
                            output.float(),
                            reference,
                            atol=atol,
                            rtol=rtol,
                        ),
                    }
                )
                del output
                torch.cuda.empty_cache()

                latency = measure_latency(
                    variants[variant_name],
                    q,
                    k,
                    v,
                    warmup=warmup,
                    repeats=repeats,
                )
                peak_memory = measure_peak_memory_bytes(
                    variants[variant_name], q, k, v
                )
                row.update(
                    {
                        "status": "ok",
                        "latency_median_ms": latency.median_ms,
                        "latency_p10_ms": latency.p10_ms,
                        "latency_p90_ms": latency.p90_ms,
                        "peak_memory_mib": peak_memory / (1024**2),
                    }
                )
            except (RuntimeError, torch.OutOfMemoryError) as error:
                row["error"] = f"{type(error).__name__}: {error}"
                torch.cuda.empty_cache()

            rows.append(row)
            print(
                f"N={sequence_length:5d} {variant_name:16s} "
                f"status={row['status']} "
                f"error={row.get('max_abs_error')}"
            )

        del reference, q, k, v
        torch.cuda.empty_cache()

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

    prepare_plot_directory(args.figure_dir)
    plot_successful_results(frame, args.figure_dir)
    print(f"Wrote raw results to {args.output}")
    print(f"Wrote figures to {args.figure_dir}")


if __name__ == "__main__":
    main()
