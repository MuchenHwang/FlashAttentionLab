"""Measurement helpers for GPU attention benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from time import perf_counter
from typing import Callable

import torch

AttentionCallable = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]

# NVTX range wrapped around every measured attention call so that Nsight
# Systems can restrict its reports to the attention region.
NVTX_RANGE = "attention_region"


@dataclass(frozen=True)
class LatencyResult:
    median_ms: float
    p10_ms: float
    p90_ms: float


@dataclass(frozen=True)
class ErrorMetrics:
    max_abs_error: float
    mean_abs_error: float
    all_finite: bool


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def measure_latency(
    fn: AttentionCallable,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    warmup: int,
    repeats: int,
) -> LatencyResult:
    """Measure an already-compiled callable with CUDA events."""
    if warmup < 1:
        raise ValueError("warmup must be at least 1")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if q.device.type != "cuda":
        raise RuntimeError("CUDA-event latency measurement requires CUDA tensors")

    samples: list[float] = []
    with torch.inference_mode():
        for _ in range(warmup):
            fn(q, k, v)
        torch.cuda.synchronize(q.device)

        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            torch.cuda.nvtx.range_push(NVTX_RANGE)
            fn(q, k, v)
            torch.cuda.nvtx.range_pop()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))

    samples.sort()
    return LatencyResult(
        median_ms=median(samples),
        p10_ms=_percentile(samples, 0.10),
        p90_ms=_percentile(samples, 0.90),
    )


def measure_peak_memory_bytes(
    fn: AttentionCallable,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> int:
    """Measure additional allocated CUDA memory for one steady-state call."""
    if q.device.type != "cuda":
        raise RuntimeError("CUDA peak-memory measurement requires CUDA tensors")

    torch.cuda.synchronize(q.device)
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated(q.device)
    torch.cuda.reset_peak_memory_stats(q.device)

    with torch.inference_mode():
        output = fn(q, k, v)
        torch.cuda.synchronize(q.device)
        peak = torch.cuda.max_memory_allocated(q.device)

    del output
    return max(0, peak - baseline)


def compare_outputs(actual: torch.Tensor, expected: torch.Tensor) -> ErrorMetrics:
    actual_float = actual.float()
    expected_float = expected.float()
    error = (actual_float - expected_float).abs()
    return ErrorMetrics(
        max_abs_error=error.max().item(),
        mean_abs_error=error.mean().item(),
        all_finite=bool(torch.isfinite(actual_float).all()),
    )


def timed_first_call(
    fn: AttentionCallable,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    """Measure compilation or backend initialization separately from latency."""
    if q.device.type == "cuda":
        torch.cuda.synchronize(q.device)
    start = perf_counter()
    with torch.inference_mode():
        output = fn(q, k, v)
    if q.device.type == "cuda":
        torch.cuda.synchronize(q.device)
    return output, perf_counter() - start
