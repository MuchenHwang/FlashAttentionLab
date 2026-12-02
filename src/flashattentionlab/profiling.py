"""Parsing helpers for Nsight Compute raw CSV output."""

from __future__ import annotations

import csv
import io
import re
from typing import Any


_METRIC_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*__[A-Za-z0-9_.]+$")


def parse_supported_metrics(output: str) -> list[str]:
    metrics: list[str] = []
    for line in output.splitlines():
        token = line.strip().split(maxsplit=1)[0] if line.strip() else ""
        if _METRIC_NAME.match(token):
            metrics.append(token)
    return sorted(set(metrics))


def parse_ncu_csv(output: str) -> list[dict[str, Any]]:
    """Parse the metric table from Nsight Compute's raw CSV output."""
    rows = list(csv.reader(io.StringIO(output)))
    metrics: list[dict[str, Any]] = []
    index = 0

    while index < len(rows):
        row = rows[index]
        if "Metric Name" not in row:
            index += 1
            continue

        metric_column = row.index("Metric Name")
        unit_column = row.index("Metric Unit") if "Metric Unit" in row else None
        value_column = row.index("Metric Value") if "Metric Value" in row else None
        if value_column is None:
            index += 1
            continue

        index += 1
        while index < len(rows):
            metric_row = rows[index]
            if not metric_row or metric_row[0] == "ID":
                break
            if len(metric_row) <= value_column:
                index += 1
                continue

            raw_value = metric_row[value_column].strip().replace(",", "")
            try:
                value: float | str = float(raw_value)
            except ValueError:
                value = raw_value

            metrics.append(
                {
                    "metric": metric_row[metric_column],
                    "unit": metric_row[unit_column] if unit_column is not None else "",
                    "value": value,
                }
            )
            index += 1

    return metrics
