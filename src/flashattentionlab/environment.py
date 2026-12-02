"""Collect reproducible GPU and profiler environment information."""

from __future__ import annotations

import importlib.metadata
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch


def _command_output(command: list[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        return {"available": False, "error": str(error)}

    output = (completed.stdout or completed.stderr).strip()
    return {
        "available": completed.returncode == 0,
        "returncode": completed.returncode,
        "version": output.splitlines()[0] if output else None,
        "error": None if completed.returncode == 0 else output,
    }


def _find_profiler(name: str, fallback: str) -> str | None:
    discovered = shutil.which(name)
    if discovered:
        return discovered
    fallback_path = Path(fallback)
    return str(fallback_path) if fallback_path.is_file() else None


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


@dataclass(frozen=True)
class EnvironmentSnapshot:
    python_version: str
    platform: str
    torch_version: str
    torch_cuda_version: str | None
    triton_version: str | None
    cudnn_version: int | None
    cuda_available: bool
    device_count: int
    cuda_devices: list[dict[str, Any]]
    flash_sdp_enabled: bool
    efficient_sdp_enabled: bool
    math_sdp_enabled: bool
    nvidia_smi: dict[str, Any]
    nsys: dict[str, Any]
    ncu: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def collect_environment() -> EnvironmentSnapshot:
    cuda_available = torch.cuda.is_available()
    devices: list[dict[str, Any]] = []

    if cuda_available:
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "compute_capability": list(torch.cuda.get_device_capability(index)),
                    "total_memory_bytes": properties.total_memory,
                }
            )

    nsys_path = _find_profiler("nsys", "/usr/local/cuda/bin/nsys")
    ncu_path = _find_profiler("ncu", "/usr/local/cuda/bin/ncu")

    return EnvironmentSnapshot(
        python_version=str(sys.version.split()[0]),
        platform=str(sys.platform),
        torch_version=str(torch.__version__),
        torch_cuda_version=(
            str(torch.version.cuda) if torch.version.cuda is not None else None
        ),
        triton_version=_distribution_version("triton"),
        cudnn_version=torch.backends.cudnn.version() if cuda_available else None,
        cuda_available=cuda_available,
        device_count=torch.cuda.device_count(),
        cuda_devices=devices,
        flash_sdp_enabled=torch.backends.cuda.flash_sdp_enabled(),
        efficient_sdp_enabled=torch.backends.cuda.mem_efficient_sdp_enabled(),
        math_sdp_enabled=torch.backends.cuda.math_sdp_enabled(),
        nvidia_smi=_command_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,uuid,driver_version,memory.used,memory.total,compute_cap",
                "--format=csv,noheader",
            ]
        ),
        nsys=_command_output([nsys_path, "--version"]) if nsys_path else {
            "available": False,
            "error": "nsys not found",
        },
        ncu=_command_output([ncu_path, "--version"]) if ncu_path else {
            "available": False,
            "error": "ncu not found",
        },
    )
