# Environment Check

Date: 2026-12-02

## Measured Platform

| Item | Measured value |
|---|---|
| GPU | 2 x NVIDIA A100-PCIE-40GB |
| Compute capability | 8.0 |
| GPU memory | 40960 MiB per device |
| NVIDIA driver | 595.91.07 |
| System CUDA Toolkit | 12.4 |
| Python | 3.14.6 in the project virtual environment |
| PyTorch | 2.15.0+cu132 |
| PyTorch CUDA runtime | 13.2 |
| cuDNN | 9.26.0 |
| Triton | 3.9.0 |
| Nsight Systems | 2023.4.4 |
| Nsight Compute | 2024.1.1 |

PyTorch successfully initialized an A100 and reported Compute Capability 8.0.
`torch.backends.cuda.flash_sdp_enabled()` returned `True`.

The PyTorch wheel uses its bundled CUDA 13.2 runtime. The system CUDA 12.4
toolkit is not used to select the PyTorch wheel version.

## Current Availability

At environment-check time, external workloads occupied nearly all memory on
both GPUs:

| GPU | Allocated before experiment |
|---|---:|
| 0 | 40255 MiB of 40960 MiB |
| 1 | 36347 MiB of 40960 MiB |

A forced SDPA Flash Attention probe failed with CUDA out-of-memory while
allocating inputs. This is an availability limitation, not evidence that the
installed Flash backend is unsupported. Performance measurements must wait
until a GPU has enough free memory.

## Experiment Parameters

The default experiment uses Batch Size 2, 8 heads, head dimension 64, FP16,
and sequence lengths 512 through 8192. These shapes fit on a free 40 GiB A100
but may fail on a shared device. If a smaller batch is required, all three
variants for that result series must use the same batch size.

This system has Ampere A100 GPUs. Hopper TMA/WGMMA and Blackwell TMEM/2-CTA
MMA behavior cannot be verified locally.
