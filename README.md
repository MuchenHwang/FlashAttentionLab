# FlashAttentionLab

本项目提供可复现的 Attention 实验，用于对比显式生成 Score Matrix 的
Attention、编译器融合以及 Flash Attention。

## 安装

```bash
uv sync
```

## 环境检查

在当前沙箱中运行时，该命令需要访问宿主机的 NVIDIA 设备：

```bash
.venv/bin/python benchmarks/check_environment.py \
  --output results/raw/environment.json
```

## 实验一：Attention 实现对比

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/benchmark_comparison.py \
  --config configs/experiment1.yaml \
  --output results/raw/experiment1_attention.csv \
  --figure-dir results/figures
```

执行一次快速正确性与计时冒烟测试：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/benchmark_comparison.py \
  --sequence-lengths 512 \
  --output results/raw/experiment1_smoke.csv
```

在测量延迟和峰值显存之前，程序会先与 FP32 参考实现进行正确性检查。
失败的配置也会保留在 CSV 中，而不会被直接删除。

## Profiling 分析

以下包装脚本将正常运行延迟测量与 Profiler 运行分开：

```bash
profiling/run_nsys.sh results/raw/nsys_attention \
  .venv/bin/python benchmarks/benchmark_comparison.py \
  --sequence-lengths 512 --variants flash_attention

profiling/run_ncu.sh results/raw/ncu_attention \
  .venv/bin/python benchmarks/benchmark_comparison.py \
  --sequence-lengths 512 --variants flash_attention
```

Nsight Profiling 会引入明显的额外开销，因此其运行时间不能作为最终延迟数据。

汇总 Attention NVTX 标记区域内的 Kernel：

```bash
profiling/summarize_nsys.sh \
  results/raw/nsys_attention.nsys-rep \
  results/processed/nsys_kernels
```

> `summarize_nsys.sh` 会调用 `profiling/summarize_nsys.py`。它先用
> `nvtx_gpu_proj_trace` 把 NVTX 区间投影到 GPU 时间轴，再与 `cuda_gpu_trace`
> 关联，而不是直接使用 `nsys stats --filter-nvtx`：NVTX 事件使用 CPU 时钟，
> 而 GPU Activity 使用 GPU 时钟，两者在 WSL2 上无法直接比较时间区间。

## 实验二：Triton Tile Size 调优

简化版 Triton 实现会在遍历 K/V Block 时，将 Online Softmax 的运行统计量及
输出累加量保存在片上存储中：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/benchmark_tiles.py \
  --config configs/experiment2.yaml \
  --output results/raw/experiment2_tiles.csv
```

Tile Size 扫描会将因资源不足而失败的配置也记录为 CSV 行。寄存器和
Shared Memory 数据来自 Triton 编译后 Kernel 的元数据；Achieved Occupancy
和 Active Warp 指标需要通过 Nsight Compute 采集。

## 实验三：硬件性能分析

仅查看将要执行的 NCU 命令，而不实际运行：

```bash
.venv/bin/python benchmarks/benchmark_profiling.py --dry-run
```

确认 GPU 有足够空闲显存后，运行具有代表性的配置：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/benchmark_profiling.py \
  --config configs/experiment3.yaml
```

脚本会查询当前 NCU 版本支持的指标，将原始 CSV 保存到
`results/raw/profiling/`，并将整理后的宽表写入
`results/processed/experiment3_metrics.csv`。
