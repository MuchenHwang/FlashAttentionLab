# FlashAttention 实验报告

测试日期：2026-12-02

## 1. 实验范围与摘要

本报告基于 NVIDIA A100-PCIE-40GB 上的实际测量，比较以下三种实现：

1. **Naive Attention**：显式生成完整 \(N\times N\) Score Matrix。
2. **自研 Triton FlashAttention**：使用 Tiling 与 Online Softmax，自行实现的
   Flash Attention Forward Kernel。
3. **PyTorch 官方 Flash Attention**：强制选择 SDPA Flash Backend。

实验一中不再使用 `torch.compile`/TorchInductor 作为比较对象。此前观察到
Inductor 会把 Naive Attention 改写为内置 Flash Attention，使实验结果无法
区分“普通编译器融合”和“Flash Attention 算法”。本轮改为直接比较自研
Triton Kernel 与官方实现。

主要结论：

- Naive Attention 的显存和延迟随 \(N\) 快速增加，N=8192 时额外峰值显存约
  4.0 GiB，延迟达到 14.43 ms。
- 自研 Triton 与官方 Flash Attention 都避免了完整 \(N\times N\) 中间矩阵，
  显存从 MiB 到十几 MiB 增长。
- 在 N=2048、B=1、H=8、D=64 的 Tile 实验中，自研 Kernel 最优配置为
  `BLOCK_M=64, BLOCK_N=64, num_warps=4`，延迟约 0.117 ms，仅比官方 Flash
  Attention 的 0.114 ms 慢约 2.7%，两者基本处于同一性能量级。
- 在更长序列的 B=2 实验中，自研 Kernel 在 N=4096/8192 分别比官方实现慢约
  14.2% 和 10.5%。两者算法相同，但 Tile、流水线、Warp 分配和 Kernel
  工程优化仍存在差异。

## 2. 实验环境

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA A100-PCIE-40GB，Compute Capability 8.0 |
| GPU 显存 | 40960 MiB |
| Driver | 595.91.07 |
| PyTorch | 2.15.0+cu132 |
| PyTorch CUDA Runtime | 13.2 |
| Triton | 3.9.0 |
| Python | 3.14.6 |
| Attention Dtype | FP16 |
| Reference | FP32 |

延迟使用 CUDA Event 测量，预热后重复 50 次并报告中位数。峰值显存使用
`torch.cuda.max_memory_allocated()` 测量。所有成功配置均先与 FP32
参考实现比较，误差均在设定容差内。

测试使用共享 A100。外部进程持续占用部分显存和少量计算资源，因此绝对
延迟会受共享负载影响，尤其是小于 0.2 ms 的差异不宜视为稳定的跨平台性能结论。

## 3. 实验一：Naive 与两种 FlashAttention

固定参数：Batch Size 2、8 个 Head、Head Dimension 64、FP16、Non-causal。

自研 Triton 使用：

```text
BLOCK_M = 64
BLOCK_N = 64
num_warps = 4
num_stages = 2
```

| N | Naive (ms) | 自研 Triton (ms) | 官方 Flash (ms) | Naive 显存 | 自研显存 | 官方显存 |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.111 | 0.074 | 0.060 | 25.1 MiB | 1.0 MiB | 1.0 MiB |
| 1024 | 0.345 | 0.111 | 0.113 | 74.1 MiB | 2.0 MiB | 2.1 MiB |
| 2048 | 1.222 | 0.256 | 0.260 | 268.1 MiB | 4.0 MiB | 4.1 MiB |
| 4096 | 3.809 | 0.523 | 0.458 | 1040.1 MiB | 8.0 MiB | 8.3 MiB |
| 8192 | 14.433 | 2.076 | 1.879 | 4120.1 MiB | 16.0 MiB | 16.5 MiB |

完整数据见
[experiment1_attention.csv](results/raw/experiment1_attention.csv)。

![实验一延迟](results/figures/experiment1_latency.png)

![实验一峰值显存](results/figures/experiment1_memory.png)

### 3.1 Naive Attention 的 IO 与中间矩阵成本

Naive Attention 显式生成：

\[
B\times H\times N\times N
\]

的 Score Matrix。B=2、H=8、N=8192、FP16 时，仅一个完整 Score Matrix
就占：

\[
2\times 8\times 8192^2\times 2\text{ bytes}
= 2\text{ GiB}
\]

由于缩放、Softmax 等步骤还会产生额外中间张量，实测额外峰值显存达到
4120.1 MiB。N 从 512 增加到 8192 时，Naive 延迟从 0.111 ms 增至
14.433 ms，约为 130 倍，远高于序列长度增加的 16 倍。

这说明 Naive 的问题不是单纯的矩阵乘法数量，而是完整中间矩阵的生成、
写回和再次读取。

### 3.2 Flash Attention 的显存收益

自研 Triton 和官方 Flash Attention 都仅分配 Query、Key、Value、Output
以及 Block 级临时数据，没有完整 \(N\times N\) 中间矩阵。

- N=8192 时，Naive 额外显存约 4120.1 MiB。
- 自研 Triton 为 16.0 MiB。
- 官方 Flash Attention 为 16.5 MiB。

这表明 Tiling 与 Online Softmax 已实际消除 \(O(N^2)\) 级显存物化。
峰值显存随 N 近似线性增长，符合 \(O(Nd)\) 的工作集特征。

### 3.3 两种 FlashAttention 的延迟比较

在 N=1024、2048 时，自研 Triton 与官方 Flash 非常接近：

- N=1024：0.111 ms 对 0.113 ms。
- N=2048：0.256 ms 对 0.260 ms。

在 N=512 时，自研 Kernel 为 0.074 ms，官方实现为 0.060 ms，差距约
22%。在 N=4096、8192 时，自研分别为 0.523、2.076 ms，官方分别为
0.458、1.879 ms，差距约为 14.2% 和 10.5%。

因此不能简单说“自研 Kernel 与官方一样快”，更准确的结论是：

> 两者在同一算法框架和合适 Tile 下可以达到相近性能，但官方 Kernel
> 在长序列和部分短序列上仍具有明显的工程优化优势。

## 4. 为什么自研 Triton 与官方 FlashAttention 能够接近

### 4.1 两者采用相同的核心算法

两个实现都执行：

1. 将一个 Query Block 加载到片上存储。
2. 按 Block 遍历 K/V。
3. 计算局部 \(QK^T\)。
4. 用运行最大值和指数和执行 Online Softmax。
5. 累积未归一化输出。
6. 最终执行 \(O=A/l\) 并写回。

因此二者的计算复杂度仍为 \(O(N^2d)\)，主要优化都集中在减少 HBM 与片上
存储之间的数据搬运，而不是消除二次计算。

### 4.2 两者都不物化完整 Score Matrix

Block 级 Score 只需存在于寄存器和 Shared Memory 中，Softmax 统计量
只需保存长度与 Query Block 行数相当的 \(m\)、\(l\) 和输出累加器。
这解释了两种实现接近的峰值显存。

### 4.3 Tile 配置适合实验形状

实验二在 N=2048、B=1、H=8、D=64 下得到的最优配置正是
`M=64, N=64, W=4`。实验一自研 Kernel 使用相同配置，因此在其调优范围内
具有较好的数据复用和循环效率。

官方实现通常包含与具体 GPU、Shape 和 Head Dimension 相关的 Kernel
选择与调度策略。在 N=4096/8192 时，固定 Tile 的自研实现不再一定是当前
形状的最优配置，官方实现则能保持更好的多阶段执行与资源平衡。

### 4.4 长序列差距的合理原因

自研 Kernel 仍是教学级简化实现：

- 每个 Query Block 只在 K/V 维度顺序循环。
- 固定 `num_stages=2`，没有进行跨形状自动调优。
- 没有官方实现中的完整 Warp 工作划分和跨阶段调度设计。
- 没有使用针对长序列进一步优化的 Split-K 或其他并行策略。
- 未进行按输入形状选择 Tile 的自适应策略。

因此，当序列增长、K/V 循环次数增加时，官方 Kernel 在流水线、调度和资源
利用上的优势更容易体现。

由于 Nsight Compute 性能计数器权限不足，本报告无法进一步量化这些差异
究竟来自 Occupancy、Warp Stall、Shared Memory 吞吐还是指令级调度，
上述工程差异应视为基于实现结构的解释，而不是未经测量的唯一结论。

### 4.5 短序列差距的合理原因

N=512 时两种实现只相差约 0.014 ms，绝对差距很小。该量级更容易受到：

- Kernel Launch 和 Python 调用开销。
- Program 数量及尾部 Wave 利用情况。
- 共享 GPU 外部负载。
- 仅 50 次重复的测量波动。

因此短序列百分比差异不宜直接外推到其他 GPU。

## 5. 实验二：Tile Size 调优

实验参数：B=1、H=8、N=2048、D=64、FP16、`num_stages=2`。
18 个合法 Tile 配置全部成功并通过 FP32 正确性检查，没有寄存器溢出。

完整数据见
[experiment2_tiles.csv](results/raw/experiment2_tiles.csv)。

| BLOCK_M | BLOCK_N | num_warps | 延迟 (ms) | Registers/Thread | Shared Memory |
|---:|---:|---:|---:|---:|---:|
| 16 | 32 | 4 | 0.400 | 56 | 11,264 B |
| 16 | 32 | 8 | 0.603 | 48 | 11,264 B |
| 32 | 64 | 4 | 0.146 | 96 | 24,576 B |
| 64 | 64 | 4 | **0.117** | 150 | 24,576 B |
| 64 | 128 | 4 | 0.124 | 185 | 40,960 B |
| 64 | 64 | 8 | 0.225 | 140 | 24,576 B |
| SDPA Flash 基线 | - | - | 0.114 | - | - |

![实验二 Tile 延迟](results/figures/experiment2_latency_heatmap.png)

![实验二资源占用](results/figures/experiment2_tile_resources.png)

![实验二最优与最差配置](results/figures/experiment2_best_worst.png)

### 5.1 BLOCK_M 的影响

在 `num_warps=4` 时，增大 `BLOCK_M` 通常能降低延迟：

- `BLOCK_N=32`：0.400 ms → 0.194 ms → 0.132 ms。
- `BLOCK_N=64`：0.325 ms → 0.146 ms → 0.117 ms。
- `BLOCK_N=128`：0.323 ms → 0.147 ms → 0.124 ms。

较大的 Query Tile 提高了 Q 数据复用，减少了 K/V Block 循环和 Program
调度次数，因此 M=64 明显优于 M=16。

### 5.2 BLOCK_N 的影响

在 M=64 时：

- N=32：0.132 ms，使用 126 个寄存器、16 KiB Shared Memory。
- N=64：0.117 ms，使用 150 个寄存器、24 KiB Shared Memory。
- N=128：0.124 ms，使用 185 个寄存器、40 KiB Shared Memory。

N 从 32 增至 64 时，数据复用和矩阵乘效率提升，延迟下降。继续增至 128
后，资源占用明显增加，延迟反而略有上升。

这说明 Tile Size 的优化本质是数据复用、指令效率和片上资源之间的权衡。

### 5.3 num_warps 的影响

在本组测试中，`num_warps=8` 的所有配置都慢于对应的
`num_warps=4` 配置。最优配置 M=64、N=64、W=8 的延迟为 0.225 ms，
也明显慢于 W=4 的 0.117 ms。

更多 Warp 不等于更高性能。当前 Tile 下，更多 Warp 可能增加调度和同步
开销，同时降低每个 Warp 的有效工作量。确切的 Occupancy 和 Stall 原因
需要 Nsight Compute 数据才能确认。

### 5.4 最优配置与官方实现

自研 Kernel 的最优配置为 M=64、N=64、W=4，延迟 0.117 ms。
同形状官方 SDPA Flash 为 0.114 ms，官方实现约快 2.7%。

这一差距处于共享 GPU 测量波动范围内，可以作为“性能基本接近”的证据，
但不能声称自研实现已经普遍达到或超过官方 Kernel。

## 6. 总体结论

1. **Naive Attention 的主要问题包括完整中间矩阵的物化与数据搬运。**
   N=8192 时额外显存约 4.0 GiB，延迟约 14.43 ms。

2. **自研 Triton FlashAttention 成功实现了 IO-Aware 的核心思想。**
   它使用 Tiling 和 Online Softmax，消除了完整 Score Matrix，N=8192 时
   额外显存仅约 16 MiB。

3. **相同算法可以带来相近性能，但 Kernel 工程实现仍决定长序列效率。**
   N=2048 时自研实现与官方实现只差约 2.7%；N=4096/8192 时官方实现分别
   快约 14.2%/10.5%。

4. **Tile Size 存在明确的最优点。**
   测试范围内 M=64、N=64、W=4 最优。更小的 Tile 增加循环和调度开销，
   更大的 Tile 增加寄存器和 Shared Memory 压力，更多 Warp 也不一定更快。

5. **不能只根据延迟判断 FlashAttention 是否有效。**
   本实验同时使用峰值显存、FP32 正确性误差和 Kernel Tile 资源数据。
   Naive 与 Flash 的显存差异直接证明了完整中间矩阵是否被物化。

## 7. 局限与后续工作

- Nsight Compute 因 `ERR_NVGPUCTRPERM` 无法访问硬件性能计数器，尚未获得
  DRAM Read/Write Bytes、L2 Hit Rate、Achieved Occupancy、Active Warps
  和 Tensor Core 利用率。
- 尚未取得 Nsight Systems Kernel 时间线，因此没有统计 Kernel Launch 数量。
- 实验一的自研 Kernel 使用固定 Tile 配置；实验二只在 N=2048 上进行了
  Tile 扫描。更长序列可能需要不同的最优 Tile。
- 实验二使用简化 Triton Kernel，结果不能等同于官方 FlashAttention 的
  全功能实现。
- GPU 为共享环境，外部进程会引入测量波动。小于约 3% 的延迟差异需要更多
  重复实验才能稳定区分。
- 获取性能计数器权限后，应进一步分析长序列下自研与官方实现的 DRAM 流量、
  Occupancy 和 Warp Stall 差异。
