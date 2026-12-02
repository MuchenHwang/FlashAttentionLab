# FlashAttentionLab 实验完整报告

测试日期：2026-12-02

本报告汇总三组实验：Attention 实现对比、自研 Triton Tile 调优，以及
Nsight Compute（NCU）/ Nsight Systems（NSYS）硬件级分析。实验三用于直接
检查 HBM/L2 流量、Occupancy、寄存器与 Shared Memory 资源，并判断
Attention 的实际瓶颈。

## 1. 实验范围与摘要

本版依据 RTX 5070 Laptop GPU、WSL2 环境中的本轮测量结果：

- 实验一比较 Naive Attention、`torch.compile` 和强制使用 Flash Backend
  的 PyTorch SDPA，序列长度为 512 到 8192。
- 实验二在固定的 B=1、H=8、N=2048、D=64 形状上扫描自研 Triton Kernel
  的 `BLOCK_M`、`BLOCK_N` 和 `num_warps`。
- 实验三使用 NCU 测量 4 个官方 FlashAttention Case 和 2 个 Triton Case，
  并补充 Naive/Flash 的 DRAM 流量对照与 NSYS Kernel 时间线。

主要结论：

1. Naive Attention 的完整 Score/Probability 物化会带来二次增长的显存与
   HBM 流量。N=8192 时 Naive 延迟为 50.140 ms，额外峰值显存为
   4144 MiB；官方 Flash 为 7.798 ms 和 16.50 MiB。
2. 同一 Naive 算法经 `torch.compile` 后，N=8192 延迟从 50.140 ms 降至
   6.743 ms，但峰值显存仍为 4144 MiB。该对照说明减少中间张量往返与
   降低完整中间张量的容量需求不是同一件事。
3. NCU 直接测到 Naive 的 DRAM 流量随问题规模显著超线性增长，而 Flash
   与 Triton 在固定 B/H 下接近线性增长。N=2048 时 Naive 为
   380.73 MB，Flash 仅 9.96 MB。
4. Flash 的 L2 流量远高于 DRAM 流量，N=2048 时为 85.0 MB 对
   9.96 MB。K/V 的重复访问大量由 L2 吸收，因此低 DRAM 带宽利用率不能
   单独解释为 Kernel 没有优化好。
5. 官方 Flash 的 255 Registers/Thread 将寄存器条件允许的驻留量限制在
   8 个 Warp/SM，即约 16.7% Occupancy 上限；其约 49 KiB/Block 的
   Shared Memory 同样只允许 2 个 Block。Triton 使用 140 Registers/Thread
   和 25,600 B Shared Memory，实测 Occupancy 更高。
6. 本机不暴露 Tensor Core HMMA 活跃周期计数器，不能直接验证 FA-3/FA-4
   中 Tensor Core 与 Softmax 的细粒度瓶颈迁移，也不能用本机结果复现
   Hopper/Blackwell 数据中心卡的专属硬件优化。

## 2. 实验环境与方法

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU |
| GPU 架构 | GB206，sm_120 |
| GPU 显存 | 8151 MiB |
| SM 数 | 48 |
| 每 SM 最大线程数 | 1536（48 个 Warp） |
| 每 SM 寄存器数 | 64K |
| 每 SM Shared Memory | 128 KB |
| 驱动 | 582.05（Windows）；WSL2 透传库 580.118 |
| CUDA | 13.2 |
| PyTorch | 2.15.0+cu132 |
| Triton | 3.9.0 |
| Nsight Systems | 2025.6.3 |
| Nsight Compute | 2026.2.1 |
| Attention Dtype | FP16 |
| 正确性参考 | FP32 |

CUDA Event 延迟均为预热 10 次后重复 50 次的中位数。峰值显存使用
`torch.cuda.max_memory_allocated()` 测量，表中数值表示本次实现额外分配的
峰值。正确性容差为 `atol=0.02`、`rtol=0.02`。

NCU 与 NSYS 测量的是本轮 RTX 5070/WSL2 产物。工作区中如果仍保留历史
A100 结果文件，应与本报告表格分开使用；历史 CSV 与图片不是本版数据
来源。下文的文件名是本轮结果的预期索引，只有同步本轮输出或重新运行后
才应作为核验依据。

### 2.1 结果可推广范围

RTX 5070 Laptop 是消费级 Blackwell 设备，与 B200/GB200 在显存容量、
Shared Memory、寄存器、缓存和可用指令路径上均不同。

- 本机记录的内存带宽约为 179 GB/s，明显低于 H100/B200。因此本机上
  IO 优化的收益可能被放大，不能把加速比直接外推到数据中心卡。
- 本实验没有验证 TMA、WGMMA、Thread Block Cluster、Tensor Memory 等
  Hopper/Blackwell 数据中心特性。FA-3/FA-4 的硬件专属优化不在本机
  可验证范围内。
- Occupancy 的绝对值依赖每 SM 的寄存器、Shared Memory 和最大 Warp 数，
  不能与论文中的 A100/H100 数值横向比较。

## 3. 实验一：Attention 实现对比

固定参数：B=2、H=8、D=64、FP16、Non-causal。

| N | Naive (ms) | `torch.compile` (ms) | Flash (ms) | Naive/Flash | Compile/Flash | Naive 峰值显存 (MiB) | Compile 峰值显存 (MiB) | Flash 峰值显存 (MiB) | 显存比 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.126 | 0.076 | 0.059 | 2.14× | 1.30× | 49.0 | 49.0 | 1.03 | 47.5× |
| 1024 | 0.666 | 0.181 | 0.160 | 4.17× | 1.13× | 98.0 | 98.0 | 2.06 | 47.5× |
| 2048 | 2.860 | 0.527 | 0.501 | 5.71× | 1.05× | 292.0 | 292.0 | 4.13 | 70.8× |
| 4096 | 13.879 | 1.837 | 1.787 | 7.76× | 1.03× | 1064.0 | 1064.0 | 8.25 | 129.0× |
| 8192 | 50.140 | 6.743 | 7.798 | 6.43× | 0.86× | 4144.0 | 4144.0 | 16.50 | 251.1× |

所有实现均通过正确性检查。最大绝对误差从 N=512 的 `7.05e-4` 降至
N=8192 的 `2.21e-4`。

本轮实验一的预期原始数据文件为 `results/raw/experiment1_attention.csv`。
延迟和显存图应由 §8 的命令基于本轮数据重新生成，不能复用旧环境图片。

### 3.1 观察

Naive 相对 Flash 的延迟优势随序列增长而扩大，从 2.14× 增至 N=4096 的
7.76×；N=8192 时为 6.43×。峰值显存比从 47.5× 增至 251.1×。

Naive 每生成一个完整的 `[B,H,N,N]` Score Matrix，FP16 数据量为
`B*H*N²*2` Byte。N=8192、B=2、H=8 时，单个 Score Matrix 为
1.07 GB，所有 Batch/Head 合计 2.15 GB。Softmax 前后还会产生同形状或
相关的中间数据，因此 4144 MiB 的峰值显存与完整中间张量物化的量级一致。

`torch.compile` 在 N=8192 时比 Naive 快约 7.4×，但两者的峰值显存完全
相同。该结果可以确认融合/内核改写消除了部分时间开销，但不能只凭显存
推断编译后 Kernel 的完整内部结构。显存未下降意味着编译路径仍保留了与
完整中间张量相同量级的峰值容量需求。

Flash 的峰值显存从 1.03 MiB 增至 16.50 MiB，随 N 近似线性增长。
N=8192 时，Flash 比 `torch.compile` 慢约 15%，但显存低 251 倍。
因此不能表述为“FlashAttention 在所有情况下都更快”；更准确的结论是：

> FlashAttention 在本形状的短中序列上与编译路径基本持平，在 N=8192 时
> 略慢，但用低两个数量级的显存换取了相近的时间。

### 3.2 延迟与显存的阶数

N 每翻倍时，Flash 的延迟比值为 2.72、3.14、3.57、4.36，后期接近
N² 算术增长。Naive 的延迟比值为 5.30、4.30、4.85、3.61，明显高于
纯 N² 计算趋势。Naive 除了 `O(N²d)` 的矩阵计算外，还承担 Score/
Probability 的写入与再次读取，这部分 IO 会叠加到总时间上。

Flash 的峰值显存接近 `O(N)`，Naive 的峰值显存接近 `O(N²)`。这是实验一
对“容量需求”和“执行时间”给出的两条独立证据。

## 4. 实验二：Triton Tile Size 调优

实验参数：B=1、H=8、N=2048、D=64、FP16、`num_stages=2`。
18 个 Triton 配置全部成功，均通过 FP32 正确性检查，且没有寄存器溢出。

| BLOCK_M | BLOCK_N | num_warps | 延迟 (ms) | Registers/Thread | Register Spill | Shared Memory | 报告 max_threads |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 32 | 4 | 0.425 | 56 | 0 | 11,264 B | 1024 |
| 16 | 32 | 8 | 0.675 | 55 | 0 | 11,264 B | 1024 |
| 16 | 64 | 4 | 0.384 | 64 | 0 | 20,480 B | 1024 |
| 16 | 64 | 8 | 0.513 | 48 | 0 | 20,480 B | 1024 |
| 16 | 128 | 4 | 0.455 | 98 | 0 | 38,912 B | 512 |
| 16 | 128 | 8 | 0.461 | 68 | 0 | 38,912 B | 896 |
| 32 | 32 | 4 | 0.338 | 80 | 0 | 14,336 B | 768 |
| 32 | 32 | 8 | 0.581 | 78 | 0 | 14,336 B | 768 |
| 32 | 64 | 4 | 0.301 | 96 | 0 | 24,576 B | 640 |
| 32 | 64 | 8 | 0.411 | 75 | 0 | 24,576 B | 768 |
| 32 | 128 | 4 | 0.348 | 122 | 0 | 45,056 B | 512 |
| 32 | 128 | 8 | 0.353 | 80 | 0 | 45,056 B | 768 |
| **64** | **32** | **4** | **0.283** | 105 | 0 | 16,384 B | 512 |
| **64** | **64** | **4** | **0.281** | 140 | 0 | 24,576 B | 384 |
| **64** | **128** | **4** | **0.282** | 206 | 0 | 40,960 B | 256 |
| 64 | 32 | 8 | 0.492 | 120 | 0 | 16,384 B | 512 |
| 64 | 64 | 8 | 0.525 | 154 | 0 | 24,576 B | 384 |
| 64 | 128 | 8 | 0.535 | 198 | 0 | 40,960 B | 256 |
| SDPA Flash 基线 | — | — | 0.267 | — | — | — | — |

`max_threads` 为编译元数据中报告的值，不能单独作为 Occupancy 结论。
Occupancy 的硬件实测见实验三。

本轮实验二的预期原始数据文件为 `results/raw/experiment2_tiles.csv`。
Tile 热力图和资源图应由 §8 的命令重新生成。

### 4.1 BLOCK_M 的影响

在 `num_warps=4` 时，三组 `BLOCK_N` 都呈现“增大 BLOCK_M 后先明显下降、
到 M=64 后趋于饱和”的趋势：

- `BLOCK_N=32`：0.425 → 0.338 → 0.283 ms。
- `BLOCK_N=64`：0.384 → 0.301 → 0.281 ms。
- `BLOCK_N=128`：0.455 → 0.348 → 0.282 ms。

M=16 到 M=64 最多约快 27%，M=32 到 M=64 只再快约 7%。更大的 Query Tile
可减少 Program 数和 K/V 重复消费，但 L2 已吸收了大量重复访问，因此继续
放大 Tile 的 IO 收益递减，并开始受到寄存器和 Shared Memory 限制。

### 4.2 num_warps 的影响

9 组成对配置中，`num_warps=8` 全部慢于 `num_warps=4`：

| 配置 | W=4 (ms) | W=8 (ms) | W=8 相对劣化 |
|---|---:|---:|---:|
| M=16, N=32 | 0.425 | 0.675 | 1.59× |
| M=32, N=32 | 0.338 | 0.581 | 1.72× |
| M=64, N=32 | 0.283 | 0.492 | 1.74× |
| M=16, N=64 | 0.384 | 0.513 | 1.34× |
| M=32, N=64 | 0.301 | 0.411 | 1.36× |
| M=64, N=64 | 0.281 | 0.525 | 1.87× |
| M=16, N=128 | 0.455 | 0.461 | 1.01× |
| M=32, N=128 | 0.348 | 0.353 | 1.02× |
| M=64, N=128 | 0.282 | 0.535 | 1.90× |

一个合理推测是：更多 Warp 增加了 `tl.dot` 后处理、跨 Warp 归约和同步的
固定开销，而每个 Warp 承担的有效工作减少。该解释与趋势一致，但 Triton
编译器内部如何划分 `tl.dot` 工作不能仅凭这组元数据确认，因此不应直接
宣称本 Kernel 完全等价于某一种 Sliced-K 实现。

### 4.3 最优配置与官方实现

扫描范围内 M=64、N=64、W=4 取得最低延迟 0.281 ms；M=64、N=32、W=4
为 0.283 ms，M=64、N=128、W=4 为 0.282 ms，三者在测量波动范围内非常
接近。同形状 SDPA Flash 基线为 0.267 ms，自研 Kernel 慢约 0.014 ms，
相对慢约 5%。

简化 Kernel 与官方实现的差距可能来自 Warp 工作划分、双缓冲、异步搬运、
Softmax 与矩阵乘交错等工程优化。由于没有逐项消融，这些只能视为推测。

## 5. 实验三：NCU/NSYS 硬件级分析

### 5.1 采集目标与方法

NCU 在 `attention_region/` NVTX 区间内采集以下 Case：

- `flash_n0512_d64_b1`
- `flash_n2048_d64_b1`
- `flash_n2048_d128_b1`
- `flash_n4096_d64_b2`
- `triton_n2048_d64_m64n64w4`
- `triton_n4096_d64_m64n64w4`

主要指标包括：

- `dram__bytes.sum`
- `dram__throughput.avg.pct_of_peak_sustained_elapsed`
- `lts__t_bytes.sum`
- `lts__t_sector_hit_rate.pct`
- `sm__throughput.avg.pct_of_peak_sustained_elapsed`
- `sm__warps_active.avg.pct_of_peak_sustained_active`
- `launch__registers_per_thread`
- `launch__shared_mem_per_block`

此外，实验直接对照了 Naive 与 Flash 的 DRAM/L2 流量。Naive 的 N=512、
N=2048 Case 为 B=1、H=8、D=64；N=4096 Case 为 B=2、H=8、D=64。

### 5.2 NCU 实测数据

| Case | 实现 | B | N | D | DRAM | L2 | L2 命中率 | DRAM 带宽利用率 | SM 吞吐 | Achieved Occupancy | Registers/Thread | Shared Memory |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flash_n0512_d64_b1 | Flash | 1 | 512 | 64 | 2.28 MB | 6.25 MB | 61.3% | 17.7% | 61.5% | 8.4% | 255 | 50,176 B |
| flash_n2048_d64_b1 | Flash | 1 | 2048 | 64 | 9.96 MB | 85.0 MB | 87.6% | 6.8% | 82.1% | 14.8% | 255 | 50,176 B |
| flash_n2048_d128_b1 | Flash | 1 | 2048 | 128 | 18.36 MB | 174.1 MB | 86.5% | 6.0% | 76.6% | 8.3% | 255 | 66,560 B |
| flash_n4096_d64_b2 | Flash | 2 | 4096 | 64 | 53.52 MB | 667.8 MB | 92.0% | 5.1% | 90.9% | 16.2% | 255 | 50,176 B |
| triton_n2048_d64_m64n64w4 | Triton | 1 | 2048 | 64 | 9.24 MB | 140.8 MB | 92.4% | 6.3% | 81.2% | 22.6% | 140 | 25,600 B |
| triton_n4096_d64_m64n64w4 | Triton | 1 | 4096 | 64 | 20.61 MB | 553.8 MB | 95.4% | 3.8% | 88.7% | 23.9% | 140 | 25,600 B |

所有 Flash Case 的 `launch__registers_per_thread` 都是 255，已达到当前
编译产物的寄存器上限；Triton Case 为 140。

### 5.3 DRAM 流量：最直接的 IO 证据

先看 Naive 与 Flash 的直接对照：

| N | B | 实现 | DRAM | L2 | DRAM/N | DRAM/(B·H·N) | L2/DRAM |
|---:|---:|---|---:|---:|---:|---:|---:|
| 512 | 1 | Naive | 16.84 MB | 56.88 MB | 32.89 KB | 4.11 KB | 3.38× |
| 512 | 1 | Flash | 2.28 MB | 6.25 MB | 4.45 KB | 0.56 KB | 2.74× |
| 2048 | 1 | Naive | 380.73 MB | 710.36 MB | 185.90 KB | 23.24 KB | 1.87× |
| 2048 | 1 | Flash | 9.96 MB | 85.00 MB | 4.86 KB | 0.61 KB | 8.53× |
| 4096 | 2 | Naive | 1640.62 MB | 3094.14 MB | 400.54 KB | 25.03 KB | 1.89× |
| 4096 | 2 | Flash | 53.52 MB | 667.80 MB | 13.07 KB | 0.82 KB | 12.48× |

表中：

- `DRAM/N` 是每个序列位置、对全部 Batch/Head 求和后的流量，并非真正
  “每 Head、每 Batch”。
- `DRAM/(B·H·N)` 才表示对每 Batch/Head 序列位置归一化后的流量。
- 此处按 NCU 的十进制 MB/KB 口径换算；改用 MiB/KiB 会得到略有差异的
  数值。

Naive 的 DRAM 流量从 N=512 的 16.84 MB 增至 N=2048 的 380.73 MB。
按每序列位置归一化后，流量从 32.89 KB 增至 185.90 KB；按每 Batch/Head
归一化后从 4.11 KB 增至 23.24 KB。这与 Score/Probability 的二次总量
除以 N 后仍呈近似线性增长一致。

N=2048 时 Naive 的 DRAM 为 Flash 的 38.2 倍；N=4096 时为 30.7 倍。
尽管 4096 Case 的 Batch 不同，趋势仍然明确：Naive 随问题规模承担大量
额外 HBM 往返，Flash 的有效 DRAM 流量则保持低得多。

Flash 在 B=1 时，`DRAM/N` 为 4.45–4.86 KB，`DRAM/(B·H·N)` 仅
0.56–0.61 KB。Triton 在 B=1、N=2048/4096 时分别为 4.62/5.15 KB 和
0.58/0.63 KB。N=4096 的官方 Flash Case 使用 B=2，因此其总流量和
`DRAM/N` 约为单 Batch 的两倍，但每 Batch/Head 归一化后仍只有 0.82 KB。

这些数据支持“总 HBM 流量从 Naive 的超线性增长降至近线性增长”，但不能
把 Flash 的实测斜率简单写成严格 `O(Nd)`。实际流量同时受 Tile 大小、
L2 命中、Batch 和 Kernel 选择影响。

### 5.4 L2 流量与 K/V 复用

Flash 的 L2 流量显著高于 DRAM：

- N=512：6.25 MB / 2.28 MB = 2.74×。
- N=2048：85.0 MB / 9.96 MB = 8.53×。
- N=4096、B=2：667.8 MB / 53.52 MB = 12.48×。

若没有 L2 吸收 K/V Block 的重复读取，按 Flash 每 128 个 Query 行遍历
一次全部 K/V 的上界估算，N=2048、B=1、H=8、D=64 的理论搬运量约为：

\[
(N d + \lceil N/128\rceil \cdot 2Nd + Nd) \cdot B H \cdot 2
\approx 71.3\text{ MB}.
\]

实测 DRAM 只有 9.96 MB，而 L2 为 85.0 MB。量级关系说明 K/V 的重复访问
主要发生在 L2 层，没有全部打到 HBM。随着 N 从 512 增至 4096，Flash 的
L2 命中率从 61.3% 升至 92.0%；Triton 在 N=4096 时达到 95.4%。更大的
问题提供了更多跨 Query Block 复用 K/V 的机会。

需要注意，L2 流量与 DRAM 流量是不同层级的测量，不能把二者相加当作
HBM 流量，也不能仅凭 L2 流量推断具体的 K/V 缓存块生命周期。

### 5.5 Occupancy 与片上资源约束

官方 Flash 的 255 Registers/Thread 对应：

\[
\frac{65536}{255 \times 32} \approx 8.03\text{ Warp/SM}
\]

48 个 Warp 是每 SM 的上限，因此寄存器条件给出的 Occupancy 上限约为：

\[
\frac{8}{48} \approx 16.7\%.
\]

Shared Memory 同时给出相近限制。NVTX Kernel traits 显示 Flash 使用
4 Warps/Block：

- d=64：50,176 B/Block，`128 KiB / 50,176 B ≈ 2.61`，最多 2 个
  Block，即约 8 个 Warp，对应 16.7%。
- d=128：66,560 B/Block，最多 1 个 Block，即约 4 个 Warp，对应 8.3%。

实测结果与上述资源边界高度一致：

- d=64、N=2048 的 Occupancy 为 14.8%，低于 16.7% 的上限。
- d=128、N=2048 为 8.3%，与单 Block 的约 8.3% 上限吻合。
- N=4096、B=2 为 16.2%，接近上限。
- N=512 只有 8.4%，更可能受 Block 数不足、尾部 Wave 和负载分配影响。

因此官方 Flash 的低 Occupancy 不能只归因于寄存器；在本 Kernel 中，
寄存器与 Shared Memory 都构成限制，d=128 时 Shared Memory 限制尤其
明显。寄存器分配还存在粒度和调度约束，上述公式给出的是上界，不是精确
的实际驻留数。

Triton 使用 140 Registers/Thread 和 25,600 B Shared Memory：

- 寄存器条件约为 `65536 / (140 × 32) ≈ 14` 个 Warp，即 29.2% 上界。
- Shared Memory 最多允许 5 个 Block，不是首要限制。
- 实测 Occupancy 为 22.6% 和 23.9%，明显高于同形状官方 Flash 的
  14.8%。

这组数据支持“资源使用量会影响 Occupancy”，也解释了为何实验二中
某些更大 Tile 虽然寄存器更多、理论并行度更低，仍可能因单 Block 工作量
和 L2 复用而取得相近延迟。Occupancy 与性能之间不是单调关系。

### 5.6 DRAM 带宽利用率与 SM 吞吐

所有 Case 的 DRAM 带宽利用率只有 3.8%–17.7%，而 SM 吞吐为
61.5%–90.9%。仅看前一列容易误判为“带宽没有成为瓶颈，所以 IO 没问题”；
结合 L2 命中率 61.3%–95.4% 和 L2/DRAM 流量比，更合理的解释是：

1. K/V 的重复访问大量命中 L2。
2. 数据并非全部需要从 HBM 重新读取，因此 DRAM 带宽利用率低。
3. 低 Occupancy 可能让 Kernel 对 L2/Shared Memory 延迟更敏感，但目前
   没有足够的 Warp Stall 指标证明“完全由延迟受限”。
4. SM 吞吐较高说明片上执行管线较忙，但 `sm__throughput` 是聚合指标，
   不能据此单独区分 Tensor Core、Softmax 指数单元或其他管线。

因此可以稳妥地说“DRAM 带宽利用率不是当前主要限制”，不能仅凭这组指标
断言 Attention 已经由某个特定计算单元单独主导。

### 5.7 Tensor Core 指标的缺失

本机 NCU 指标目录中没有
`sm__pipe_tensor_op_hmma_cycles_active` 及相关
`sm__pipe_tensor_op_*` 指标。在约 21 万个可查询指标中没有找到 Tensor Core
HMMA 活跃周期计数器，因此本报告无法直接给出 Tensor Core 利用率。

可以使用 `sm__throughput` 与 `dram__throughput` 作为间接证据：SM 侧
吞吐明显高于 DRAM 侧带宽利用率，说明数据并未把 HBM 带宽打满。但这不能
进一步证明瓶颈一定是 Tensor Core 或 Softmax。要验证 FA-3/FA-4 的细粒度
瓶颈迁移，需要支持相应计数器和指令路径的 Hopper/Blackwell 数据中心卡。

### 5.8 NSYS Kernel 时间线

`profiling/summarize_nsys.sh` 在 attention NVTX 区间内汇总到：

| Kernel | Instances | 总时间 | 平均时间 |
|---|---:|---:|---:|
| `pytorch_flash::flash_fwd_kernel<...>` | 50 | 1,519,405 ns | 30,388.1 ns |

50 个 Instance 与实验一的 `repeats=50` 一致，说明 NVTX 标记覆盖了全部
计时迭代。Kernel traits 中可读到的配置为：

```text
BLOCK_M = 128
BLOCK_N = 128
num_warps = 4
```

这与实验二观察到的“较少 Warp 更合适”方向一致。N=512 的实验一
端到端 Flash 延迟为 0.059 ms，NSYS 记录的纯 Kernel 平均时间为
0.0304 ms。两者来自不同测量上下文，不能直接相减后把全部差额都归为
Launch 开销，但可以说明端到端计时包含明显的 Kernel 外开销。

### 5.9 实验三结论

实验三提供了四条相互独立的证据：

1. **直接 IO 证据**：Naive 的 DRAM 流量远高于 Flash，N=2048 时相差
   38.2×；Flash/Triton 的总流量随问题规模接近线性。
2. **缓存层次证据**：Flash 的 L2 流量远高于 DRAM，命中率随 N 提升，
   说明 K/V 复用主要由 L2 承接。
3. **资源约束证据**：255 Registers/Thread 和约 49 KiB/Block Shared
   Memory 将官方 Flash 的 Occupancy 上界压到约 16.7%；d=128 的 Shared
   Memory 限制进一步将其压到约 8.3%。
4. **时间线证据**：NSYS 抓到官方 Flash Forward Kernel，并显示
   BLOCK_M=128、BLOCK_N=128、num_warps=4 的配置。

这些结果支持“Attention 的优化必须同时考虑算术、HBM/L2 数据搬运和片上
资源”。它们不支持“FlashAttention 在所有形状上都更快”，也不支持仅凭
本机数据验证 FA-3/FA-4 的硬件专属收益。

### 5.10 与预大纲论断的对应关系

| 预大纲位置 | 本报告中的实验证据 | 证据强度 |
|---|---|---|
| 第二部分 §2「IO Complexity」 | Naive/Flash 的 DRAM 与 L2 流量对照；Naive 显著超线性，Flash/Triton 接近线性 | 高，直接测量 |
| 第一部分 §4「存储层次与片上资源」 | L2 命中率、L2/DRAM 流量比、寄存器与 Shared Memory 的 Occupancy 上界 | 高，直接测量加资源推导 |
| 第一部分 §5「Attention 性能瓶颈」 | Naive 的显存、DRAM 流量和延迟随 N 快速上升 | 高，趋势一致 |
| 第三部分 §3「Sliced-K vs Sliced-Q」 | 实验二显示增加 Warp 没有收益，但未取得指令级工作划分 | 中，仅趋势支持 |
| 第五部分 §1「瓶颈迁移」 | SM 吞吐 61.5%–90.9%，DRAM 带宽利用率 3.8%–17.7% | 中，只能排除 HBM 带宽主瓶颈 |
| 第五部分 §3 实验 C「简化版 Tiled Attention」 | 实验二 Tile 调优与实验三 Triton/Flash 资源及流量对照 | 高，直接测量 |
| 第五部分 FA-3/FA-4 硬件专属优化 | 本机未取得 HMMA 指标，也未验证 TMA/WGMMA/Cluster 等路径 | 不足，不能支持硬件专属结论 |

## 6. 综合结论

1. **核心瓶颈包含数据搬运，而不只是算术量。** Naive 与 Flash 的理论
   计算量同为 `O(N²d)`，但 NCU 测得的 DRAM 流量差异可达 30–38 倍。
2. **完整中间张量的物化会同时影响时间和容量。** Naive 在 N=8192 时
   延迟 50.140 ms、显存 4144 MiB；Flash 为 7.798 ms、16.50 MiB。
3. **算子融合不必等同于降低峰值容量。** `torch.compile` 在 N=8192
   加速约 7.4×，但峰值显存与 Naive 相同。
4. **L2 是理解实测 IO 的关键层级。** Flash 的 L2/DRAM 流量比随 N 增长，
   说明 K/V 的重复读取大多被 L2 吸收。
5. **Tile 最优点由片上资源与数据复用共同决定。** 实验二最优配置为
   M=64、N=64、W=4，但 M=64 配其它 N 的延迟几乎相同；更大 Tile 没有
   持续收益。
6. **Occupancy 是资源约束的直接体现。** 官方 Flash 的 255 Registers 与
   约 49 KiB Shared Memory 共同限制了并行驻留；Triton 的 140 Registers
   和 25 KiB Shared Memory 允许更高 Occupancy。
7. **瓶颈迁移只能给出有限结论。** SM 吞吐高而 DRAM 带宽利用率低，说明
   HBM 带宽不是主要限制；本机缺少 Tensor Core HMMA 指标，无法完成
   Tensor Core 与 Softmax 的细粒度归因。

## 7. 表述边界

建议在对外汇报中使用以下表述：

| 可以表述 | 不应表述 |
|---|---|
| FlashAttention 用 251× 更少显存换取与 `torch.compile` 相近的时间 | FlashAttention 在所有情况下都更快 |
| 实测显示 Naive 的 DRAM 流量随规模显著超线性增长，Flash/Triton 接近线性 | Flash 的实测复杂度严格等于 `O(Nd)` |
| 官方 Flash 的 Occupancy 上界约 16.7%，寄存器与 Shared Memory 均构成限制 | Occupancy 完全由寄存器单独决定 |
| L2 吸收了大量 K/V 重复读取，因此 DRAM 带宽利用率低 | 低 DRAM 带宽利用率等于 Kernel 没有优化 |
| 本机可以验证通用 Tiling、IO 与资源权衡思想 | 本机复现了 FA-3/FA-4 的硬件专属优化 |
| SM 吞吐高、DRAM 带宽利用率低，说明 HBM 带宽不是主要限制 | 已证明瓶颈具体位于 Tensor Core 或 Softmax 单元 |

## 8. 复现命令

```bash
cd /home/hmc/FlashAttentionLab

# 环境检查
.venv/bin/python benchmarks/check_environment.py \
  --output results/raw/environment.json

# 实验一
CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/benchmark_comparison.py \
  --config configs/experiment1.yaml \
  --output results/raw/experiment1_attention.csv \
  --figure-dir results/figures

# 实验二
CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/benchmark_tiles.py \
  --config configs/experiment2.yaml \
  --output results/raw/experiment2_tiles.csv

# 实验三
CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/benchmark_profiling.py \
  --config configs/experiment3.yaml

# NSYS 采集与汇总
CUDA_VISIBLE_DEVICES=0 profiling/run_nsys.sh results/raw/nsys_attention \
  .venv/bin/python benchmarks/benchmark_comparison.py \
  --sequence-lengths 512 --variants flash_attention

PYTHON=.venv/bin/python profiling/summarize_nsys.sh \
  results/raw/nsys_attention.nsys-rep \
  results/processed/nsys_kernels
```

### 8.1 数据文件索引

| 文件 | 内容 |
|---|---|
| `results/raw/experiment1_attention.csv` | 实验一原始数据 |
| `results/raw/experiment2_tiles.csv` | 实验二原始数据，含 SDPA 基线 |
| `results/processed/experiment3_metrics.csv` | 实验三整理后的宽表 |
| `results/raw/profiling/*.csv` | 实验三各 Case 的 NCU 原始 CSV |
| `results/processed/nsys_kernels_cuda_gpu_kern_sum.csv` | NVTX 区间内的 Kernel 汇总 |
| `results/figures/experiment1_*.png` | 延迟与显存图 |
| `results/figures/experiment2_*.png` | Tile 热力图与资源图 |
| `results/figures/experiment3_*.png` | DRAM 流量、Occupancy 等图 |

## 9. 局限与后续工作

- 实验二只扫描一个 Shape；实验三的 N、D、B 组合也有限，最优 Tile 不能
  直接外推到其它模型配置。
- Naive/Flash 的 N=4096 对照使用 B=2，而 N=512/2048 的 Naive 与 Flash
  对照使用 B=1。报告同时给出总量与归一化量，避免跨 Batch 直接比较绝对
  数值。
- 每个配置只记录一轮 50 次重复的中位数，没有报告多轮独立实验的置信
  区间。小于约 5% 的差异应谨慎对待。
- NCU 会引入采集开销；NCU 的吞吐和 Occupancy 适合做资源与瓶颈分析，
  不适合替代 CUDA Event 的端到端延迟。
- 本机没有 Tensor Core HMMA 活跃周期计数器，也没有验证 TMA、WGMMA、
  Cluster、Tensor Memory 等数据中心特性。
- 自研 Triton Kernel 只实现了教学级 Forward Attention，没有逐项消融
  双缓冲、异步搬运、Sliced-Q 和 Softmax/矩阵乘交错优化。
- `torch.compile` 只由端到端延迟和峰值显存观察，没有单独用 NCU 拆解其
  底层 Kernel；本报告不推断 Inductor 的具体 Kernel 选择。

## 附录 A：实验三 Profiler 行为与排查

本轮 WSL2 环境中，Profiler 的关键注意事项如下：

1. NCU 的 launch 域指标不在默认 `--query-metrics` 输出中，需要从全量
   指标模式发现并显式补充 `launch__registers_per_thread` 与
   `launch__shared_mem_per_block`。
2. NCU 的 `--nvtx-include` 对 push/pop NVTX Range 应使用
   `attention_region/`，否则可能只匹配 start/end Range。
3. `benchmark_profiling.py` 解析长格式指标行；使用错误的 CSV page
   会让解析结果为空。
4. NSYS 在 WSL2 上使用 `nsys stats --filter-nvtx` 可能受 CPU/GPU 时钟
   对齐影响。本轮改用 `nvtx_gpu_proj_trace` 投影与 `cuda_gpu_trace`
   关联。
5. 如果 NCU 报 `ERR_NVGPUCTRPERM`、NSYS 没有 Kernel Activity，先执行
   `wsl --shutdown` 重启 WSL，使 WSL2 重新同步 Windows 驱动库。
6. Windows 侧需允许访问 GPU 性能计数器。发行版内安装 Linux NVIDIA
   驱动可能与 `/usr/lib/wsl/lib/` 的透传库冲突，不应在 WSL2 内重复安装
   Linux GPU 驱动。
7. GB206 没有暴露
   `sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active`
   时，采集脚本应跳过不支持指标，而不是把空值解释为零利用率。

## 附录 B：本轮实验脚本的验证要点

实验脚本本身也需要经过验证。本轮采集曾遇到以下会改变结论或导致采集失败
的问题：

| 问题 | 影响 | 处理原则 |
|---|---|---|
| NCU 默认指标查询不包含 launch 指标 | 寄存器与 Shared Memory 缺失 | 使用全量指标查询并显式补充 launch 指标 |
| NCU CSV page 与解析器格式不一致 | 整理结果为空 | 保持采集格式与 `parse_ncu_csv` 的输入契约一致 |
| NVTX Range 语法未匹配 push/pop | 没有 Kernel 被采集 | 使用完整 Range 路径并复核命中数 |
| synchronize 在 NVTX Range 外 | Kernel 落在过滤窗口之外 | 将计时同步纳入目标 Range |
| NSYS NVTX 过滤在 WSL2 上为空 | 无法得到 Kernel 汇总 | 使用 GPU Projection 与 CUDA trace 关联 |
| 旧 NSYS SQLite 未强制覆盖 | 统计结果陈旧 | 导出时使用强制覆盖选项 |
| 配置仍请求未暴露的 HMMA 指标 | 脚本可因“指标不支持”失败 | 跳过不支持指标，并在报告中声明 |
