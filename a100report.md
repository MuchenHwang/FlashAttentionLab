# FlashAttentionLab：RTX 5070 Laptop 与 A100 实验报告

报告日期：2026-12-04

## 摘要

本报告对比实验 1 和实验 2 在两套 GPU 上的结果：

- 旧结果：NVIDIA GeForce RTX 5070 Laptop GPU，sm_120，8 GB 显存。
- 新结果：NVIDIA A100-PCIE-40GB，sm_80，40 GB 显存。

两次运行使用同一套实验代码、相同的输入规模、数据精度、预热次数和重复次数。
旧结果来自现有 `results/`，新结果来自本轮重新生成的 `results-a100/`。

核心结论如下：

1. **A100 提高了执行速度，但没有改变 Attention 实现的性能排序。**
   实验 1 在 N=8192 时，A100 对 naive、fused_naive、flash_attention
   分别加速 3.79×、3.59×、3.69×；A100 上 naive 仍比 Flash 慢 7.78×，
   与 RTX 5070 Laptop 上的 8.00× 非常接近。
2. **显存结论几乎不依赖 GPU 型号。**
   naive 和 fused_naive 仍近似按 N² 增长，Flash 仍近似按 N 增长。
   N=8192 时，两套硬件上 Flash 都仅使用 16.50 MiB 额外峰值显存；naive
   在 RTX 5070 上为 4144 MiB，在 A100 上为 4120.1 MiB。
3. **实验 2 的绝对加速小于实验 1 的长序列加速。**
   18 个 Triton 配置在 A100 上相对 RTX 5070 的加速范围为
   1.04×–1.65×，中位数为 1.28×。固定 N=2048 的 tile 扫描没有表现出
   实验 1 长序列上约 3.6–3.8× 的跨硬件加速。
4. **最优 tile 在两套硬件上相同，但优势幅度发生变化。**
   两套硬件的最优配置都是 `BLOCK_M=64, BLOCK_N=64, num_warps=4`。
   RTX 5070 上前三名差异不足 0.7%，A100 上第一名比第二名快约 7.3%，
   tile 选择的收益更明确。
5. **自研 Triton 与 SDPA Flash 的相对位置发生翻转。**
   RTX 5070 上，最优 Triton 配置比 SDPA Flash 慢 5.04%；
   A100 上，最优 Triton 配置比 SDPA Flash 快 4.47%。
   这是本报告中差异最明显、但也最依赖具体 kernel 编译结果的现象。

## 1. 实验口径与硬件环境

### 1.1 测量方法

| 项目 | 实验 1 | 实验 2 |
|---|---|---|
| 输入形状 | B=2, H=8, D=64 | B=1, H=8, D=64 |
| 序列长度 | 512、1024、2048、4096、8192 | 2048 |
| 数据类型 | FP16 | FP16 |
| 因果掩码 | 否 | 否 |
| 预热次数 | 10 | 10 |
| 重复次数 | 50 | 50 |
| 延迟指标 | CUDA Event 中位数 | CUDA Event 中位数 |
| 正确性参考 | FP32，`atol=rtol=0.02` | FP32，`atol=rtol=0.02` |

实验 1 比较三个变体：

- `naive`：普通 PyTorch 实现，显式生成完整的 N×N score/probability 矩阵。
- `fused_naive`：关闭 Inductor attention pattern matching 后的
  `torch.compile` 版本，只融合算子，不引入 Flash 分块。
- `flash_attention`：强制使用 PyTorch SDPA 的 Flash Attention backend。

实验 2 扫描 `BLOCK_M={16,32,64}`、`BLOCK_N={32,64,128}` 和
`num_warps={4,8}`，共 18 个 Triton 配置，并附带同形状 SDPA Flash
基线。

### 1.2 硬件与软件

| 项目 | RTX 5070 Laptop | A100-PCIE-40GB |
|---|---:|---:|
| 计算能力 | sm_120 | sm_80 |
| 显存 | 8 GB | 40 GB |
| SM 数 | 48 | 108 |
| 每 SM 最大线程数 | 1536 | 2048 |
| 每 SM 寄存器数 | 65,536 | 65,536 |
| 每 SM Shared Memory | 128 KiB | 约 164 KiB |
| 报告驱动 | 582.05 | 595.91.07 |
| Python | 3.14.3 | 3.14.6 |
| PyTorch | 2.15.0+cu132 | 2.15.0+cu132 |
| CUDA | 13.2 | 13.2 |
| Triton | 3.9.0 | 3.9.0 |

RTX 5070 的规格来自现有实验报告和
`results/raw/experiment2_environment.yaml`。A100 的 SM 数、Shared Memory
和寄存器容量来自本轮 `torch.cuda.get_device_properties()` 输出。

两次实验的 PyTorch、CUDA、Triton 主版本相同，但 Python 小版本和 GPU
驱动不同。因此，本报告讨论的是“这两套实际运行环境”的差异，不把全部
差异严格归因于 GPU 架构本身。

### 1.3 数据来源说明

本报告使用的数据文件为：

- 旧实验 1：[`results/raw/experiment1_attention.csv`](results/raw/experiment1_attention.csv)
- 旧实验 2：[`results/raw/experiment2_tiles.csv`](results/raw/experiment2_tiles.csv)
- 新实验 1：[`results-a100/raw/experiment1_attention.csv`](results-a100/raw/experiment1_attention.csv)
- 新实验 2：[`results-a100/raw/experiment2_tiles.csv`](results-a100/raw/experiment2_tiles.csv)

需要注意，当前仓库中的
`results/raw/experiment1_environment.yaml` 记录的是 A100，与实验 1 CSV
的 `device` 列所记录的 RTX 5070 Laptop 不一致。因此，本报告判断旧实验 1
的硬件身份时，以逐行 CSV 和现有实验报告为准，不把该 YAML 的环境字段
作为旧硬件证据。旧实验 2 的环境 YAML 与 CSV 均记录为 RTX 5070，未发现
同类冲突。

## 2. 实验 1：Attention 三种实现

### 2.1 延迟

下表中的“加速”指同一配置下 `RTX 5070 延迟 / A100 延迟`。

| N | 实现 | RTX 5070 (ms) | A100 (ms) | A100 加速 |
|---:|---|---:|---:|---:|
| 512 | naive | 0.1213 | 0.1106 | 1.10× |
| 512 | fused_naive | 0.1035 | 0.1034 | 1.00× |
| 512 | flash_attention | 0.0602 | 0.0604 | 1.00× |
| 1024 | naive | 0.6614 | 0.3441 | 1.92× |
| 1024 | fused_naive | 0.4146 | 0.3502 | 1.18× |
| 1024 | flash_attention | 0.1834 | 0.1116 | 1.64× |
| 2048 | naive | 2.8001 | 1.2216 | 2.29× |
| 2048 | fused_naive | 1.9275 | 1.1008 | 1.75× |
| 2048 | flash_attention | 0.5752 | 0.2621 | 2.19× |
| 4096 | naive | 12.6484 | 3.4079 | 3.71× |
| 4096 | fused_naive | 7.8108 | 2.2584 | 3.46× |
| 4096 | flash_attention | 1.8211 | 0.5069 | 3.59× |
| 8192 | naive | 54.8927 | 14.4850 | 3.79× |
| 8192 | fused_naive | 34.9562 | 9.7265 | 3.59× |
| 8192 | flash_attention | 6.8653 | 1.8621 | 3.69× |

![实验 1 延迟：RTX 5070 Laptop](results/figures/experiment1_latency.png)

![实验 1 延迟：A100](results-a100/figures/experiment1_latency.png)

### 2.2 同硬件内部的相对收益

| N | 硬件 | naive / fused_naive | naive / flash | fused_naive / flash |
|---:|---|---:|---:|---:|
| 512 | RTX 5070 | 1.17× | 2.02× | 1.72× |
| 512 | A100 | 1.07× | 1.83× | 1.71× |
| 1024 | RTX 5070 | 1.60× | 3.61× | 2.26× |
| 1024 | A100 | 0.98× | 3.08× | 3.14× |
| 2048 | RTX 5070 | 1.45× | 4.87× | 3.35× |
| 2048 | A100 | 1.11× | 4.66× | 4.20× |
| 4096 | RTX 5070 | 1.62× | 6.95× | 4.29× |
| 4096 | A100 | 1.51× | 6.72× | 4.46× |
| 8192 | RTX 5070 | 1.57× | 8.00× | 5.09× |
| 8192 | A100 | 1.49× | 7.78× | 5.22× |

主要观察：

1. **短序列几乎没有跨硬件收益。**
   N=512 时，三种实现的 A100 加速均约为 1.00×–1.10×。这说明该规模下
   实测延迟主要受到固定的启动、调度和内存分配等开销影响，A100 的额外
   SM、带宽和缓存没有形成明显的端到端收益。
2. **长序列的跨硬件加速明显。**
   N=4096 和 N=8192 时，三种实现的 A100 加速集中在 3.46×–3.79×。
   长序列有更多可并行的计算与内存访问，能够更充分地利用 A100 资源。
3. **Flash 相对 naive 的优势没有因 A100 而消失。**
   N=8192 时，RTX 5070 上 naive/Flash 为 8.00×，A100 上为 7.78×；
   两者非常接近。这说明避免物化完整 N×N 中间矩阵的算法收益具有较好的
   跨硬件稳定性，而不是只在低带宽消费级 GPU 上成立的偶然结果。
4. **fused_naive 的收益对编译结果更敏感。**
   A100 的 N=1024 点出现一个明显差异：fused_naive 为 0.3502 ms，
   略慢于 naive 的 0.3441 ms；RTX 5070 上同一位置则是融合版本快 1.60×。
   N=2048 和 N=4096 上，A100 的融合收益也低于 RTX 5070。
   CSV 只能证明该现象存在，不能单独确定它是 Inductor kernel 选择、
   设备代码生成还是某个具体 kernel 的调度差异造成的。

### 2.3 峰值显存

下表中的显存是“相对调用前额外分配的峰值”，不是整张 GPU 的显存占用。

| N | 实现 | RTX 5070 (MiB) | A100 (MiB) | 两套硬件差异 |
|---:|---|---:|---:|---:|
| 512 | naive | 49.000 | 25.125 | -23.875 |
| 512 | fused_naive | 41.000 | 17.125 | -23.875 |
| 512 | flash_attention | 1.032 | 1.032 | 0 |
| 1024 | naive | 98.000 | 74.125 | -23.875 |
| 1024 | fused_naive | 66.000 | 42.125 | -23.875 |
| 1024 | flash_attention | 2.063 | 2.063 | 0 |
| 2048 | naive | 292.000 | 268.125 | -23.875 |
| 2048 | fused_naive | 164.000 | 140.125 | -23.875 |
| 2048 | flash_attention | 4.126 | 4.126 | 0 |
| 4096 | naive | 1064.000 | 1040.125 | -23.875 |
| 4096 | fused_naive | 552.000 | 528.125 | -23.875 |
| 4096 | flash_attention | 8.251 | 8.251 | 0 |
| 8192 | naive | 4144.000 | 4120.125 | -23.875 |
| 8192 | fused_naive | 2096.000 | 2072.125 | -23.875 |
| 8192 | flash_attention | 16.501 | 16.501 | 0 |

![实验 1 峰值显存：RTX 5070 Laptop](results/figures/experiment1_memory.png)

![实验 1 峰值显存：A100](results-a100/figures/experiment1_memory.png)

主要观察：

1. **N² 与 N 的增长关系在两套硬件上都成立。**
   在 N≥2048 的区间，naive 每翻倍一次，RTX 5070 上峰值显存增长
   3.64×、3.89×，A100 上增长 3.88×、3.96×；fused_naive 也接近 4×，
   而 Flash 在两次翻倍中都接近 2×。GPU 换为 A100 没有改变三者的显存
   增长阶数。
2. **A100 上 naive/fused_naive 的峰值比 RTX 5070 低固定约
   23.875 MiB。**
   该偏移不随 N 变化，而 Flash 在两套硬件上的数值完全相同。这说明差异
   更可能来自 PyTorch/CUDA allocator、temporary workspace 或运行时上下文
   的固定容量差，而不是 Attention 中间矩阵规模的改变。
3. **naive 与 fused_naive 的显存差保持为 N² 量级。**
   两套硬件都呈 8、32、128、512、2048 MiB 的差值。这意味着
   fused_naive 虽然减少了部分中间张量并存的时间，但仍保留了完整
   N×N 数据路径的容量需求。
4. **Flash 的跨硬件一致性最强。**
   N=8192 时两套硬件都是 16.50 MiB，naive/Flash 显存比分别为
   251.1× 和 249.7×。因此，“Flash 将显存需求从 N² 降到近似 N”
   是两种硬件共同支持、且可直接由数据验证的结论。

## 3. 实验 2：Triton Tile Size 扫描

### 3.1 全部配置对比

“A100 加速”同样是同一 tile 配置下 `RTX 5070 延迟 / A100 延迟`。

| BLOCK_M | BLOCK_N | W | RTX 5070 (ms) | A100 (ms) | A100 加速 |
|---:|---:|---:|---:|---:|---:|
| 16 | 32 | 4 | 0.4250 | 0.4055 | 1.05× |
| 16 | 32 | 8 | 0.6755 | 0.6083 | 1.11× |
| 16 | 64 | 4 | 0.3841 | 0.3297 | 1.16× |
| 16 | 64 | 8 | 0.5131 | 0.4465 | 1.15× |
| 16 | 128 | 4 | 0.4549 | 0.3287 | 1.38× |
| 16 | 128 | 8 | 0.4608 | 0.3686 | 1.25× |
| 32 | 32 | 4 | 0.3376 | 0.3133 | 1.08× |
| 32 | 32 | 8 | 0.5808 | 0.5478 | 1.06× |
| 32 | 64 | 4 | 0.3014 | 0.2304 | 1.31× |
| 32 | 64 | 8 | 0.4112 | 0.3942 | 1.04× |
| 32 | 128 | 4 | 0.3479 | 0.2304 | 1.51× |
| 32 | 128 | 8 | 0.3535 | 0.2877 | 1.23× |
| 64 | 32 | 4 | 0.2825 | 0.2028 | 1.39× |
| 64 | 32 | 8 | 0.4919 | 0.3574 | 1.38× |
| 64 | 64 | 4 | **0.2805** | **0.1751** | **1.60×** |
| 64 | 64 | 8 | 0.5247 | 0.3697 | 1.42× |
| 64 | 128 | 4 | 0.2820 | 0.1889 | 1.49× |
| 64 | 128 | 8 | 0.5347 | 0.3241 | 1.65× |
| SDPA Flash 基线 | — | — | 0.2671 | 0.1833 | 1.46× |

18 个 Triton 配置全部成功，均通过正确性检查，且两套硬件上均无寄存器
spill。

### 3.2 最优配置与基线

| 硬件 | 最优 Triton (ms) | 次优 Triton (ms) | SDPA Flash (ms) | Triton 相对基线 |
|---|---:|---:|---:|---:|
| RTX 5070 | 0.2805 (`M64/N64/W4`) | 0.2820 (`M64/N128/W4`) | 0.2671 | 慢 5.04% |
| A100 | 0.1751 (`M64/N64/W4`) | 0.1889 (`M64/N128/W4`) | 0.1833 | 快 4.47% |

A100 上最优配置的 p10/p90 为 0.1741/0.1773 ms，SDPA Flash 基线的
p10/p90 为 0.1823/0.1857 ms；两者在本次测量中分布没有交叠。
RTX 5070 上，最优 Triton 的 p10/p90 为 0.2684/0.3126 ms，
SDPA Flash 为 0.2510/0.2767 ms，Triton 的中位数和上尾都更慢。

因此，A100 上“自研 Triton 快于基线”是本次数据支持的结果，但不应
外推为所有形状、所有 Triton 配置都优于官方 SDPA。

![实验 2 Tile 延迟热力图：RTX 5070 Laptop](results/figures/experiment2_latency_heatmap.png)

![实验 2 Tile 延迟热力图：A100](results-a100/figures/experiment2_latency_heatmap.png)

### 3.3 BLOCK_M 的趋势

在两套硬件上，较大的 `BLOCK_M` 总体都能降低延迟：

| `BLOCK_N` | 硬件 | M=16 最快 (ms) | M=32 最快 (ms) | M=64 最快 (ms) |
|---:|---|---:|---:|---:|
| 32 | RTX 5070 | 0.4250 | 0.3376 | 0.2825 |
| 32 | A100 | 0.4055 | 0.3133 | 0.2028 |
| 64 | RTX 5070 | 0.3841 | 0.3014 | 0.2805 |
| 64 | A100 | 0.3297 | 0.2304 | 0.1751 |
| 128 | RTX 5070 | 0.4549 | 0.3479 | 0.2820 |
| 128 | A100 | 0.3287 | 0.2304 | 0.1889 |

共同趋势是：M=16 到 M=32、M=32 到 M=64 都会降低延迟，说明更大的
Query tile 能减少重复读取和程序数量。不同点在于 A100 上 M=32→M=64
的改善仍较明显，而 RTX 5070 上 M=64 的三个 `BLOCK_N` 配置已经收敛到
0.2805–0.2825 ms。

这不表示“越大越好”：M=64、`BLOCK_N=128` 的寄存器和 Shared Memory
占用较高，A100 上也没有超过 M=64、`BLOCK_N=64`。

### 3.4 num_warps 的影响

9 组相同 tile 的配对中，`num_warps=8` 在两套硬件上都慢于
`num_warps=4`：

| BLOCK_M | BLOCK_N | RTX 5070 W8/W4 | A100 W8/W4 |
|---:|---:|---:|---:|
| 16 | 32 | 1.59× | 1.50× |
| 16 | 64 | 1.34× | 1.35× |
| 16 | 128 | 1.01× | 1.12× |
| 32 | 32 | 1.72× | 1.75× |
| 32 | 64 | 1.36× | 1.71× |
| 32 | 128 | 1.02× | 1.25× |
| 64 | 32 | 1.74× | 1.76× |
| 64 | 64 | 1.87× | 2.11× |
| 64 | 128 | 1.90× | 1.72× |

RTX 5070 上的劣化倍数为 1.01×–1.90×，A100 上为 1.12×–2.11×。
A100 并没有使“更多 warp 自动更快”；在当前 Triton kernel 的
`tl.dot`、Online Softmax 和跨 warp 数据处理结构下，W=8 反而产生更大的
固定开销。仅凭延迟不能确定具体是同步、指令调度还是 occupancy 限制，
因此这里只把它作为稳定的经验现象。

### 3.5 编译资源在两套架构上的差异

同一 tile 配置的 Shared Memory 在 RTX 5070 和 A100 上完全相同，但
寄存器数和部分 `max_threads` 编译元数据发生变化。例如：

| 配置 | RTX 5070 寄存器 | A100 寄存器 | RTX 5070 max_threads | A100 max_threads |
|---|---:|---:|---:|---:|
| M16/N64/W4 | 64 | 72 | 1024 | 896 |
| M16/N128/W8 | 68 | 76 | 896 | 768 |
| M32/N128/W4 | 122 | 128 | 512 | 512 |
| M64/N32/W4 | 105 | 126 | 512 | 512 |
| M64/N64/W4 | 140 | 146 | 384 | 384 |
| M64/N128/W4 | 206 | 185 | 256 | 256 |

这说明同一 Triton 源码会在不同目标架构上生成不同的设备代码和资源分配。
因此，不能直接把某台机器上的寄存器数、`max_threads` 或最优 tile 结论
机械地迁移到另一台机器；tile 参数应在目标硬件上重新扫描。

![实验 2 Tile 资源：RTX 5070 Laptop](results/figures/experiment2_tile_resources.png)

![实验 2 Tile 资源：A100](results-a100/figures/experiment2_tile_resources.png)

## 4. 两种硬件上的表现差异

### 4.1 跨硬件加速随问题形态变化

实验 1 的长序列和实验 2 的固定 N=2048 表现出不同的跨硬件加速：

| 工作负载 | RTX 5070 → A100 的典型加速 |
|---|---:|
| 实验 1，N=512 | 约 1.00×–1.10× |
| 实验 1，N=4096–8192 | 约 3.46×–3.79× |
| 实验 2，18 个 Triton 配置 | 1.04×–1.65×，中位数 1.28× |

实验 2 的问题固定为 B=1、H=8、N=2048，单个 kernel 的计算和同步占比较高；
它的执行时间还受到 tile 划分、寄存器压力、Shared Memory 和 Triton 生成代码
的影响。实验 1 的长序列则包含更长的矩阵计算和更显著的内存流量。两者的
跨硬件比例不同，说明“换成 A100 能快多少”取决于工作负载和 kernel，
不能只用一个全局倍数概括。

### 4.2 算法结论比硬件相对速度更稳定

两套硬件共同支持以下结论：

- 完整物化 score/probability 的 naive 和 fused_naive，显存随 N² 增长。
- Flash Attention 不物化完整 N×N 矩阵，显存随 N 近似线性增长。
- 长序列上 Flash 相对 naive 的延迟优势随 N 增大而扩大。
- 只做算子融合不能获得 Flash 的显存收益。
- 在当前 Triton 实现中，W=4 始终优于 W=8。
- 两套硬件都偏好较大的 `BLOCK_M`，且共同最优为 M=64、N=64、W=4。

相对不那么稳定的是：

- RTX 5070 → A100 的绝对延迟加速倍数。
- fused_naive 相对 naive 的具体收益。
- Triton 与官方 SDPA Flash 的排名。
- tile 前三名的相对差距和编译资源占用。

因此，报告中可以较强地主张算法级 IO/显存结论，但应避免把某一张 GPU 上
的具体加速倍数当作另一张 GPU 的保证。

### 4.3 A100 上没有消失的优化空间

A100 拥有更多 SM、更大 Shared Memory 和更高显存带宽，但本次结果表明：

1. 更大的 GPU 不会自动使短序列或小规模 Triton kernel 获得同等比例的加速。
2. `BLOCK_M/BLOCK_N/num_warps` 仍需针对架构重新调优。
3. 官方 SDPA 与自研 Triton 的细小差距会随目标架构生成的 kernel 改变。
4. 显存容量增加并不能替代算法级 Flash 分块；A100 上的 naive 依旧比
   Flash 多使用约 249.7 倍额外峰值显存。

## 5. 正确性与限制

### 5.1 正确性

- 实验 1 在两套硬件上的 15 个配置均为 `status=ok`。
- 实验 2 在两套硬件上的 18 个 Triton 配置均为 `status=ok`。
- 两轮实验的全部输出都是有限值，并通过 `atol=0.02`、`rtol=0.02` 检查。
- 实验 2 全部 Triton 配置的寄存器 spill 为 0。

### 5.2 解释边界

1. 每套硬件只做了一轮正式测量，没有进行多轮交替 A/B 测试或置信区间估计。
2. 两次运行的 Python 小版本、驱动版本不同，跨硬件差异不完全是 GPU 架构差异。
3. A100 结果是 A100-PCIE-40GB，不应直接外推到 A100-SXM、H100 或 B200。
4. 本报告没有使用 NCU 对实验 2 做 DRAM 带宽、Occupancy 或 Tensor Core
   counter 采集，因此不对具体的微架构瓶颈作确定归因。
5. `fused_naive` 使用 `torch.compile`，其 kernel 选择和资源使用可能受
   具体 PyTorch、Triton 与目标设备组合影响。
6. 旧实验 1 的环境 YAML 与 CSV 硬件字段存在冲突，本报告已按 CSV 和
   现有文字报告确定旧硬件身份；该元数据问题不应被忽略。

## 6. 复现命令

实验 1：

```bash
CUDA_VISIBLE_DEVICES=1 .venv/bin/python benchmarks/benchmark_comparison.py \
  --config configs/experiment1.yaml \
  --output results-a100/raw/experiment1_attention.csv \
  --metadata-output results-a100/raw/experiment1_environment.yaml \
  --figure-dir results-a100/figures
```

实验 2：

```bash
CUDA_VISIBLE_DEVICES=1 .venv/bin/python benchmarks/benchmark_tiles.py \
  --config configs/experiment2.yaml \
  --output results-a100/raw/experiment2_tiles.csv \
  --metadata-output results-a100/raw/experiment2_environment.yaml \
  --figure-dir results-a100/figures
```

## 7. 结论

A100 显著降低了实验 1 在长序列上的绝对延迟，但没有改变 naive、融合和
Flash Attention 之间的总体排序。两套硬件上，Flash 在 N=8192 时都保持约
7.8–8.0 倍于 naive 的延迟优势，并把额外峰值显存从约 4 GiB 降到 16.50 MiB。
这部分结论具有较好的跨硬件一致性。

实验 2 则表现出更强的机器依赖性。A100 相对 RTX 5070 的中位加速只有
1.28×；不同 tile 的加速倍数为 1.04×–1.65×。两套硬件虽然选择了相同的
M=64、N=64、W=4，但 A100 上第一名的领先幅度更大，且最优 Triton kernel
从“比 SDPA Flash 慢 5.04%”变为“快 4.47%”。

因此，本组实验支持的结论是：**Attention 的算法级 IO 和显存优化可以跨硬件
稳定生效，而具体 kernel 的最优 tile、相对官方基线的排名和跨 GPU 加速倍数
必须在目标硬件上重新测量。**
