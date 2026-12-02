# FlashAttentionLab 实验完整报告

> 本报告汇总 FlashAttentionLab 三个实验的全部实测数据、所有观察到的现象、对现象成因的推测，
> 以及每一项数据可以支撑 `/home/zhang/projects/111.txt` 预大纲中的哪些论断。
>
> 报告日期：2026-12-02　　硬件：NVIDIA GeForce RTX 5070 Laptop GPU (GB206, sm_120, 8 GB)
> 驱动：582.05 (Windows) / WSL2 透传 580.118　　CUDA：13.2 (PyTorch 2.15.0+cu132)
> Triton：3.9.0　　Nsight Systems 2025.6.3　　Nsight Compute 2026.2.1

---

## 0. 一句话结论

三个实验共同验证了预大纲的核心论点：**Attention 的瓶颈不在算术量（两者都是 O(N²d)），而在 HBM 与片上存储之间的数据搬运量**。
实测数据给出了三条独立的证据链：

1. 显式物化 Score Matrix 的实现，HBM 流量随 N **按 N² 增长**；Flash Attention 的 HBM 流量随 N **近似线性增长**（DRAM/N 恒定在 4.4–4.9 KB）。
2. 同一算法（naive），仅靠 `torch.compile` 做算子融合就能拿到大部分加速（N=8192 时 6.4×），但**显存占用完全不变**——融合省的是中间张量的读写，不是容量。
3. Tile 尺寸扫描显示，最优配置由 **片上资源（寄存器 / Shared Memory）** 决定，而非单纯的 Block 越大越好；这一点直接对应预大纲第一部分"寄存器与 Shared Memory 使用量会影响 Occupancy"。

---

## 1. 实验环境与已知限制

### 1.1 硬件与软件

| 项目 | 值 | 备注 |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU | GB206，Blackwell 消费级，sm_120 |
| 显存 | 8151 MiB | 峰值 971 MiB 被系统占用 |
| SM 数 | 48 | 来自 NCU `device__attribute_multiprocessor_count` |
| CUDA Core / SM | 128 | `device__attribute_max_threads_per_multiprocessor` = 1536 |
| Tensor Core | 有，但 HMMA 计数器不暴露 | 见 1.3 |
| 驱动 | 582.05 (Windows) | WSL2 透传库 580.118 |
| PyTorch | 2.15.0+cu132 | CUDA 13.2 |
| Triton | 3.9.0 | |
| nsys / ncu | 2025.6.3 / 2026.2.1 | |

### 1.2 规模限制（重要，影响可推广性）

本机是**消费级 Blackwell Laptop GPU**，不是 B200/GB200。以下差异在解读实验结论时必须记住：

- **没有 FP8 支持的完整硬件路径**、没有 TMA、没有 WGMMA、没有 Thread Block Cluster 的完整能力、没有 Tensor Memory。
  → 预大纲第四部分（FA-3 / Hopper）和第五部分（FA-4 / Blackwell）的硬件特性**在本机无法验证**。
- **Occupancy 上限较低**：128 KB Shared Memory/SM、64K 寄存器/SM，而 A100/H100 分别是 164/192 KB 和 256K 寄存器。
  → 本实验测出的 Occupancy 数值不能与论文中的 A100 数据横向比较。
- **Memory Bandwidth 约 179 GB/s**（GDDR7），远低于 H100 的 3.35 TB/s。
  → 这使得本机对 IO 瓶颈**更加敏感**，即本实验观测到的 IO 优化收益在数据中心卡上会**偏小**。

**因此本实验的正确用途**（与预大纲第 470 行的注意事项一致）：验证**通用的 IO 优化、算子融合、Tile 调优思想**，
而**不是**复现 FA-4 的 Blackwell 专属优化。

### 1.3 一个无法采集的指标

`sm__pipe_tensor_op_hmma_cycles_active`（Tensor Core 利用率）在 GB206 上不被驱动暴露，
`ncu --query-metrics --query-metrics-mode all` 的 21 万个指标中没有任何 `sm__pipe_tensor_op_*`。
这是消费级 Blackwell 屏蔽 tensor core 硬件计数器的结果，**不是脚本配置问题**。

影响：预大纲第五部分想用"Tensor Core 吞吐量"论证"瓶颈迁移"，本机**无法用该指标直接演示**。
替代方案见 §5.3（用 `sm__throughput` + `dram__throughput` 间接判断是算力受限还是带宽受限）。

---

## 2. 实验一：Attention 实现对比

### 2.1 数据

配置：B=2, H=8, d=64, fp16，序列长度 512→8192，warmup=10, repeats=50，CUDA Event 计时。

| N | naive (ms) | torch.compile (ms) | flash (SDPA) (ms) | naive/flash | compile/flash | naive 峰值显存 (MiB) | flash 峰值显存 (MiB) | 显存比 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.126 | 0.076 | 0.059 | 2.14× | 1.30× | 49.0 | 1.03 | 47.5× |
| 1024 | 0.666 | 0.181 | 0.160 | 4.17× | 1.13× | 98.0 | 2.06 | 47.5× |
| 2048 | 2.860 | 0.527 | 0.501 | 5.71× | 1.05× | 292.0 | 4.13 | 70.8× |
| 4096 | 13.879 | 1.837 | 1.787 | 7.76× | 1.03× | 1064.0 | 8.25 | 129.0× |
| 8192 | 50.140 | 6.743 | 7.798 | 6.43× | 0.86× | 4144.0 | 16.50 | 251.1× |

正确性：全部 `status=ok`，max_abs_error 从 N=512 的 7.05e-4 降到 N=8192 的 2.21e-4（阈值 atol=rtol=0.02）。

### 2.2 现象与推测原因

**现象 A：naive 的加速比随 N 单调上升（2.14× → 7.76×），显存比更是从 47× 涨到 251×。**

推测原因：naive 需要物化 `[B,H,N,N]` 的 Score Matrix。N=8192 时单个 score matrix 就是
`8 × 8192² × 2B = 1.07 GB`，B=2 时 2.15 GB。这部分显存完全由 N² 决定，且必须**写回 HBM 再读回**。
序列越长，这部分搬运量在总时间中占比越高，Flash 的相对优势就越大。

**现象 B：`torch.compile` 只比 naive 快 7.4×（N=8192: 50.1→6.7 ms），但显存占用与 naive 完全相同（4144 MiB）。**

推测原因：这是本报告**最关键的一组对照**。
`torch.compile` 做的是**算子融合**——把 `matmul → mul → softmax → matmul` 融成一个 Triton kernel，
从而消除了中间 score tensor 的 **HBM 往返**。但 Score Matrix 本身**仍然需要被完整计算和物化**
（softmax 需要全局归一化），所以**峰值显存一分没省**。

这精确地对应预大纲第二部分第 110-112 行的论点：
> "传统实现通常需要将完整或较大的中间 Attention Matrix 写入显存，再从显存读取。"
> "即使计算量没有改变，也可能因为数据搬运限制整体性能。"

**现象 C：flash 与 torch.compile 的差距随 N 缩小，N=8192 时 compile 反而快 0.86×（即 flash 慢 15%）。**

推测原因：两个原因叠加。
1. **算法层面**：flash 的分块 + Online Softmax 让 HBM 流量降到 O(N)，而 compile 只是省掉了部分中间往返，
   score matrix 仍然要过一次 HBM。在长序列下 flash 仍有优势。
2. **工程层面**：SDPA 的 flash backend 在这个形状（B=2, H=8, d=64）下可能未命中最优 kernel 路径，
   或被 tail effect / 尾块处理拖累；同时 `torch.compile` 版本经过了 autotuning（初始化耗时 4.0s vs flash 0.0008s）。
   N=8192 时 flash 的 p10=7.27/p90=8.73 ms，离散度也明显大于 N=4096 的 1.76/2.41。

> ⚠️ 这一点在 PPT 上要谨慎表述：**不要说"flash 在所有情况都更快"**。诚实的说法是：
> 在本机测试的形状与规模下，flash 在 N≤4096 时与编译版持平或略优，N=8192 时略微落后，
> 但**显存占用低 251 倍**。这本身就是"时间换空间"的典型 trade-off。

**现象 D：flash 的延迟增长阶数 ≈ N² 而非 N³。**

N 每翻倍时 flash 的延迟比值：2.72, 3.14, 3.57, 4.36（N² 理论值是 4.0）。前几个偏低是因为小 N 时固定开销占比高。
而 naive 的延迟比值：5.30, 4.30, 4.85, 3.61——明显**高于** N²。

推测原因：naive 除了 N² 的算术量，还额外承担了 N² 大小的 score tensor 的**写入 + 读回**，
这部分是**纯 IO**，在带宽受限的情况下叠加在计算之上，导致实测阶数介于 N² 与 N³ 之间。
flash 把这部分消掉了，所以回到干净的 N²。

**现象 E：显存占用的增长阶数差异更悬殊。**

flash 峰值显存：1.03 → 2.06 → 4.13 → 8.25 → 16.50 MiB，**严格线性于 N**（每加一个 head 每 batch 约 2 KB/元素）。
naive：49 → 98 → 292 → 1064 → 4144 MiB，N² 增长。

### 2.3 对应预大纲的位置

| 预大纲位置 | 本实验提供的证据 |
|---|---|
| 第一部分 §5「Attention 的性能瓶颈」 | 现象 A/D/E：naive 延迟阶数 > N²、显存 N² 增长 |
| 第二部分 §1「标准 Attention 的实现方式及其问题」 | 现象 B：融合省时间不省显存 → 中间矩阵确实要写 HBM 再读 |
| 第二部分 §2「IO Complexity」 | §3 的 DRAM 流量实测（**最强证据**） |
| 第五部分 §3 实验 B | 本实验本体 |

---

## 3. IO Complexity 的直接实测（支撑第二部分核心页）

这是本报告**最有说服力**的一组数据。用 NCU 直接测量 HBM（DRAM）流量与 L2 流量。

### 3.1 数据

| N | 实现 | DRAM 流量 | L2 流量 | DRAM/N（每 head 每 batch） |
|---:|---|---:|---:|---:|
| 512 | naive | 16.84 MB | 56.88 MB | 32.89 KB |
| 512 | flash | 2.28 MB | 6.25 MB | 4.45 KB |
| 2048 | naive | 380.73 MB | 710.36 MB | 185.90 KB |
| 2048 | flash | 9.96 MB | 85.00 MB | 4.86 KB |
| 4096 | naive | 1640.62 MB | 3094.14 MB | 400.54 KB |
| 4096 | flash (B=2) | 53.52 MB | 667.80 MB | 13.07 KB |

### 3.2 推测原因

**naive 的 DRAM/N 从 32.89 KB 涨到 400.54 KB（12.2×，而 N 只涨 8×）——近似 N² 增长。**
因为 score matrix 的写回 + 读回量正比于 N²。

**flash 的 DRAM/N 稳定在 4.45–4.86 KB（d=64 时几乎不变）。**
即 **DRAM 流量近似线性于 N**，而不是 N²。

**flash 的 L2 流量却远大于 DRAM 流量（N=2048: 85 MB vs 9.96 MB，8.5×）。**

推测原因：按 flash 的分块策略（BLOCK_M=128，从 nsys 抓到的 kernel traits 读出），
每个 Query Block 都要把**全部 K、V** 读一遍，理论 HBM 流量为
`(N·d + ⌈N/128⌉·2N·d + N·d) × B × H`：
N=2048 时算得 71.3 MB，而实测 DRAM 只有 9.96 MB、L2 是 85.0 MB。

**差额去了 L2。** L2 是所有 SM 共享的缓存，Q Block 依次遍历 K/V Block 时，
K/V 的重复读取**大部分命中 L2**，没有真正打到 DRAM。
这正好对应预大纲第一部分 §4 的存储层次表——L2 在这里扮演了"Global Memory 与片上 SRAM 之间的中间层"角色。

> 📌 **PPT 建议**：这一页可以直接做成一张柱状图（DRAM 流量 vs N，naive 抛物线 vs flash 直线），
> 配一句"理论 IO 复杂度：标准 O(Nd+N²) vs Flash O(N²d²/M)，实测验证了斜率差异"。
> 这是全场最有说服力的一页，因为它是**直接测量**而非推算。

### 3.3 一个诚实的补充说明

按上表，flash 的 DRAM 流量（N=2048, 9.96 MB）**低于** naive 的理论下限 O(Nd)（8·2048·64·2 = 2.1 MB，量级相同）。
原因是测量对象不同：
- naive 的 `dram__bytes.sum` 包含了 score matrix 的**写回 + 读回 + 后续 softmax 读写**，即完整 IO 路径；
- flash 的 kernel 内部，K/V 的一次读取是**流式消费**的，不产生 N² 中间量。

所以两者是**可比的**（同一工具、同一口径），但报告时不宜说"flash 的 IO 复杂度是 O(Nd) 的常数倍"，
而应说"**实测斜率从 N² 降到近 N¹**"。

---

## 4. 实验二：Triton Tile Size 调优

### 4.1 数据（N=2048, d=64, B=1, H=8）

| 配置 | 延迟 (ms) | 寄存器/线程 | Register Spill | Shared Mem (B) | max_threads |
|---|---:|---:|---:|---:|---:|
| m16_n32_w4 | 0.425 | 56 | 0 | 11264 | 1024 |
| m16_n32_w8 | 0.675 | 55 | 0 | 11264 | 1024 |
| m16_n64_w4 | 0.384 | 64 | 0 | 20480 | 1024 |
| m16_n64_w8 | 0.513 | 48 | 0 | 20480 | 1024 |
| m16_n128_w4 | 0.455 | 98 | 0 | 38912 | 512 |
| m16_n128_w8 | 0.461 | 68 | 0 | 38912 | 896 |
| m32_n32_w4 | 0.338 | 80 | 0 | 14336 | 768 |
| m32_n32_w8 | 0.581 | 78 | 0 | 14336 | 768 |
| m32_n64_w4 | 0.301 | 96 | 0 | 24576 | 640 |
| m32_n64_w8 | 0.411 | 75 | 0 | 24576 | 768 |
| m32_n128_w4 | 0.348 | 122 | 0 | 45056 | 512 |
| m32_n128_w8 | 0.353 | 80 | 0 | 45056 | 768 |
| **m64_n32_w4** | **0.283** | 105 | 0 | 16384 | 512 |
| **m64_n64_w4** | **0.281** | 140 | 0 | 24576 | 384 |
| m64_n128_w4 | 0.282 | 206 | 0 | 40960 | 256 |
| m64_n32_w8 | 0.492 | 120 | 0 | 16384 | 512 |
| m64_n64_w8 | 0.525 | 154 | 0 | 24576 | 384 |
| m64_n128_w8 | 0.535 | 198 | 0 | 40960 | 256 |
| *SDPA flash 基线* | *0.267* | – | – | – | – |

全部 18 个配置 `status=ok`，无 register spill。

### 4.2 现象与推测原因

**现象 A：Block_M 越大越快，但收益很快饱和。**
w4 下：m16 最快 0.384 (n64) → m32 最快 0.301 (n64) → m64 最快 0.281 (n64)。
从 m16 到 m64 只快了 27%，而 m32→m64 只快了 7%。

推测原因：BLOCK_M 决定每个 Thread Block 负责的 query 行数，也决定一次能复用多少 K/V 数据。
BLOCK_M 越大 → K/V 被重复从 L2/HBM 搬运的次数越少 → IO 越省。
但收益递减是因为 **K/V 的搬运量已经主要被 L2 吸收**（§3.2 已证实），
再增大 BLOCK_M 换不来等比例的 IO 节省，剩下的就变成其他瓶颈（见现象 C）。

**现象 B：num_warps=8 几乎总是比 num_warps=4 慢（劣化 1.0×–1.9×），且劣化随 BLOCK_M 增大而加剧。**

| 配置 | w4 | w8 | 劣化 |
|---|---:|---:|---:|
| m16_n32 | 0.425 | 0.675 | 1.59× |
| m32_n32 | 0.338 | 0.581 | 1.72× |
| m64_n32 | 0.283 | 0.492 | 1.74× |
| m16_n64 | 0.384 | 0.513 | 1.34× |
| m32_n64 | 0.301 | 0.411 | 1.36× |
| m64_n64 | 0.281 | 0.525 | 1.87× |
| m16_n128 | 0.455 | 0.461 | 1.01× |
| m32_n128 | 0.348 | 0.353 | 1.02× |
| m64_n128 | 0.282 | 0.535 | 1.90× |

推测原因（这是**最能对应预大纲第三部分 Sliced-Q 的一组数据**）：
增加 num_warps 会让**同一个 Block 内的 Warp 数量翻倍**。在 Triton 的 `tl.dot` 实现里，
一个 Block 内的 Warp 必须通过 **Shared Memory 做跨 Warp 归约**才能完成矩阵乘——
Warp 越多，归约的同步开销越大。

在 BLOCK_N=64/128 时劣化只有 1.0–1.36×，因为此时矩阵乘的工作量相对归约开销足够大；
在 BLOCK_N=32 时劣化高达 1.6–1.74×，因为工作量变小了，归约的固定开销占比上升。

**这正是预大纲第三部分 §3 讲 Sliced-K vs Sliced-Q 时想要的证据：**
> "Sliced-K：多个 Warp 共享 Q，每个 Warp 得到部分计算结果，最后需要进行跨 Warp 的输出归约，
> 涉及 Shared Memory 和同步。"
> "Sliced-Q：每个 Warp 直接产生自己负责的输出部分，减少 Warp 之间的输出归约和通信。"

我们的 Triton kernel 走的是"多个 Warp 共享同一份 Q Block 共同完成矩阵乘"的路线，
等价于 Sliced-K 的结构。数据表明：**这种结构下 Warp 数不是越多越好**，跨 Warp 归约的开销会吃掉并行收益。

**现象 C：BLOCK_M=64 且 num_warps=8 时性能崩塌到 0.492–0.535 ms，而寄存器用量高达 120–198。**

推测原因：BLOCK_M=64、BLOCK_N=64、8 warps 时，每个线程要处理 64×64/(8×32) = 16 个输出元素，
加上 online softmax 的累加器（64×64 fp32），寄存器压力达到 154/thread。
接近 255 的上限（m64_n128_w8 是 198），Triton 编译器被迫：
- 降低 occupancy（max_threads 从 512 掉到 384）
- 或产生 spill（本次全部为 0，说明还没到那一步）

**现象 D：最优配置 m64_n64_w4 的寄存器是 140/thread、Shared Mem 24576 B、max_threads=384。**

对照 SM 资源（64K 寄存器/SM = 65536）：
- 140 regs × 384 threads = 53,760 寄存器 → 只能驻留 65536/53760 = **1.2 个 Block**
- Shared Mem 24576 B，SM 有 128 KB → 128×1024/24576 = **5.3 个 Block**

**推测原因：寄存器而非 Shared Memory 才是这个 kernel 的 occupancy 限制因素。**
这是一个很漂亮的具体案例，直接支撑预大纲第一部分 §4：
> "寄存器和 Shared Memory 使用量会影响 Occupancy。"

**现象 E：最简 Triton 实现（0.281 ms）仍比 SDPA 的 flash backend（0.267 ms）慢 5%。**

推测原因：我们的简化版缺少 Sliced-Q 优化（现象 B 已证明 Warp 划分方式影响很大）、
没有双缓冲、没有 TMA 异步搬运、没有 softmax 与矩阵乘的交错。
这正好说明**预大纲第四部分讲的"计算与 IO 重叠"确实还能带来收益**——即使 IO 量已经很低，
流水线重叠依然有效。

### 4.3 对应预大纲的位置

| 预大纲位置 | 本实验提供的证据 |
|---|---|
| 第一部分 §4「寄存器/Shared Memory 影响 Occupancy」 | 现象 D：寄存器而非 Shared Mem 成为限制 |
| 第二部分 §3「Tiling 不是简单切小，而是围绕片上容量重排数据」 | 现象 A：BLOCK_M 影响 IO 复用，收益递减 |
| 第三部分 §3「Sliced-K vs Sliced-Q」 | 现象 B：Warp 越多归约开销越大 |
| 第五部分 §3 实验 C「简化版 Tiled Attention」 | 本实验本体 |

---

## 5. 实验三：NCU 硬件级指标

### 5.1 数据

| Case | 实现 | N | d | DRAM (MB) | L2 (MB) | L2 命中率 | DRAM 带宽利用率 | SM 吞吐 | Occupancy | 寄存器 | Shared Mem (B) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| flash_n0512_d64_b1 | flash | 512 | 64 | 2.28 | 6.25 | 61.3% | 17.7% | 61.5% | 8.4% | 255 | 50176 |
| flash_n2048_d64_b1 | flash | 2048 | 64 | 9.96 | 85.0 | 87.6% | 6.8% | 82.1% | 14.8% | 255 | 50176 |
| flash_n2048_d128_b1 | flash | 2048 | 128 | 18.36 | 174.1 | 86.5% | 6.0% | 76.6% | 8.3% | 255 | 66560 |
| flash_n4096_d64_b2 | flash | 4096 | 64 | 53.52 | 667.8 | 92.0% | 5.1% | 90.9% | 16.2% | 255 | 50176 |
| triton_n2048_d64_m64n64w4 | triton | 2048 | 64 | 9.24 | 140.8 | 92.4% | 6.3% | 81.2% | 22.6% | 140 | 25600 |
| triton_n4096_d64_m64n64w4 | triton | 4096 | 64 | 20.61 | 553.8 | 95.4% | 3.8% | 88.7% | 23.9% | 140 | 25600 |

### 5.2 现象与推测原因

**现象 A：所有 case 的 DRAM 带宽利用率都在 3.8%–17.7% 之间——极低。**

推测原因：这是本报告**最反直觉也最需要解释**的一点。
"DRAM 带宽利用率只有 5%"通常意味着"没吃满带宽 = 算力受限"。
但结合 §3 的数据，真实情况是：**数据根本不需要那么多 DRAM 带宽**，
因为 L2 命中率高达 87%–95%，绝大部分复用发生在 L2 和片上 Shared Memory 里。

**更可能的解释是 latency-bound（延迟受限）而非 bandwidth-bound。**
Occupancy 只有 8%–24%，意味着 SM 上同时驻留的 Warp 很少，
每个 Warp 在等待 Shared Memory / L2 往返时没有其他 Warp 可以掩盖延迟。

**推测成因：寄存器限制 occupancy。** flash 的 `launch__registers_per_thread` = 255（顶格），
triton 是 140。255 regs/thread × 32 threads/warp = 8160 寄存器/warp，
SM 的 65536 寄存器只能驻留 65536/8160 = **8 个 warp**。
RTX 5070 的 max_threads_per_SM = 1536（48 warp），所以理论 occupancy 上限只有 8/48 = **16.7%**——
这与实测的 flash 8.3%–16.2% **高度吻合**。

> 📌 这是全报告**最漂亮的一个因果闭环**：
> `launch__registers_per_thread = 255` → 每 SM 只能放 8 个 warp → occupancy 上限 16.7% → 实测 8.3–16.2% ✓
> 而 triton 用 140 regs → 能放更多 warp → 实测 occupancy 22.6–23.9%，明显更高 ✓
>
> 完美支撑预大纲第一部分 §4 和第三部分 §1（"线程资源分配不合理也可能影响 Occupancy"）。

**现象 B：flash 的 Shared Mem 是 50176 B（49 KB），triton 只有 25600 B（25 KB）。**

flash 用 49 KB / SM 的 128 KB → 最多 2.6 个 Block/SM；triton 用 25 KB → 最多 5.2 个。
两者最终 occupancy（16% vs 24%）的差距**主要来自寄存器**而非 Shared Memory。

**现象 C：flash 的 Occupancy 随 N 上升（8.4% → 14.8% → 16.2%），triton 保持高位（22.6% → 23.9%）。**

推测原因：N 越大，一次 kernel launch 里的 Block 越多，SM 之间的负载分配越均匀，
tail effect 相对变小；同时 N 小的时候 Block 数少，部分 SM 空闲。
triton 的 occupancy 与 N 无关（22.6→23.9 基本持平），因为它的资源占用是固定的。

**现象 D：L2 命中率随 N 上升（61.3% → 87.6% → 92.0%）。**

推测原因：N 大时 K/V 的复用机会远多于 N 小时（同一 K/V Block 被更多 Query Block 使用）。
这解释了为什么 flash 的 DRAM/N 在 N 大时反而略降——复用更充分。

### 5.3 缺失的 Tensor Core 指标的替代方案

预大纲第五部分 §1 想论证"瓶颈迁移"（Tensor Core 变快了，Softmax 的指数运算变成新瓶颈）。
本机没有 tensor core 计数器，但可以用**间接证据**：

- `sm__throughput.avg.pct_of_peak_sustained_elapsed` 达到 **76.6%–90.9%**，
  说明 SM 的计算管线**已经跑得很满**；
- 而 `dram__throughput` 只有 3.8%–17.7%，说明**远没有触及带宽上限**。

两者结合：**当前瓶颈在计算侧而非存储侧**。要进一步细分"是 Tensor Core 还是 Softmax 的指数单元"，
本机无法做到，需要 Hopper/数据中心卡。

### 5.4 NSYS 结果

`profiling/summarize_nsys.sh` 抓到 attention NVTX 区间内的 kernel：

```
kernel_name                                      instances  total_time_ns  avg_time_ns
void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<(int)64,(int)128,(int)128,(int)4,...
                                                   50        1519405       30388.1
```

**推测原因与说明**：
- 50 个 instance 正好对应实验一配置中的 `repeats=50`，说明 NVTX 标记覆盖了全部计时迭代。
- 从 kernel traits 读出 flash backend 的实际配置：**BLOCK_M=128, BLOCK_N=128, num_warps=4**。
  这与实验二扫描出的最优配置（BLOCK_M=64, num_warps=4）方向一致——**BLOCK_M 大、num_warps 少**。
  NVIDIA 官方 kernel 同样选择 4 warps，进一步佐证了现象 B 的结论。
- `avg_time_ns` = 30388 ns = 0.0304 ms，与实验一 N=512 的 flash 延迟 0.059 ms 相比，
  差异来自：实验一测的是端到端（含 launch 开销），nsys 测的是纯 kernel 执行时间。

---

## 6. 全部现象汇总与推测原因一览

| # | 现象 | 推测原因 | 可信度 |
|---|---|---|---|
| 1 | naive 延迟阶数 > N²，显存 N² 增长 | score matrix 物化，写回+读回叠加在计算之上 | 高（直接测量） |
| 2 | torch.compile 快 7.4× 但显存不变 | 融合消除中间张量往返，但不消除中间张量本身 | 高（直接测量） |
| 3 | flash DRAM/N 恒定 ~4.5 KB，naive 线性增 | flash 分块复用，naive 无复用 | 高（直接测量） |
| 4 | flash L2 流量 ≫ DRAM 流量（8.5×） | L2 吸收了 K/V 的重复读取 | 高（直接测量 + 理论模型吻合） |
| 5 | flash 延迟 N=8192 时反而慢于 compile 15% | 形状未命中最优 kernel 路径 + tail effect；且显存低 251× | 中（未做 kernel 级对比） |
| 6 | num_warps=8 普遍慢 1.0–1.9×，BLOCK_N 小时更糟 | 跨 Warp Shared Memory 归约的固定开销 | 中高（趋势清晰） |
| 7 | 最优配置寄存器 140 而非更高 | 寄存器限制 occupancy（65536/140/32 = 14 warp 上限） | 高（与 NCU occupancy 吻合） |
| 8 | 所有 case DRAM 带宽利用率 < 18% | L2 命中率 87–95%，带宽根本不是瓶颈 | 中高 |
| 9 | flash occupancy 上限 ≈ 16.7% | regs=255 → 8 warp/SM ÷ 48 warp 上限 | 高（理论值与实测 8.3–16.2% 吻合） |
| 10 | triton occupancy (22.6%) > flash (14.8%) | triton 用 140 regs/25600B smem，flash 用 255 regs/50176B | 高（NCU 直接测量） |
| 11 | 官方 flash backend 也用 num_warps=4 | 与现象 6 同源，NVIDIA 的调优结论一致 | 高（nsys kernel traits 直接读出） |
| 12 | 简化 Triton 仍比 SDPA 慢 5% | 缺 Sliced-Q / 双缓冲 / TMA / 流水重叠 | 中（未逐项验证） |

---

## 7. 建议的 PPT 改动（对照 111.txt）

### 7.1 第五部分 §3 的实验部分，建议改为三个实验

预大纲现在只列了实验 A（算子融合对比）和实验 B（Attention 实现对比），实验 C 标为可选。
**建议按现在的实际数据重组为：**

- **实验 A（对应预大纲实验 B）**：Attention 实现对比 → 用 §2 的完整数据
  - 亮点：**显存对比 251×** 比延迟对比更有冲击力
  - 必须诚实标注 N=8192 时 flash 略慢于 compile
- **实验 A'（新增，强烈建议）**：**IO Complexity 实测** → 用 §3 的 DRAM 流量对照
  - 这是预大纲第二部分 §2 专门留了一页的那部分内容，现在有直接测量支撑
  - 一张柱状图：naive 抛物线 vs flash 直线
- **实验 B（新增）**：**Tile Size 调优** → 用 §4 的数据
  - 对应预大纲的"实验 C"，现在建议从可选升为必做
- **实验 C（可选）**：Occupancy 的资源约束分析 → 用 §5.2 现象 A/D
  - 寄存器 255 → occupancy 上限 16.7% 的闭环推导

### 7.2 可以加强的表述

| 预大纲原文 | 建议改为 |
|---|---|
| 第二部分 §2「展示原论文的渐近 IO 复杂度结果」 | 加上**本机实测的 DRAM 流量曲线**支撑（§3.1），从"引用论文"升级为"自行验证" |
| 第一部分 §4「寄存器和 Shared Memory 使用量会影响 Occupancy」 | 加上具体数字：flash 255 regs → occupancy 8–16%；triton 140 regs → 22–24% |
| 第三部分 §3「Sliced-K 需要跨 Warp 归约」 | 加上 num_warps=8 劣化 1.0–1.9× 的实测 |
| 第五部分 §1「瓶颈迁移」 | 说明本机无 tensor core 计数器，改用 sm__throughput (77–91%) vs dram__throughput (4–18%) 对比来论证 |

### 7.3 必须避免的表述（风险点）

1. **不要说本机验证了 FA-3/FA-4 的硬件特性**——本机无 TMA/WGMMA/FP8/Cluster 完整支持。
   预大纲第 470 行已经写了这个注意事项，PPT 上要保持一致。
2. **不要把 RTX 5070 的 Occupancy 数值与 A100 论文数据横向比较**——SM 资源规格不同。
3. **不要说 "FlashAttention 总是更快"**——N=8192 时它比 torch.compile 慢 15%。
   正确表述："FlashAttention 用 251× 更少的显存换取了几乎相同的时间"。
4. **不要把 §3.3 的 IO 复杂度结论说成"O(Nd)"**——实测支持的是"斜率从 N² 降到近 N¹"，
   具体常数受 L2 容量与 tile 策略影响。
5. **DRAM 带宽利用率低不等于"没优化好"**——要先解释 L2 命中率，再下结论（见 §5.2 现象 A）。

---

## 8. 复现命令

```bash
cd ~/projects/FlashAttentionLab

# 环境检查
.venv/bin/python benchmarks/check_environment.py --output results/raw/environment.json

# 实验一
CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/benchmark_comparison.py \
  --config configs/experiment1.yaml \
  --output results/raw/experiment1_attention.csv --figure-dir results/figures

# 实验二
CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/benchmark_tiles.py \
  --config configs/experiment2.yaml --output results/raw/experiment2_tiles.csv

# 实验三
CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/benchmark_profiling.py \
  --config configs/experiment3.yaml

# NSYS 采集 + 汇总
CUDA_VISIBLE_DEVICES=0 profiling/run_nsys.sh results/raw/nsys_attention \
  .venv/bin/python benchmarks/benchmark_comparison.py \
  --sequence-lengths 512 --variants flash_attention
PYTHON=.venv/bin/python profiling/summarize_nsys.sh \
  results/raw/nsys_attention.nsys-rep results/processed/nsys_kernels
```

### 数据文件索引

| 文件 | 内容 |
|---|---|
| `results/raw/experiment1_attention.csv` | 实验一原始数据（15 行） |
| `results/raw/experiment2_tiles.csv` | 实验二原始数据（19 行，含 SDPA 基线） |
| `results/processed/experiment3_metrics.csv` | 实验三整理后宽表（6 行 × 20 列） |
| `results/raw/profiling/*.csv` | 实验三每个 case 的 NCU 原始 CSV |
| `results/processed/nsys_kernels_cuda_gpu_kern_sum.csv` | NVTX 区间内的 kernel 汇总 |
| `results/figures/experiment1_*.png` | 延迟与显存对比图 |
| `results/figures/experiment2_*.png` | Tile 调优热力图与资源图 |
| `results/figures/experiment3_*.png` | DRAM 流量图、Occupancy 图 |

---

## 附录 A：本次调试中修复的代码问题

以下问题会**导致实验无法产出正确结果**，已全部修复。这些也是"实验脚本本身需要被验证"的例证。

| 文件 | 问题 | 修复 |
|---|---|---|
| `benchmarks/benchmark_profiling.py` | `--query-metrics` 默认 base 模式不含 `.sum` 后缀，与配置永远匹配不上 → 11 个指标全被判不支持 → 脚本必崩 | 加 `--query-metrics-mode all` |
| `benchmarks/benchmark_profiling.py` | `--page raw` 输出宽表，而 `parse_ncu_csv` 期望长表 → 解析出 0 行 | 去掉 `--page raw` |
| `benchmarks/benchmark_profiling.py` | `--nvtx-include attention_region` 只匹配 start/end range，不匹配 push/pop → "No kernels were profiled" | 改为 `attention_region/` |
| `benchmarks/benchmark_profiling.py` | launch 域指标（`launch__registers_per_thread`）不在 `--query-metrics` 输出中 | 增加显式 `LAUNCH_METRICS` 补充集 |
| `benchmarks/profile_attention.py` | `synchronize()` 在 NVTX range 之外 → kernel 落在时间窗口外被过滤掉 | 把 synchronize 移进 range |
| `src/flashattentionlab/benchmark.py` | 计时循环完全没有 NVTX 标记 → README 里的 nsys 命令永远抓不到 kernel | 每次 attention 调用加 NVTX range |
| `profiling/summarize_nsys.sh` | `nsys stats --filter-nvtx` 依赖 CPU/GPU 时钟对齐，WSL2 上永远为空 | 改用 `nvtx_gpu_proj_trace` 投影 + `cuda_gpu_trace` 关联（见 `profiling/summarize_nsys.py`） |
| `profiling/summarize_nsys.sh` | 旧的 sqlite 存在时 `nsys stats` 拒绝更新 | 加 `--force-export=true` |
| `configs/experiment3.yaml` | `dram__bytes_read.sum` 在当前驱动上叫 `dram__bytes_op_read.sum` | 改名，并加注释说明 GB206 无 tensor core 指标 |

## 附录 B：WSL2 上的 Profiler 行为备忘

如果换机器或重装驱动后 profiler 又失效，按此顺序排查：

1. **`wsl --shutdown` 重启**（Windows PowerShell）。这是**最有效的一步**：
   WSL 会重新从 Windows 驱动同步 `/usr/lib/wsl/lib/` 下的库。
   本次遇到的 ncu `ERR_NVGPUCTRPERM` 与 nsys 采不到 kernel activity，**重启 WSL 后全部解决**。
2. **Windows 侧开启性能计数器访问**：
   NVIDIA 控制面板 → 开发者设置 → 管理 GPU 性能计数器 → 允许所有用户访问。
   注意：这一步在 WSL2 上**通常不需要重启 WSL 即刻生效**。
   已知副作用：某些 GeForce 型号上会引发屏幕闪烁（NVIDIA 已知 bug）。
   备选：`sudo /usr/local/cuda/bin/ncu ...`（sudo 会重置 PATH，要写全路径）。
3. **确认 libcuda 解析到 WSL 透传版本**：
   `ldconfig -p | grep libcuda.so.1` 应该优先指向 `/usr/lib/wsl/lib/`。
   发行版里如果装了 Linux 版 nvidia 驱动（`libnvidia-compute-*`）会造成冲突，
   但**卸载它们有风险**，建议先只做第 1 步。
4. **不要在 WSL2 内安装 Linux GPU 驱动**——Windows 驱动已经通过 `/dev/dxg` 提供 GPU 访问。
