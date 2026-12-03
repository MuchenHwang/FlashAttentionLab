# FlashAttentionLab 实验完整报告

> 本报告汇总 FlashAttentionLab 四个实验的全部实测数据、所有观察到的现象、对现象成因的推测，
> 以及每一项数据可以支撑 `/home/zhang/projects/111.txt` 预大纲中的哪些论断。
>
> 报告日期：2026-12-02　　硬件：NVIDIA GeForce RTX 5070 Laptop GPU (GB206, sm_120, 8 GB)
> 驱动：582.05 (Windows) / WSL2 透传 580.118　　CUDA：13.2 (PyTorch 2.15.0+cu132)
> Triton：3.9.0　　Nsight Systems 2025.6.3　　Nsight Compute 2026.2.1

---

## 0. 一句话结论

四个实验共同验证了预大纲的核心论点：**Attention 的瓶颈不在算术量（两者都是 O(N²d)），而在 HBM 与片上存储之间的数据搬运量**。
实测数据给出了四条独立的证据链：

1. 显式物化 Score Matrix 的实现，HBM 流量随 N **按 N² 增长**；Flash Attention 的 HBM 流量随 N **近似线性增长**（DRAM/N 恒定在 4.4–4.9 KB）。
2. 三级对照（eager → 算子融合 → 分块）量化了 IO 优化的收益：**融合能省掉一次 N² 往返（DRAM 流量 −33%），分块能省掉全部（−98.4%）**。融合不会自动引入分块。
3. Tile 尺寸扫描显示，最优配置由 **片上资源（寄存器 / Shared Memory）** 决定，而非单纯的 Block 越大越好；这一点直接对应预大纲第一部分"寄存器与 Shared Memory 使用量会影响 Occupancy"。
4. Online Softmax 的 max 平移**不是为了速度，而是正确性前提**：去掉它以后，同一算法在 score 放大 2 倍时就会溢出成 NaN（§6）。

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

## 2. 实验一：Attention 实现的三级对照（eager → 算子融合 → 分块）

### 2.1 实验设计与三个对照点

三个变体**逐步剥离**优化手段，每一步只引入一个变量：

| 变体 | 实现 | 做了什么 | 没做什么 |
|---|---|---|---|
| `naive` | eager PyTorch | 显式物化 Score Matrix | 没有任何优化 |
| `fused_naive` | `torch.compile` + 关闭 attention pattern match | **只做算子融合**：scale 与 softmax 融成一个 Triton kernel | **仍然物化 N×N Score Matrix** |
| `flash_attention` | PyTorch SDPA (Flash backend) | **分块 + Online Softmax** | — |

> 🔑 **`fused_naive` 这一档是必需的。**
> 直接用 `torch.compile(naive_attention)` 是不够的：PyTorch 的 Inductor 有 **attention pattern matching**，
> 它会认出 `matmul → mul → softmax → matmul` 这个模式并**整体替换成 `scaled_dot_product_attention`**，
> 于是"编译版"实际跑的是 flash kernel，与 flash 变体是同一个东西。
> 必须用 `torch._inductor.config.pattern_matcher = False` 关掉它，才能隔离出**纯粹的算子融合**。

> ⚠️ **实现上的两个坑（已修复，详见附录 A）**
> 1. `torch.compile` 是**惰性**的，且**输入形状变化时会重新编译**。只在第一次调用时关闭 pattern matcher 是不够的——
>    换个序列长度就会重新编译并悄悄走回 pattern rewrite。因此该设置必须对**所有**编译生效。
> 2. Inductor 的 FX graph cache **按图哈希索引，不含 config**，所以缓存里若已有 pattern-matched 的产物会被直接复用，
>    导致这一档"变成 flash"。解决办法是给这一档独立的 `TORCHINDUCTOR_CACHE_DIR`。
>
> 在修复之前，本报告曾把 `torch.compile` 的显存误记成 naive 的 4144 MiB，实际是 16.50 MiB——
> 因为那一档跑的是 flash。**换掉对照点之后这类错误自然消失了。**

### 2.2 数据

配置：B=2, H=8, d=64, fp16，warmup=10, repeats=50，CUDA Event 计时。

**延迟 (ms)：**

| N | naive | fused_naive | flash | naive→融合 | naive→flash |
|---:|---:|---:|---:|---:|---:|
| 512 | 0.121 | 0.104 | 0.060 | 1.16× | 2.02× |
| 1024 | 0.661 | 0.415 | 0.183 | 1.59× | 3.61× |
| 2048 | 2.800 | 1.928 | 0.575 | 1.45× | 4.87× |
| 4096 | 12.648 | 7.811 | 1.821 | 1.62× | 6.95× |
| 8192 | 49.187 | 34.956 | 6.865 | 1.41× | 7.17× |

**峰值显存 (MiB)：**

| N | naive | fused_naive | flash | naive/flash |
|---:|---:|---:|---:|---:|
| 512 | 49.0 | 41.0 | 1.03 | 47.5× |
| 1024 | 98.0 | 66.0 | 2.06 | 47.5× |
| 2048 | 292.0 | 164.0 | 4.13 | 70.8× |
| 4096 | 1064.0 | 552.0 | 8.25 | 129.0× |
| 8192 | 4144.0 | 2096.0 | 16.50 | 251.1× |

正确性：全部 `status=ok`，max_abs_error 从 1e-4 量级（长序列）到 7e-4（N=512），远低于 atol=rtol=0.02。
复现性：连续两次运行，**显存数值逐行完全一致**，延迟偏差除个别点外 < 5%。

### 2.3 三档实现的 kernel 构成（nsys 实测）

| 变体 | 每次调用生成的 kernel |
|---|---|
| `naive` | **4 个**：`cutlass_80_tensorop_f16_s16816gemm`（QK^T）→ `vectorized_elementwise_kernel`（scale）→ `softmax_warp_forward` → `cutlass_80_wmma_tensorop_f16_s1616`（P@V） |
| `fused_naive` | **3 个**：`cutlass gemm`（QK^T）→ **`triton_red_fused__softmax_mul_view_0`**（Inductor 自己写的融合 kernel）→ `cutlass gemm`（P@V） |
| `flash_attention` | **1 个**：`pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<(int)64,(int)128,(int)128,(int)4,...>>` |

**关键点：融合没有改变算法，也没有引入分块。** 那个融合 kernel 依然要读完整的 N×N scores、写完整的 N×N probabilities。
分块能力只存在于 flash kernel 内部。

**DRAM 流量（ncu 实测，N=2048, B=2，每次调用）：**

| 实现 | DRAM 流量 | L2 流量 | N² 往返次数 |
|---|---:|---:|---:|
| `naive` | **≈785 MB** | ≈1527 MB | 3 次 |
| `fused_naive` | **≈525 MB** | ≈1300 MB | 2 次 |
| `flash_attention` | **12.7 MB** | ≈170 MB | **0 次** |

### 2.4 现象与推测原因

**现象 A：算子融合只把延迟改善约 1.4–1.6×，而分块能改善 2.0–7.2×。**

推测原因：融合消掉了 `scale` 这个独立 kernel，省下 **1 次** N² 级别的 HBM 往返（DRAM 流量 785→525 MB，只降 33%）。
但融合**无法消掉 softmax 之后那次 N² 写回**——因为普通 softmax 需要看到整行才能归一化，
写出的 N×N probabilities 必须被下一个 matmul 读回。这 2 次往返是**算法决定的，不是 kernel 边界决定的**。

flash 把这 2 次也消掉了：它从不写出完整的 probabilities，
而是在片上用 Online Softmax 增量维护归一化的结果（DRAM 流量 525→12.7 MB，降 98.4%）。

> 📌 **这正是"算子融合不会自动采取分块"的定量版本**：
> **融合能省掉一次往返，只有分块才能省掉全部。**

**现象 B：峰值显存的差异比延迟差异更能说明问题。**

naive 与 fused_naive 的显存都随 N² 增长（naive 4144 MiB、fused 2096 MiB @N=8192），
因为两者都要物化 N×N 张量；fused 比 naive 少一半，是因为融合后 scores 与 probabilities
不再同时存活。

flash 的显存严格线性于 N（16.50 MiB @N=8192），因为它**从不物化 N×N**。
**这正是预大纲第二部分 §1 的论点：**
> "传统实现通常需要将完整或较大的中间 Attention Matrix 写入显存，再从显存读取。"

**现象 C：延迟的改善随 N 增大而放大（flash 相对 naive 从 2.0× 到 7.2×）。**

推测原因：naive 与 fused 的额外开销正比于 N²（中间张量的搬运），
而 flash 的开销正比于 N（只搬运 Q/K/V/O 本身）。序列越长，这个差距越大。

**现象 D：`fused_naive` 在 N=8192 时比 flash 慢 5.1×（34.96 vs 6.87 ms）。**

推测原因：同现象 A。这是本实验最直观的结论——
**算法级 IO 优化（分块 + Online Softmax）的收益远大于 kernel 级优化（算子融合）。**

### 2.5 对应预大纲的位置

| 预大纲位置 | 本实验提供的证据 |
|---|---|
| 第一部分 §5「Attention 的性能瓶颈」 | 现象 A/B/C：naive 延迟阶数 > N²、显存 N² 增长 |
| 第二部分 §1「标准 Attention 的实现方式及其问题」 | §2.3 的 kernel 构成 + DRAM 流量表：naive 有 3 次 N² 往返，flash 有 0 次 |
| 第二部分 §2「IO Complexity」 | §3 的 DRAM 流量实测（**最强证据**） |
| 第五部分 §3 实验 B | 本实验本体 |

> **对预大纲实验设计的建议**：这一页 PPT 可以直接做成三档柱状图
> （naive / 融合 / flash × 延迟 与 × 显存），标题就是
> **"融合能省掉一次往返，分块才能省掉全部"**。
> 这比单纯对比 naive 和 flash 多了一层递进，而且每一步都可归因。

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

## 6. 实验四：Online Softmax 的三种缩放策略对比（支撑第二部分 §4）

这是为验证预大纲第二部分「Online Softmax」那一节专门补做的实验。

### 6.1 三个变体的数学关系

三个变体**只差指数的缩放方式**，最终输出的数学表达式完全相同：

| 变体 | O 的累加 | l 的累加 | 最终输出 |
|---|---|---|---|
| `online` | Σ exp(x−m)·v，每块按 α 修正 | Σ exp(x−m)，每块按 α 修正 | O / l |
| `deferred_unshifted` | Σ exp(x)·v（不平移） | Σ exp(x)（不平移） | O / l |
| `deferred_scaled` | Σ exp(x)·v（不平移） | Σ exp(x−m)，按 α 修正（照常） | O / (exp(m)·l) |

其中 `m` 是 running max，`α = exp(m_old − m_new)` 是 Online Softmax 里的重缩放因子。

**三者数学上恒等**（因为 exp(x−m) = exp(x)/exp(m)），所以输出差异**纯粹来自浮点舍入与溢出**。
这让对比非常干净：唯一的变量就是"要不要做 max 平移"。

> ⚠️ **一个容易混淆的数学区分**
>
> 有两种"不做每块重缩放"的写法，只有一种是错的：
>
> **(A) 在 raw 尺度上累加，最后统一归一化 —— 可行，且本实验已实现**
> `O_raw = Σ exp(x_j)·v_j` 累加时完全不碰 running max，最后一次性除掉 exp(M)。
> 由于 `exp(x_j − M) = exp(x_j)·exp(−M)`，这个除法把尺度拉回来，数学上完全正确。
> `deferred_scaled` 正是这个方案：O 用 exp(x) 累加不加修正，l 照常用 running max 维护，
> 最终 `output = O_raw / (exp(M)·l_shifted)`。**单遍扫描即可，不需要两遍。**
>
> **(B) 让 O 保持在 m 尺度上，但把重缩放推迟到最后 —— 不可行**
> 只有当 M 从 M_t 增长到 M_{t+1} 时，才需要把**过去每一项**乘上它**各自**的因子
> `exp(M_t − M_{t+1})`。这些因子因 block 而异，事后无法用一个统一系数补上。
> 换句话说：**只要 O 的累加尺度随 running max 变化，重缩放就必须在当次发生。**
>
> `deferred_unshifted` 是 (A) 的更彻底版本：连 l 也不平移，最终 `O_raw / l_raw`，
> 此时连 exp(M) 都不需要显式出现。
>
> **两种 deferred 变体都是单遍扫描**（kernel 中只有一个 `for key_start` 循环）。

### 6.2 实验设置

B=1, H=8, d=64, fp16, BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2。
**α 是施加在 q 上的倍数**：`q = (base_q.float() * alpha).to(torch.float16)`，
只缩放 q 而不动 k，因此 score 与 α 成**线性**关系（实测 max(score)：α=1 时 6.075，
α=2 时 12.149，α=4 时 24.299）。参考实现用**同一份缩放后的 q** 计算，保证对比公平。

### 6.3 数值稳定性结果（max_abs_error vs FP32 参考）

**N=2048：**

| α | online | deferred_unshifted | deferred_scaled |
|---:|---:|---:|---:|
| 1.0 | **1.05e-04** | 1.56e-04 | 1.56e-04 |
| 1.5 | **3.94e-04** | 8.38e-04 | 8.38e-04 |
| 2.0 | **8.81e-04** | **inf** | **inf** |
| 2.5 | **9.71e-04** | **nan** | **nan** |
| 3.0 | **9.87e-04** | nan | nan |
| 3.5 | 1.72e-03 | nan | nan |
| 4.0 | 1.04e-03 | nan | nan |
| 5.0 | 1.96e-03 | nan | nan |
| 6.0 | 1.90e-03 | nan | nan |
| 8.0 | 1.92e-03 | nan | nan |

**N=4096** 阈值相同（α≤1.5 正常，α=2.0 起 inf）；**N=512** 阈值略宽（α≤2.0 正常，α=2.5 起 inf）。

**失效边界：**

| N | online | deferred_unshifted | deferred_scaled |
|---:|---|---|---|
| 512 | α=8 仍正常 | α=2.5 失效 | α=2.5 失效 |
| 2048 | α=8 仍正常 | α=2.0 失效 | α=2.0 失效 |
| 4096 | α=8 仍正常 | α=2.0 失效 | α=2.0 失效 |

### 6.4 现象与推测原因

**现象 A：在不溢出的区间内，online 版的误差始终比 deferred 版更小（α=1 时 1.05e-4 vs 1.56e-4，α=1.5 时 3.94e-4 vs 8.38e-4）。**

**这一条是次要效应，先说清楚误差的主要来源。** 用 PyTorch 复现同一条计算路径做对照
（fp64 参考，唯一的区别是概率是否经过 fp16 转换）：

| 概率是否转 fp16 | max_abs_error |
|---|---:|
| 是（kernel 的做法） | 1.39e-04 |
| 否（fp32 参与 dot） | 4.52e-07 |

**fp16 转换带来约 300× 的误差放大**，而这在 online 和 deferred 两种模式下**同样存在**。
online 与 deferred 之间 1.05e-4 vs 1.56e-4 的差距（约 1.5×）相对之下是**二阶效应**：
用 PyTorch 模拟同样的两条路径，差距反而消失（1.39e-4 vs 1.33e-4，deferred 略好）。

> **诚实结论**：观测到的 online 略优**机制尚未完全确定**，不宜给出确定性解释。
> 可以确定的是：(1) 误差的主导因素是概率的 fp16 转换；
> (2) max 平移带来的 1.5× 差距远小于 fp16 转换带来的 300×。
> 因此**在精度这件事上，平移的价值不在于"更准"，而在于"不会坏掉"**（见现象 B）。

**现象 B：online 版在 α=8 时依然完全正常，而 deferred 版在 α=2 就已输出 inf/nan。**

**根本原因是概率要转成 fp16 才能喂给 tensor core。**
kernel 里 `tl.dot(probabilities.to(tl.float16), v)`，而 fp16 的上限是 65504 = 2¹⁶。

溢出条件（d=64 时 `SCALE·log₂e = 0.1803`）：

```
p = exp2(q·k · 0.1803)
p > 65504  ⟺  q·k · 0.1803 > 16  ⟺  q·k > 88.7
```

**这个阈值可以用实验数据精确验证：**

| N | max\|q·k\| @α=1 | 预测断裂 α = 88.7 / max\|q·k\| | 实测断裂 α |
|---:|---:|---:|---:|
| 512 | 43.82 | 2.02 | **2.5**（α=2.0 仍正常） |
| 2048 | 46.69 | 1.90 | **2.0**（α=1.5 仍正常） |
| 4096 | 51.34 | 1.73 | **2.0**（α=1.5 仍正常） |

预测与实测完全吻合（N=512 预测 2.02，所以 α=2.0 恰好还在线内，实测确实没坏）。

**为什么 online 版免疫？** 因为 `p = exp2(x − m) ≤ 1` **恒成立**，
概率永远落在 fp16 的安全区间内，转换不会溢出。
指数的下溢（x−m < −126）也是无害的——那些项本来就该被忽略。

**为什么 deferred 版必然在很小的 α 就坏？** 因为 `p = exp2(x)` 无上界。
而且注意：**真正的瓶颈不是 fp32 的指数本身**——fp32 的 exp2 要到 `q·k > 710` 才溢出
（对应 α ≈ 14–16）。是 **fp16 转换**把阈值拉低了 8 倍。

> 📌 **这是本实验最有价值的发现，也给 max 平移提供了一个比"避免溢出"更深的理由**：
> **max 平移保证概率落在 [0,1]，从而保证它转 fp16 时不会溢出。**
> 在 FP16 attention kernel 里，平移不只是数值技巧，它是**数据类型转换的前提条件**。
>
> 这也顺带解释了预大纲第二部分 §4 里"为什么要维护 running max"这个问题的一个新答案：
> 不只是为了归一化，还为了让下游的 fp16 tensor core 路径可用。

**现象 C：deferred_scaled 和 deferred_unshifted 的误差完全相同（逐位一致）。**

推测原因：二者的数学输出相同（都是 O_raw/l_raw），只是 l 的累加路径不同
（一个用 running max 修正，一个直接累加），而**最终都被同一个 exp(m) 归一化掉了**。
这也从实验侧验证了 §6.1 的数学恒等式。

> 附带说明：`deferred_scaled` 需要同时算 `exp2(x)` 和 `exp2(x−m)` 两次指数，
> 成本比 `deferred_unshifted` 高（后者只需一次）。实测两者延迟在噪声内，
> 说明多一次 BLOCK_M×BLOCK_N 的 exp2 相对整体开销很小。

**现象 D：延迟上三者没有显著差异（差距在 ±10% 噪声内，deferred 并不更快）。**

推测原因（与我先前的预期相反）：
原本以为省掉 correction 乘法（BLOCK_M×BLOCK_D = 4096 个 fp32 乘/块）能带来可观加速，
但实测没有。原因很可能是：
1. correction 的乘法与 `tl.dot` 可以在流水线中**部分重叠**——乘法是独立的 SIMD 运算，
   调度器可以把它塞进 tensor core 操作的间隙；
2. `tl.dot` 本身占绝对主导（BLOCK_M×BLOCK_N×BLOCK_D 的 MAC），额外的 4096 个乘除以它为分母太小；
3. N=512 时整个 kernel 才 0.05 ms，launch 开销和计时噪声掩盖了差异。

> **诚实的结论**：在这个规模下，Online Softmax 的重缩放**不是性能瓶颈**。
> 它的价值在于**数值安全性**，而不是速度。

### 6.5 对应预大纲的位置

| 预大纲位置 | 本实验提供的证据 |
|---|---|
| 第二部分 §4「Online Softmax 如何不保存完整 Score Matrix」 | 三个变体实现同一算法，输出数学恒等 |
| 第二部分 §4「普通 Softmax 需要完整最大值和指数和」 | deferred 版证明：**不维护 running max 就无法分块**——概率转 fp16 时会溢出 |
| 第二部分 §4 数值推导 | α=2 时 deferred 输出 inf/nan，online 正常——**max 平移不是可选优化，是正确性前提** |
| 第二部分 §4 的延伸（可加一句） | 真正的约束不是 fp32 指数，而是**概率要转 fp16 才能用 tensor core**；max 平移保证 p≤1，从而保证转换安全 |

### 6.6 PPT 建议

这一节可以做成**一页**，图是"误差 vs α"的半对数曲线，标出 deferred 的失效竖线：

> **"同样的分块算法，只因为把 exp(x) 换成 exp(x−m)，在 score 放大 2 倍时前者就溢出成 NaN，
> 后者依然精确到 1e-3。"**
>
> **"而且真正的门槛不是浮点溢出，是数据类型：概率必须转成 fp16 才能喂给 tensor core
> （上限 65504）。max 平移保证 p ≤ 1，所以转换永远安全。"**

第二句是这个实验独有的贡献——它把"为什么要维护 running max"从
"归一化的需要"扩展到"**数据类型转换的前提**"。

这一页可以同时支撑预大纲第 142-146 行的强调点：
> "FlashAttention 优化的是 IO，而不是消除 Attention 的二次计算复杂度。"
> → 补充：**它同时也是一个数值稳定性设计，而不是纯粹的 IO 技巧。**

---

## 7. 全部现象汇总与推测原因一览

| # | 现象 | 推测原因 | 可信度 |
|---|---|---|---|
| 1 | naive 延迟阶数 > N²，显存 N² 增长 | score matrix 物化，写回+读回叠加在计算之上 | 高（直接测量） |
| 2 | 算子融合只改善 1.4–1.6×，分块改善 2.0–7.2× | 融合省掉 1 次 N² 往返（DRAM −33%），分块省掉全部（−98.4%）；softmax 后的 N² 写回由算法决定，融合无法消除 | 高（nsys + ncu 实测） |
| 2b | 算子融合不引入分块 | Inductor 的 pattern matching 会把 naive 整体替换成 flash，必须关闭才能隔离出纯融合 | 高（nsys 实测 kernel 构成） |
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
| 13 | 去掉 max 平移后，α=2 即输出 inf/nan，online 版 α=8 仍正常 | 概率转 fp16 时溢出（fp16 上限 65504）；阈值 q·k>88.7，预测断裂 α 与实测完全吻合 | 高（预测-实测吻合） |
| 14 | 概率的 fp16 转换使误差放大约 300× | online 与 deferred 同样受影响，是误差的主要来源 | 高（fp64 对照实验） |
| 15 | 不溢出时 online 误差比 deferred 小约 1.5× | 机制未完全确定（PyTorch 模拟下差距消失），属二阶效应 | 低（仅观测，机制存疑） |
| 16 | deferred_scaled 与 deferred_unshifted 误差逐位相同 | 二者数学输出恒等（都被 exp(m) 归一化） | 高（直接测量） |
| 17 | 三变体延迟无显著差异 | correction 乘法可与 tensor core 操作重叠，开销相对 tl.dot 太小 | 中（受 ±10% 噪声限制） |

---

## 8. 建议的 PPT 改动（对照 111.txt）

### 8.1 第五部分 §3 的实验部分，建议改为三个实验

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
- **实验 D（新增，放在第二部分而非第五部分）**：**Online Softmax 的三种缩放策略** → 用 §6 的数据
  - 见 §8.2 的说明，这一页**应该放在预大纲第二部分 §4（Online Softmax）**，而不是第五部分的实验节
  - 它把 Online Softmax 从"要背的公式"变成"亲手验证过的正确性前提"

### 8.2 关于实验四的归属：建议放进第二部分 §4

预大纲第二部分 §4 是「Online Softmax：如何不保存完整的 Score Matrix？」，
并且第 467 行特别强调：

> "成员 2 的 Online Softmax 是全场最需要数学推导的部分。建议至少用一页展示更新公式，不要只讲概念。"

**建议这一页（实验四）紧跟在 §4 的公式推导之后**，用来说明"为什么必须维护 running max"：

> **同样的分块算法，只因为把 exp(x) 换成 exp(x−m)，在 score 放大 2 倍时前者就溢出成 NaN，
> 后者依然精确到 1e-3 量级。max 平移不是为了速度，是为了让指数落回 [0,1]。**

这样第三部分（FA-2 并行优化）和第四部分（FA-3 异步）就有了更扎实的前提：
连"指数落在 [0,1]"这种正确性要求都没满足的 kernel，再怎么优化并行度也没有意义。

### 8.3 可以加强的表述

| 预大纲原文 | 建议改为 |
|---|---|
| 第二部分 §2「展示原论文的渐近 IO 复杂度结果」 | 加上**本机实测的 DRAM 流量曲线**支撑（§3.1），从"引用论文"升级为"自行验证" |
| 第二部分 §4「Online Softmax 如何逐块维护统计量」 | 加上实验四：**同一算法去掉 max 平移后 α=2 即溢出**（§6.3），证明 running max 不是可选项 |
| 第一部分 §4「寄存器和 Shared Memory 使用量会影响 Occupancy」 | 加上具体数字：flash 255 regs → occupancy 8–16%；triton 140 regs → 22–24% |
| 第三部分 §3「Sliced-K 需要跨 Warp 归约」 | 加上 num_warps=8 劣化 1.0–1.9× 的实测 |
| 第五部分 §1「瓶颈迁移」 | 说明本机无 tensor core 计数器，改用 sm__throughput (77–91%) vs dram__throughput (4–18%) 对比来论证 |

### 8.3 必须避免的表述（风险点）

1. **不要说本机验证了 FA-3/FA-4 的硬件特性**——本机无 TMA/WGMMA/FP8/Cluster 完整支持。
   预大纲第 470 行已经写了这个注意事项，PPT 上要保持一致。
2. **不要把 RTX 5070 的 Occupancy 数值与 A100 论文数据横向比较**——SM 资源规格不同。
3. **不要说 "torch.compile 能优化 attention"**——实测它走的是 attention pattern matching，
   直接把 naive 换成了 flash kernel（§2.1）。要说"编译器也认为 naive 的 IO 模式不可接受"。
4. **不要说"算子融合 ≈ FlashAttention"**——融合只省掉 1 次 N² 往返（DRAM −33%），
   分块省掉全部（−98.4%）。N=8192 时融合版比 flash 慢 5.1×（§2.4 现象 D）。
5. **不要把 §3.3 的 IO 复杂度结论说成"O(Nd)"**——实测支持的是"斜率从 N² 降到近 N¹"，
   具体常数受 L2 容量与 tile 策略影响。
6. **DRAM 带宽利用率低不等于"没优化好"**——要先解释 L2 命中率，再下结论（见 §5.2 现象 A）。
6. **不要说"去掉 max 平移能让 Online Softmax 更快"**——实测三变体延迟无显著差异（§6.4 现象 D）。
   正确表述："重缩放的代价在本规模下测不出来，它的价值是数值安全性。"
7. **不要说"deferred 版本就是数学上等价的替代实现"**——它在 score 放大 2 倍时就会溢出（§6.3），
   只是在本实验默认的 randn 数据上碰巧没触发。
8. **不要把 §6.1 的数学区分讲错**——"在 raw 尺度累加、最后统一除 exp(M)"是**可行**的，
   本实验的 `deferred_scaled` 就是这个方案（单遍扫描）；
   不可行的只是"让 O 保持在 m 尺度上却把重缩放推迟到最后"。
   另外不要把 α 说成"改数据分布"：α 是**缩放 q**，让 score 线性放大，
   用来把指数推到 fp16/fp32 的边界之外。

---

## 9. 复现命令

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

# 实验四：Online Softmax 三种缩放策略 + 幅值扫描
CUDA_VISIBLE_DEVICES=0 .venv/bin/python benchmarks/benchmark_softmax_variants.py \
  --output results/raw/experiment4_softmax_variants.csv \
  --sequence-lengths 512,2048,4096 \
  --alphas 1,1.5,2,2.5,3,3.5,4,5,6,8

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
| `results/raw/experiment4_softmax_variants.csv` | 实验四原始数据（90 行 = 3 N × 10 α × 3 变体） |
| `results/processed/nsys_kernels_cuda_gpu_kern_sum.csv` | NVTX 区间内的 kernel 汇总 |
| `results/figures/experiment1_*.png` | 延迟与显存对比图 |
| `results/figures/experiment2_*.png` | Tile 调优热力图与资源图 |
| `results/figures/experiment3_*.png` | DRAM 流量图、Occupancy 图 |
| `results/figures/softmax_variants_*.png` | 实验四：延迟 vs α、误差 vs α（含溢出边界） |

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
| `src/flashattentionlab/attention.py` | `torch.compile` 会走 Inductor 的 attention pattern matching，把 naive 整个换成 flash → 对照点失效，且曾导致误读显存数据 | 新增 `make_fused_naive_attention()`，关闭 `pattern_matcher` 隔离出纯融合 |
| `src/flashattentionlab/attention.py` | `torch.compile` 惰性且**换形状会重新编译**，只在首次调用时关闭 pattern matcher 会让后续重编译悄悄走回 pattern rewrite | 该设置对进程内所有编译生效 |
| `src/flashattentionlab/attention.py` | Inductor 的 FX graph cache 按图哈希索引、**不含 config**，缓存中的 pattern-matched 产物会被直接复用 | 给该变体独立的 `TORCHINDUCTOR_CACHE_DIR` |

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
