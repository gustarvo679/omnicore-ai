# 架构笔记 01：存储墙、Roofline 模型与 LLM 的硬件本质

> **写给 10 年基带/ASIC 工程师的速通视角**：
> 在无线基带里，算法复杂度通常受限于采样率与帧结构（如 5G NR slot 时长），多数模块是吞吐确定的流式数据通路（Streaming Pipeline），权重/系数规模极小（几 KB 就能放进片上 SRAM）。
> 而在现代 AI（尤其是 LLM Transformer）中，模型参数动辄 **10 GB ~ 1 TB**，**片上 SRAM 永远装不下整个模型**。因此，AI 芯片架构的第一性原理不是“把 MAC 做多快”，而是**“如何用最少的数据搬运次数喂饱 MAC”**。

---

## 1. 算术强度（Operational Intensity）与 Roofline 模型

任何计算任务在给定硬件上的实际性能上限（Attainable Performance）由 Roofline 公式决定：

$$\text{Perf}_{\text{attainable}} = \min\Big(\text{Peak FLOPs}, \; \text{Memory Bandwidth} \times \text{OI}\Big)$$

其中：
- **算术强度（OI, Operational Intensity）** $= \frac{\text{总计算量 (FLOPs)}}{\text{片外访存数据量 (Bytes)}}$，单位为 $\text{FLOPs/Byte}$。
- **硬件拐点（Ridge Point / Machine Balance）** $= \frac{\text{Peak FLOPs}}{\text{Memory Bandwidth}}$。
  - 若任务 $\text{OI} < \text{Ridge Point}$ → **Memory-Bound（带宽受限）**：算力单元大面积空转，堆再多 MAC 也没用！
  - 若任务 $\text{OI} > \text{Ridge Point}$ → **Compute-Bound（算力受限）**：算力单元吃满，优化重点转为减少流水线气泡、提高频率与阵列规模。

### 直观感受主流芯片的 Ridge Point（以 FP16/BF16 Tensor Core 为例）

| 芯片 / 架构 | 峰值算力 (FP16/BF16) | 片外内存带宽 | Ridge Point (FLOPs/Byte) | 架构启示 |
| :--- | :---: | :---: | :---: | :--- |
| NVIDIA H100 SXM | 989 TFLOPS | 3.35 TB/s (HBM3) | **~295** | 每搬 1 Byte 权重/激活，至少复用 295 次计算才能吃满算力 |
| NVIDIA B200 (FP8) | ~4500 TFLOPS | 8.0 TB/s (HBM3e) | **~562** | 算力增速远快于 HBM 带宽增速，**存储墙越来越高** |
| 典型边缘 AI SoC (INT8) | 32 TOPS | 64 GB/s (LPDDR5) | **~500** | 边缘端同样极度受限于 DDR 带宽 |

---

## 2. 矩阵乘（GEMM）为什么是 AI 芯片的心脏？

考虑线性层 $Y_{[M, N]} = X_{[M, K]} \cdot W_{[K, N]}$（权重精度 $b_w$ 字节，激活精度 $b_a$ 字节）：
- **计算量**：$2 \cdot M \cdot N \cdot K$ FLOPs（1 次 MAC = 2 FLOPs）。
- **理想最小访存量**（假设片上 SRAM 足够大，每个元素只从 HBM 读/写一次）：
  $$\text{Bytes} = b_a \cdot M K + b_w \cdot K N + b_a \cdot M N$$

由此立刻看出 LLM 推理的两个极端阶段为什么**对芯片架构提出完全矛盾的需求**：

### 阶段 A：Prefill（提示词处理，Batch/Token 数 $M \gg 1$，例如 $M = 1024$）
- 当 $M, N, K$ 都很大时，权重 $W$ 被 $M$ 个 token 共享复用：
  $$\text{OI} \approx \frac{2 M N K}{b_w K N + b_a M K + b_a M N} \gg \text{Ridge Point}$$
- **本质**：**Compute-Bound（计算受限）**。
- **硬件收益**：大脉动阵列（如 `128×128`）、高算力密度、FP8/INT8 乘加器直接决定 TTFT（首字延迟）。

### 阶段 B：Decode（自回归逐字生成，单用户 $M = 1$）
- 矩阵乘退化为 **GEMV（向量-矩阵乘）**：
  $$\text{OI} \approx \frac{2 \cdot 1 \cdot N \cdot K}{b_w \cdot K \cdot N} = \frac{2}{b_w}$$
- 如果权重是 FP16（$b_w = 2$ Bytes），则 **$\text{OI} \approx 1\text{ FLOPs/Byte}$**！
- 在 Ridge Point = 295 的 H100 上，单用户 FP16 Decode 的理论最高算力利用率只有 **$1 / 295 \approx 0.34\%$**！超过 99.6% 的 Tensor Core 都在干等 HBM 搬运权重！

---

## 3. 从 Roofline 直接推导现代 AI 芯片的所有关键演进

一旦看懂了上面的公式，过去 5 年所有主流 AI 芯片与算法创新瞬间串成一条线：

1. **为什么都在卷 W4A16 / FP8 / MXFP4 低比特量化？**
   - 在 Decode 阶段，$\text{OI} = 2 / b_w$。权重从 FP16 ($2\text{B}$) 压到 INT4 ($0.5\text{B}$)，直接让访存量减为 $1/4$，Decode 速度近乎线性提速 **4 倍**！
2. **为什么 KV Cache 与 FlashAttention 如此重要？**
   - Attention 层在长上下文下需反复读取历史 KV Cache，显存容量与带宽双双爆炸。**FlashAttention** 通过 SRAM Tiling（算子融合）避免将 $O(L^2)$ 中间注意力矩阵写回 HBM，本质上是**软件层面主动拉高 OI**。
3. **为什么需要 Continuous Batching / Speculative Decoding？**
   - 都是为了人为把 $M$ 从 $1$ 放大到 $32 \sim 256$，把任务从 Roofline 左侧的 Memory-Bound 推向拐点右侧。
4. **为什么 Groq LPU 敢完全放弃 HBM、只用片上 SRAM？**
   - 片上 SRAM 带宽可达 **80 TB/s**（HBM 的 20~30 倍），把 Ridge Point 压得极低，专为低 Batch 极致低延迟 Decode 而生——代价是单芯容量仅几百 MB，需要多卡级联。
5. **为什么我们的 Phase 0 实验专门对比 `M=1` 与 `M=32`？**
   - 运行 `make model` 和 `make sim` 后，你将在自己的 SystemVerilog 脉动阵列里亲眼看到：**即使不考虑片外 HBM，仅片上权重加载（Weight Load）与脉动阵列排空（Pipeline Fill/Drain）气泡，就会把 `M=1` 的硬件利用率压低到个位数，而 `M=32` 则接近满载！**
