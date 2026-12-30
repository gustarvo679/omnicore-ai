# OmniCore-AI 演进式学习与架构实战路线图

> **目标人群定位**：具备 10 年 FPGA/ASIC/通信基带开发功底，擅长流水线、时序、DMA、反压流控与一线 Debug，希望在最短时间内打通 **NPU / RISC-V CPU / GPU / DPU** 核心微架构与软硬协同，迈向 AI 芯片架构师级别。

---

## 学习策略：为什么采用“Phase 0 + NPU 先行”？

1. **高正反馈启动**：相比从枯燥的 RISC-V 指令译码写起，NPU 脉动阵列的数据流、乒乓缓冲与基带 DSP 高度亲和，第一天就能跑通真实矩阵乘、对拍数值、看到 Roofline 瓶颈与 Perfetto 硬件时间轴。
2. **自顶向下（Architecture-First）**：所有模块先做 **Python 定量性能建模**，再写 **SystemVerilog RTL**，再用 **Cocotb + Perfetto Trace** 剖析每一拍停顿原因，杜绝“盲写代码”。
3. **造轮子与读真芯结合**：高 ROI 核心微架构手写 SystemVerilog；工业级庞大外围系统（完整 Linux CPU、完整 OpenCL 编译器）通过源码解剖（XiangShan / Gemmini / Vortex / Corundum）补齐认知。

---

## 阶段规划与验收里程碑

### Phase 0：方法论基建与最小 NPU 垂直切片（已完成搭建）
- **核心能力**：建立 Roofline 量化直觉 + Verilator/Cocotb 敏捷验证流 + Perfetto 硬件行为可视化。
- **交付物**：
  - `model/roofline_llm.py`：量化对比不同硬件在 LLM Prefill vs Decode 下的计算/带宽瓶颈。
  - `rtl/npu/{systolic_pe,systolic_array,npu_gemm_core}.sv`：参数化 `N×N` Weight-Stationary 脉动阵列，含输入 Skew、Bias/K-Tiling 累加输入 Skew、输出 De-skew 与内建硬件性能计数器（PMU）。
  - `verif/cocotb/test_npu_gemm_core.py`：随机矩阵 + K 维度分块累加测试 + Decode(`M=1`) vs Prefill(`M=32`) 利用率对比 + Perfetto JSON Trace 自动导出。

### Phase 2（第一主战场）：解耦式 NPU 与 Transformer 端到端落地（预计 6~8 周）
- **架构对标**：Google TPU v4/v5 + 华为昇腾达芬奇（Cube/Vector/Scalar/MTE 解耦）。
- **核心子模块**：
  1. **Shadow-Buffered Systolic Array**：双缓冲权重寄存器（计算当前 Tile 时后台预加载下一 Tile 权重，隐藏 Weight Load 气泡）。
  2. **片上多 Bank Scratchpad（Weight Buffer / Activation UB / Accumulator）**：显式片上存储管理，理解 Bank Conflict 与地址映射。
  3. **2D/3D 异步 DMA（TMA 雏形）**：支持 Strided 访存与硬件自动 Zero-Padding，实现与 Cube 的 Ping-Pong 重叠。
  4. **Vector / SFU 引擎**：实现 RMSNorm、Softmax（Online Safe Softmax）、RoPE、SwiGLU、INT8/FP8 量化反量化。
  5. **微型指令集（ISA）+ Python Tiling 调度器**：输入 PyTorch Transformer 层，自动分块、分配 SRAM、插入同步 Barrier 并下发指令流。
- **验收标准**：Verilator 跑通量化 TinyLlama 单层（Attention + FFN），对比 PyTorch 精度达标，通过 Perfetto 优化将 MFU 从 <25% 提升至 >70%。

### Phase 1（补齐通用计算与软硬契约）：RISC-V CPU 与控制面（预计 4~6 周）
- **核心攻坚**：跳过简单五级流水，直击 **特权级（M/S/U）+ 异常中断 + 虚拟内存（Sv39 MMU/PTW/TLB）+ I$/D$ Cache + 内存一致性屏障（FENCE）**。
- **进阶选修**：实现精简乱序核心（Rename + ROB + Issue Queue + Store Buffer）或挂载 **RVV 1.0 向量协处理器接口（CV-X-IF / RoCC）**。
- **系统衔接**：用该 RISC-V 核作为 Host/Control Core，通过 MMIO/Command Queue 控制 Phase 2 的 NPU 执行任务。

### Phase 3（参透 NVIDIA 统治力）：Mini-SIMT GPU 微架构（预计 6~8 周）
- **核心攻坚**：对比 NPU 静态确定性调度，体会 GPU 动态吞吐隐藏延迟的哲学。
- **手写核心模块**：
  1. **Warp Scheduler（RR vs GTO）** 与 **Scoreboard**（解决 RAW/WAW/WAR）。
  2. **SIMT 分支发散控制**（Active Mask + IPDOM Reconvergence Stack）。
  3. **多 Bank 超大 Register File + Operand Collector** 与 **Shared Memory Bank Conflict 检测**。
  4. **LSU Memory Coalescing**（合并同 Warp 32 线程的访存请求）。
  5. **Warp 级 Tensor Core（MMA 指令）**：将 Phase 2 的矩阵乘阵列融入 SIMT 流水线。
- **开源源码对标**：剖析 **Vortex GPGPU** 完整工具链与硬件实现。

### Phase 4（发挥通信基带壁垒）：DPU、2D Mesh NoC 与 AI 集群互连（预计 6~8 周）
- **核心攻坚**：从单核架构师跃升为 **数据中心级 AI SoC / Scale-up 架构师**。
- **手写核心模块**：
  1. **2D Mesh NoC Router**：XY 维序路由、虚拟通道（VC）、Credit-based 流控、死锁验证。
  2. **缓存一致性协议**：基于 Directory 的简版 MESI/CHI 协议验证。
  3. **DPU 数据面与集合通信卸载**：P4 风格 Match-Action 解析流水线 + 简版 RoCEv2 零拷贝引擎 + **硬件 Ring/Tree AllReduce 规约引擎**。
- **终极验收**：RISC-V + NPU + GPU + DPU 挂接同一 NoC，完成双节点模拟张量并行（TP=2）与硬件 AllReduce 同步。

---

## 架构拆解笔记清单（`docs/arch_notes/`）

- [x] `01_memory_wall_and_roofline.md`：存储墙、Roofline 模型与 LLM Prefill/Decode 硬件本质
- [ ] `02_systolic_vs_simd_dataflow.md`：脉动阵列（WS/OS/RS）vs SIMD Cube 的 PPA 权衡
- [ ] `03_nvidia_gpu_evolution_volta_to_blackwell.md`：Volta → Hopper → Blackwell 架构演进复盘
- [ ] `04_tpu_ascend_groq_comparison.md`：Google TPU vs 华为昇腾 vs Groq LPU 设计哲学对比
- [ ] `05_scaleup_nvlink_ualink_rdma.md`：AI 集群 Scale-up / Scale-out 互连与 DPU 演进
