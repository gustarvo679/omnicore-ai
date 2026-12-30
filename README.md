# OmniCore-AI: Progressive Heterogeneous AI SoC Learning Project

> **定位**：面向具备资深 FPGA/ASIC/通信基带背景工程师的 **演进式异构 AI 计算 SoC** 实战工程。
> 跳过基础语法与玩具级流水线，直击 **NPU 数据流、存储墙与 Roofline、RISC-V 软硬接口、GPU SIMT 吞吐架构、DPU/NoC 集群互连** 五大核心壁垒，最终形成独立架构与设计主流 AI SoC 的能力。

---

## 1. 顶层架构演进蓝图

```text
                       ┌──────────────────────────────────────┐
                       │   Host / Network Interface (Phase 4) │
                       │  DPU: Packet Parser / RDMA / AllReduce│
                       └──────────────────┬───────────────────┘
                                          │
═══════════════════════╪═════ 2D Mesh NoC / Coherent Interconnect ═════╪═══════════════════════
                       │                  │                            │
         ┌─────────────┴───────┐   ┌──────┴──────────────────┐  ┌──────┴─────────────────┐
         │  RISC-V Control CPU │   │   NPU (DSA Accelerator) │  │   Mini-SIMT GPU Core   │
         │  (Phase 1)          │   │   (Phase 2 - 当前推进)   │  │   (Phase 3)            │
         │ • RV64 + MMU + Cache│   │ • Systolic Cube (GEMM)  │  │ • Warp Scheduler (GTO) │
         │ • OoO / RVV 向量扩展 │   │ • Vector SFU (Softmax等) │  │ • SIMT Divergence/Mask │
         │ • 任务编排与驱动控制  │   │ • 2D/3D Async DMA (TMA) │  │ • Banked RF + SharedMem│
         └─────────────────────┘   │ • Explicit Scratchpad   │  │ • Warp MMA Tensor Core │
                                   └──────┬──────────────────┘  └──────┬─────────────────┘
                                          └─────────────┬──────────────┘
                                                        ▼
                                     ┌─────────────────────────────────────┐
                                     │ Shared L2/LLC + HBM/DDR Behavioral  │
                                     │ Memory Model (Bandwidth/Latency)    │
                                     └─────────────────────────────────────┘
```

---

## 2. 实战推进路线（正反馈优先）

- [x] **Phase 0（已跑通）**：架构性能建模（Roofline & LLM Prefill/Decode 分析器）+ `N×N` Weight-Stationary 脉动阵列最小 NPU 垂直切片（SystemVerilog + Verilator + Cocotb + Perfetto Trace 流水线剖析）
- [ ] **Phase 2（下一站 - NPU 主战场）**：解耦四引擎（Scalar / 2D Async DMA / Systolic Cube / Vector SFU）+ 自定义 ISA + Python Tiling 调度器 → 端到端跑通量化 Transformer Block 并优化 MFU > 70%
- [ ] **Phase 1（RISC-V CPU）**：RV64 特权级/MMU(Sv39)/Cache + 乱序核心(OoO)或 RVV 1.0 协处理器接口
- [ ] **Phase 3（GPU SIMT）**：Warp Scheduler(GTO)、Scoreboard、分支发散(IPDOM)、Banked RF/SharedMem + Warp MMA Tensor Core
- [ ] **Phase 4（DPU & NoC 集群互连）**：2D Mesh NoC (VC + Credit)、Cache 一致性、RDMA/AllReduce 硬件卸载与多节点联调

详细计划见 [docs/roadmap.md](docs/roadmap.md)。

---

## 3. 快速体验（Quick Start）

```bash
# 1. 运行 Roofline & LLM 推理瓶颈定量分析 (对比 H100 / 边缘端 NPU / OmniCore 目标规格)
make model

# 2. 运行 Phase 0 脉动阵列 RTL 仿真 (Verilator + Cocotb + NumPy Golden 校验)
#    并自动导出 Perfetto 流水线时间轴 Trace
make sim
```

仿真完成后，打开 [ui.perfetto.dev](https://ui.perfetto.dev/) 加载 `verif/traces/npu_gemm_trace.json`，即可像 NVIDIA Nsight Systems 一样直观看到 **Weight Load 开销、Prefill（大 Batch 高利用率）与 Decode（小 Batch 气泡吞噬算力）** 的逐拍硬件行为。

---

## 4. 目录结构

```text
omnicore-ai/
├── docs/
│   ├── roadmap.md                         # 演进式学习与里程碑规划
│   ├── specs/phase0_npu_slice_spec.md     # Phase 0 脉动阵列微架构规格书
│   └── arch_notes/                        # 主流 AI 芯片架构拆解笔记
├── model/
│   └── roofline_llm.py                    # Roofline 与 LLM Prefill/Decode 定量建模器
├── rtl/
│   ├── npu/                               # SystemVerilog NPU 核心 RTL
│   ├── cpu/                               # (Phase 1) RISC-V 核心
│   ├── gpu/                               # (Phase 3) Mini-SIMT GPU 核心
│   ├── dpu_noc/                           # (Phase 4) NoC 与 DPU 引擎
│   ├── common/                            # 通用 RTL 基础构件
│   └── soc/                               # SoC 顶层集成
├── sw/                                    # 微编译器、Tiling 调度器与测试用例
└── verif/
    ├── cocotb/                            # Verilator + Cocotb 联合仿真与 Trace 导出
    └── traces/                            # Perfetto JSON 波形输出目录
```
