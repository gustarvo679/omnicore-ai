# Phase 0 硬件规格书：Weight-Stationary 脉动阵列核心 (`npu_gemm_core`)

## 1. 设计目标

构建 OmniCore-AI 的第一个端到端可仿真、可量化性能剖析的 NPU 计算核心垂直切片，完成以下核心矩阵乘加原语：

$$D_{[M, N]} = A_{[M, K]} \cdot B_{[K, N]} + C_{[M, N]}$$

- **数据类型**：输入激活 $A$ 与权重 $B$ 为 `INT8`（有符号补码），累加输入 $C$ 与输出 $D$ 为 `INT32`。
- **数据流模式**：**Weight-Stationary（权重驻留型，对标 Google TPU v1/v4）**。
  - 权重矩阵 $B_{[K, N]}$ 驻留在 `ROWS × COLS` 阵列内部寄存器中（`ROWS = K_TILE`, `COLS = N_TILE`）。
  - 激活 $A$ 从左向右逐拍脉动流动；部分和（Partial Sum）从上向下逐拍累加。
- **K 维度分块支持**：提供原生 `psum_in`（偏置/上一 K-tile 部分和）端口，天然支持大矩阵分块累加。

---

## 2. 模块层次与微架构

```text
                       w_load_en, w_in_top[0..COLS-1]
                       psum_in[0..COLS-1] ──► [Bias Skew: delay c cycles]
                                                       │
                                                       ▼
in_valid ──► [Valid Pipeline]      ┌─────────────────────────────────────┐
a_in[0..ROWS-1] ──► [Act Skew] ──► │  systolic_array (ROWS × COLS PEs)   │
                    (delay r cyc)  │   PE(r,c): psum_out <= psum_in      │
                                   │                      + a_in * w_reg │
                                   │            a_out    <= a_in         │
                                   └───────────────────┬─────────────────┘
                                                       │ psum_out[0..COLS-1]
                                                       ▼
                                   [Output De-skew: delay (COLS-1-c) cyc]
                                                       │
                                                       ▼
                                          out_valid, d_out[0..COLS-1]
```

### 2.1 权重加载时序（Shift-Chain Loading）
- 当 `w_load_en = 1` 时，阵列各列组成垂直移位寄存器链，逐拍从 `w_in_top` 移入权重。
- 为使加载结束后 `PE(r, c)` 恰好持有 `B[r, c]`，需连续 `ROWS` 拍按**倒序行**喂入：
  - Cycle 0：`w_in_top[c] = B[ROWS-1, c]`
  - Cycle 1：`w_in_top[c] = B[ROWS-2, c]`
  - ...
  - Cycle `ROWS-1`：`w_in_top[c] = B[0, c]`
- **架构演进思考（Phase 2 预告）**：当前 Phase 0 采用单份权重寄存器，加载权重时不能同时计算（产生明显 Weight Load 气泡）。Phase 2 将升级为 **Double-Buffered Shadow Weight Registers**，实现权重预加载与计算 100% 重叠。

### 2.2 精确逐拍对齐推导
- 设 `in_valid` 在第 $t = m$ 拍送入行向量 $A[m, 0..\text{ROWS}-1]$ 与 $C[m, 0..\text{COLS}-1]$：
  1. **激活 Skew**：第 $r$ 行经 $r$ 拍寄存器延迟，在第 $m + r$ 拍进入 `PE(r, 0)`；每跨一列延迟 1 拍，因此 $A[m, r]$ 精确在第 $m + r + c$ 拍到达 `PE(r, c)`。
  2. **累加输入 Skew**：第 $c$ 列 `psum_in[c]` 经 $c$ 拍延迟，精确在第 $m + c$ 拍进入 `PE(0, c)`，与 $A[m, 0]$ 对齐。
  3. **向下累加**：每行累加寄存 1 拍，经过 `ROWS` 行后，结果 $D[m, c]$ 在第 $m + \text{ROWS} + c$ 拍离开底部 `PE(ROWS-1, c)`。
  4. **输出 De-skew**：第 $c$ 列再经 $(\text{COLS} - 1 - c)$ 拍延迟，所有列精确对齐在同一拍输出：
     $$t_{\text{out}}(m) = m + \text{ROWS} + \text{COLS} - 1$$
- **总流水线延迟（Fixed Latency）**：`ROWS + COLS - 1` 个时钟周期。

---

## 3. 内建硬件性能计数器（PMU / DFD）

为支持架构级性能剖析（Perfetto Trace + 利用率统计），`npu_gemm_core` 原生暴露以下性能计数信号：

| 信号名 | 含义 |
| :--- | :--- |
| `perf_total_cycles` | 自上次 `perf_clear` 以来的总周期数 |
| `perf_wload_cycles` | 权重加载占用周期数（权重加载开销） |
| `perf_active_in_cycles` | 有效计算向量发射周期数（`in_valid` 有效拍数） |
| `perf_valid_out_cycles` | 有效结果输出周期数（`out_valid` 有效拍数） |
| `perf_array_busy` | 阵列内部仍有在途计算波前（用于区分活跃计算与彻底空闲） |

**阵列有效利用率（Effective Array Utilization）**：
$$\text{Util} = \frac{\text{perf\_valid\_out\_cycles}}{\text{perf\_total\_cycles}}$$
通过对比不同 Tile 尺寸与不同 Batch Size（`M=1` Decode vs `M=32` Prefill），可直接在 RTL 仿真中量化流水线 Fill/Drain 与权重加载造成的算力损失。
