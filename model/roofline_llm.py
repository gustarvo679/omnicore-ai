#!/usr/bin/env python3
"""
OmniCore-AI Phase 0: Roofline & LLM Prefill/Decode Architectural Analyzer
=========================================================================
Quantitative architecture-first modeling tool for comparing how mainstream
AI chips (H100, Edge NPU, and our OmniCore-AI target) behave under real
Transformer workloads (TinyLlama-1.1B and Llama-3-8B).

Core insights demonstrated:
  1. Ridge Point (Peak Compute / Memory Bandwidth) dictates the "Memory Wall".
  2. LLM Prefill (large M) is Compute-Bound -> favors large Systolic Arrays.
  3. LLM Decode (M=1) is severely Memory-Bound -> OI ~= 2 / weight_bytes.
  4. Weight quantization (FP16 -> INT8 -> INT4) & batching directly attack
     the Decode memory wall.
"""

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    peak_ops_per_s: float  # Peak OPs/s (FLOPs or INT8 OPs)
    mem_bw_bytes_per_s: float  # Off-chip memory bandwidth (Bytes/s)
    sram_bytes: int  # On-chip SRAM / Scratchpad capacity
    precision_note: str

    @property
    def ridge_point(self) -> float:
        """Hardware balance point in OPs/Byte."""
        return self.peak_ops_per_s / self.mem_bw_bytes_per_s


@dataclass(frozen=True)
class LLMConfig:
    name: str
    num_layers: int
    d_model: int
    num_q_heads: int
    num_kv_heads: int
    d_ff: int  # SwiGLU intermediate size (3 projections: gate, up, down)

    @property
    def head_dim(self) -> int:
        return self.d_model // self.num_q_heads

    @property
    def d_kv(self) -> int:
        return self.num_kv_heads * self.head_dim


@dataclass(frozen=True)
class WorkloadResult:
    label: str
    total_ops: float
    total_bytes: float
    oi: float
    bound: str
    attainable_tops: float
    utilization_pct: float
    latency_ms: float
    tokens_per_s: float


def analyze_llm_layer_roofline(
    hw: HardwareSpec,
    model: LLMConfig,
    mode: str,  # "prefill" or "decode"
    batch_size: int,
    seq_len: int,  # prompt len for prefill, or kv cache len for decode
    weight_bytes: float,
    act_bytes: float,
) -> WorkloadResult:
    """
    Analytical Roofline model for a full LLM forward pass (all layers).
    Assumes FlashAttention-style tiled SRAM attention (no O(L^2) HBM spill).
    """
    d = model.d_model
    d_kv = model.d_kv
    d_ff = model.d_ff

    # Number of tokens processed in this step
    m_tokens = batch_size * seq_len if mode == "prefill" else batch_size

    # 1. Linear projections per layer: Q, K, V, O + SwiGLU (Gate, Up, Down)
    # Weight element count per layer
    w_elems_per_layer = (
        d * d  # Q
        + d * d_kv  # K
        + d * d_kv  # V
        + d * d  # O
        + 3 * d * d_ff  # SwiGLU Gate, Up, Down
    )
    linear_ops_per_layer = 2.0 * m_tokens * w_elems_per_layer

    # 2. Attention Q*K^T and P*V per layer
    if mode == "prefill":
        # Full causal sequence self-attention: 2 * B * (2 * L^2 * d) -> ~2*B*L^2*d (causal ~half, use full upper bound)
        attn_ops_per_layer = 4.0 * batch_size * (seq_len ** 2) * d
        kv_cache_read_bytes_per_layer = 0.0
        kv_cache_write_bytes_per_layer = 2.0 * batch_size * seq_len * d_kv * act_bytes
    else:
        # Decode: each new token attends to seq_len cached KV tokens
        attn_ops_per_layer = 4.0 * batch_size * seq_len * d
        kv_cache_read_bytes_per_layer = 2.0 * batch_size * seq_len * d_kv * act_bytes
        kv_cache_write_bytes_per_layer = 2.0 * batch_size * 1 * d_kv * act_bytes

    total_ops = model.num_layers * (linear_ops_per_layer + attn_ops_per_layer)

    # Off-chip bytes moved (ideal tiling: weights read once, activations streamed, KV read/written)
    weight_read_bytes = model.num_layers * w_elems_per_layer * weight_bytes
    act_io_bytes = model.num_layers * (2.0 * m_tokens * d * act_bytes)  # input/output residual stream
    kv_io_bytes = model.num_layers * (kv_cache_read_bytes_per_layer + kv_cache_write_bytes_per_layer)
    total_bytes = weight_read_bytes + act_io_bytes + kv_io_bytes

    oi = total_ops / total_bytes
    compute_time_s = total_ops / hw.peak_ops_per_s
    mem_time_s = total_bytes / hw.mem_bw_bytes_per_s
    time_s = max(compute_time_s, mem_time_s)

    bound = "COMPUTE" if compute_time_s >= mem_time_s else "MEMORY"
    attainable_ops_per_s = total_ops / time_s
    utilization_pct = (attainable_ops_per_s / hw.peak_ops_per_s) * 100.0
    tokens_per_s = m_tokens / time_s

    prec_tag = f"W{int(weight_bytes * 8)}A{int(act_bytes * 8)}"
    if mode == "prefill":
        label = f"Prefill (B={batch_size}, L={seq_len}, {prec_tag})"
    else:
        label = f"Decode  (B={batch_size}, KV={seq_len}, {prec_tag})"

    return WorkloadResult(
        label=label,
        total_ops=total_ops,
        total_bytes=total_bytes,
        oi=oi,
        bound=bound,
        attainable_tops=attainable_ops_per_s / 1e12,
        utilization_pct=utilization_pct,
        latency_ms=time_s * 1e3,
        tokens_per_s=tokens_per_s,
    )


def print_analysis(hw: HardwareSpec, model: LLMConfig, scenarios: List[tuple]) -> None:
    print("=" * 104)
    print(
        f"Hardware: {hw.name} | Peak: {hw.peak_ops_per_s / 1e12:.2f} TOPS ({hw.precision_note}) "
        f"| BW: {hw.mem_bw_bytes_per_s / 1e9:.1f} GB/s | Ridge Point: {hw.ridge_point:.1f} OPs/Byte"
    )
    print(f"Model:    {model.name} ({model.num_layers}L, d_model={model.d_model}, d_ff={model.d_ff}, GQA {model.num_q_heads}:{model.num_kv_heads})")
    print("-" * 104)
    header = (
        f"{'Workload':<34} | {'OI (OP/B)':>9} | {'Bottleneck':<10} | "
        f"{'Perf (TOPS)':>11} | {'Util %':>7} | {'Lat (ms)':>9} | {'Tok/s':>9}"
    )
    print(header)
    print("-" * 104)

    for mode, b, l, wb, ab in scenarios:
        res = analyze_llm_layer_roofline(hw, model, mode, b, l, wb, ab)
        print(
            f"{res.label:<34} | {res.oi:>9.1f} | {res.bound:<10} | "
            f"{res.attainable_tops:>11.3f} | {res.utilization_pct:>6.2f}% | "
            f"{res.latency_ms:>9.2f} | {res.tokens_per_s:>9.1f}"
        )
    print()


def main() -> None:
    # Hardware Profiles
    h100_fp16 = HardwareSpec(
        name="NVIDIA H100 SXM",
        peak_ops_per_s=989e12,
        mem_bw_bytes_per_s=3350e9,
        sram_bytes=50 * 1024 * 1024,
        precision_note="FP16/BF16 TensorCore",
    )
    edge_npu = HardwareSpec(
        name="Edge AI SoC (32 TOPS)",
        peak_ops_per_s=32e12,
        mem_bw_bytes_per_s=64e9,
        sram_bytes=4 * 1024 * 1024,
        precision_note="INT8",
    )
    omnicore_p2 = HardwareSpec(
        name="OmniCore-AI Phase2 Target (32x32 @1GHz)",
        peak_ops_per_s=2.048e12,  # 32*32 MACs * 2 OPs * 1 GHz = 2.048 TOPS
        mem_bw_bytes_per_s=64e9,  # 64 GB/s LPDDR/AXI behavioral model
        sram_bytes=512 * 1024,
        precision_note="INT8 Systolic",
    )

    # Real LLM Model Configs
    llama3_8b = LLMConfig(
        name="Llama-3-8B",
        num_layers=32,
        d_model=4096,
        num_q_heads=32,
        num_kv_heads=8,
        d_ff=14336,
    )
    tinyllama_1b = LLMConfig(
        name="TinyLlama-1.1B",
        num_layers=22,
        d_model=2048,
        num_q_heads=32,
        num_kv_heads=4,
        d_ff=5632,
    )

    print("\n>>> OmniCore-AI Phase 0: Roofline & Memory Wall Quantitative Analysis <<<\n")

    # 1. Datacenter H100 on Llama-3-8B
    print_analysis(
        h100_fp16,
        llama3_8b,
        [
            ("prefill", 1, 512, 2.0, 2.0),
            ("decode", 1, 1024, 2.0, 2.0),
            ("decode", 1, 1024, 0.5, 2.0),  # W4A16 quantization
            ("decode", 32, 1024, 2.0, 2.0),  # Continuous batching B=32
            ("decode", 128, 1024, 2.0, 2.0),  # Continuous batching B=128
        ],
    )

    # 2. Edge AI SoC vs OmniCore-AI Target on TinyLlama-1.1B
    tiny_scenarios = [
        ("prefill", 1, 256, 1.0, 1.0),  # W8A8
        ("decode", 1, 512, 1.0, 1.0),  # W8A8 single user
        ("decode", 1, 512, 0.5, 1.0),  # W4A8 quantized weights
        ("decode", 16, 512, 1.0, 1.0),  # Batched B=16
        ("decode", 64, 512, 1.0, 1.0),  # Batched B=64
    ]
    print_analysis(edge_npu, tinyllama_1b, tiny_scenarios)
    print_analysis(omnicore_p2, tinyllama_1b, tiny_scenarios)

    print("Key Architectural Takeaways:")
    print("  1. On H100 (Ridge=295), single-user FP16 Decode has OI ~= 1.0 -> <0.4% compute utilization!")
    print("  2. W4A16 weight quantization cuts memory traffic ~4x, giving nearly 4x Decode speedup.")
    print("  3. OmniCore-AI Phase2 Target (32x32 @1GHz, 64GB/s) has Ridge=32 OPs/Byte:")
    print("     -> Prefill (OI=250+) is firmly COMPUTE-BOUND (ideal to test Systolic Array + Double Buffering).")
    print("     -> Batched Decode (B=16..64) crosses the Ridge Point right where SRAM Tiling & DMA overlap matter most.")


if __name__ == "__main__":
    main()
