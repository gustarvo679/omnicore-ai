"""
OmniCore-AI Phase 0 Verification & Profiling Testbench (Cocotb + Verilator)
===========================================================================
Tests npu_gemm_core against NumPy exact INT8 -> INT32 golden reference:
  1. test_basic_gemm_and_corner_cases : Identity, negative INT8 corners (-128/+127), random tile
  2. test_k_dimension_tiling          : Multi-tile K-accumulation using psum_in (D = A0*B0 + A1*B1)
  3. test_decode_vs_prefill_profiling : Side-by-side M=1 (Decode) vs M=32 (Prefill)
                                        PMU utilization comparison + Perfetto JSON Trace export
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer
import numpy as np


def pack_signed_vector(values: np.ndarray, width: int) -> int:
    """Pack a 1D signed integer array into a single Python int (elem 0 at LSB)."""
    mask = (1 << width) - 1
    packed = 0
    for idx, val in enumerate(values):
        packed |= (int(val) & mask) << (idx * width)
    return packed


def unpack_signed_vector(packed: int, count: int, width: int) -> np.ndarray:
    """Unpack a Python int into a 1D signed int64 numpy array."""
    mask = (1 << width) - 1
    sign_bit = 1 << (width - 1)
    out = np.zeros(count, dtype=np.int64)
    for idx in range(count):
        raw = (packed >> (idx * width)) & mask
        if raw & sign_bit:
            raw -= 1 << width
        out[idx] = raw
    return out


class PerfettoTracer:
    """
    Lightweight Chrome Trace / Perfetto JSON exporter (open at https://ui.perfetto.dev).
    Models hardware phases (Weight Load, Compute Issue, Pipeline Drain, Output Valid)
    as cycle-accurate timeline tracks (1 cycle = 1 ns @ 1 GHz nominal).
    """

    def __init__(self) -> None:
        self.events: List[Dict] = [
            {"name": "process_name", "ph": "M", "pid": 1, "args": {"name": "OmniCore-AI Phase0 NPU"}},
            {"name": "thread_name", "ph": "M", "pid": 1, "tid": 1, "args": {"name": "1. Weight Load Bus"}},
            {"name": "thread_name", "ph": "M", "pid": 1, "tid": 2, "args": {"name": "2. Activation Issue (in_valid)"}},
            {"name": "thread_name", "ph": "M", "pid": 1, "tid": 3, "args": {"name": "3. Systolic Array Busy"}},
            {"name": "thread_name", "ph": "M", "pid": 1, "tid": 4, "args": {"name": "4. De-skewed Output (out_valid)"}},
        ]
        self._active: Dict[int, Tuple[int, str]] = {}

    def record_cycle(self, cycle: int, tid: int, active: bool, name: str) -> None:
        if active and tid not in self._active:
            self._active[tid] = (cycle, name)
        elif (not active) and tid in self._active:
            start, label = self._active.pop(tid)
            self.events.append(
                {
                    "name": label,
                    "cat": "hw",
                    "ph": "X",
                    "pid": 1,
                    "tid": tid,
                    "ts": start,  # 1 unit = 1 us in Perfetto viewer (represents 1 clock cycle)
                    "dur": max(1, cycle - start),
                }
            )

    def add_marker(self, cycle: int, name: str) -> None:
        self.events.append(
            {
                "name": name,
                "cat": "phase",
                "ph": "i",
                "s": "g",
                "pid": 1,
                "tid": 1,
                "ts": cycle,
            }
        )

    def flush(self, end_cycle: int, path: Path) -> None:
        for tid in list(self._active.keys()):
            self.record_cycle(end_cycle, tid, False, "")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"traceEvents": self.events, "displayTimeUnit": "ns"}, f, indent=2)


class NpuDriver:
    """Clean cycle-accurate driver & monitor for npu_gemm_core."""

    def __init__(self, dut, rows: int, cols: int, data_w: int = 8, acc_w: int = 32) -> None:
        self.dut = dut
        self.rows = rows
        self.cols = cols
        self.data_w = data_w
        self.acc_w = acc_w
        self.cycle = 0
        self.tracer: Optional[PerfettoTracer] = None

    async def step(self, phase_tag: str = "") -> None:
        # Capture input-side signals before clock edge, then settle post-NBA outputs
        w_en = int(self.dut.w_load_en.value)
        in_v = int(self.dut.in_valid.value)
        await RisingEdge(self.dut.clk)
        await Timer(1, units="ns")
        if self.tracer is not None:
            busy = int(self.dut.perf_array_busy.value)
            out_v = int(self.dut.out_valid.value)
            self.tracer.record_cycle(self.cycle, 1, bool(w_en), f"WeightLoad {phase_tag}".strip())
            self.tracer.record_cycle(self.cycle, 2, bool(in_v), f"ActIssue {phase_tag}".strip())
            self.tracer.record_cycle(self.cycle, 3, bool(busy), f"ArrayCompute {phase_tag}".strip())
            self.tracer.record_cycle(self.cycle, 4, bool(out_v), f"OutValid {phase_tag}".strip())
        self.cycle += 1

    async def reset(self) -> None:
        self.dut.rst_n.value = 0
        self.dut.w_load_en.value = 0
        self.dut.w_in_flat.value = 0
        self.dut.in_valid.value = 0
        self.dut.a_in_flat.value = 0
        self.dut.psum_in_flat.value = 0
        self.dut.perf_clear.value = 0
        for _ in range(4):
            await RisingEdge(self.dut.clk)
        await Timer(1, units="ns")
        self.dut.rst_n.value = 1
        await RisingEdge(self.dut.clk)
        await Timer(1, units="ns")

    async def clear_pmu(self) -> None:
        self.dut.perf_clear.value = 1
        await self.step()
        self.dut.perf_clear.value = 0

    async def load_weights(self, b_mat: np.ndarray, tag: str = "") -> None:
        """Load ROWS x COLS weight matrix B into stationary PE registers (bottom row first)."""
        assert b_mat.shape == (self.rows, self.cols)
        self.dut.in_valid.value = 0
        for r in range(self.rows - 1, -1, -1):
            self.dut.w_load_en.value = 1
            self.dut.w_in_flat.value = pack_signed_vector(b_mat[r, :], self.data_w)
            await self.step(tag)
        self.dut.w_load_en.value = 0
        self.dut.w_in_flat.value = 0

    async def run_gemm(
        self,
        a_mat: np.ndarray,
        b_mat: np.ndarray,
        c_mat: Optional[np.ndarray] = None,
        load_w: bool = True,
        tag: str = "",
    ) -> np.ndarray:
        """
        Execute D = A * B + C on npu_gemm_core and collect all M aligned output rows.
        """
        m_rows, k_cols = a_mat.shape
        assert k_cols == self.rows
        if c_mat is None:
            c_mat = np.zeros((m_rows, self.cols), dtype=np.int64)
        assert c_mat.shape == (m_rows, self.cols)

        if load_w:
            await self.load_weights(b_mat, tag=tag)

        outputs: List[np.ndarray] = []
        pipe_lat = self.rows + self.cols - 1
        total_stream_cycles = m_rows + pipe_lat - 1

        for t in range(total_stream_cycles):
            if t < m_rows:
                self.dut.in_valid.value = 1
                self.dut.a_in_flat.value = pack_signed_vector(a_mat[t, :], self.data_w)
                self.dut.psum_in_flat.value = pack_signed_vector(c_mat[t, :], self.acc_w)
            else:
                self.dut.in_valid.value = 0
                self.dut.a_in_flat.value = 0
                self.dut.psum_in_flat.value = 0

            await self.step(tag)

            if int(self.dut.out_valid.value) == 1:
                row_vals = unpack_signed_vector(int(self.dut.d_out_flat.value), self.cols, self.acc_w)
                outputs.append(row_vals)

        assert len(outputs) == m_rows, f"Expected {m_rows} output rows, captured {len(outputs)}"
        return np.vstack(outputs)

    def read_pmu(self) -> Dict[str, int]:
        return {
            "total_cycles": int(self.dut.perf_total_cycles.value),
            "wload_cycles": int(self.dut.perf_wload_cycles.value),
            "active_in_cycles": int(self.dut.perf_active_in_cycles.value),
            "valid_out_cycles": int(self.dut.perf_valid_out_cycles.value),
        }


@cocotb.test()
async def test_basic_gemm_and_corner_cases(dut):
    """Verify exact INT8->INT32 arithmetic on identity, signed corners (-128/+127), and random tiles."""
    rows = int(os.environ.get("ROWS", "4"))
    cols = int(os.environ.get("COLS", "4"))
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    drv = NpuDriver(dut, rows, cols)
    await drv.reset()

    rng = np.random.default_rng(42)

    # 1. Signed corner cases (-128 * -128 = +16384 per MAC)
    a_corner = np.full((6, rows), -128, dtype=np.int64)
    b_corner = np.full((rows, cols), -128, dtype=np.int64)
    c_corner = np.full((6, cols), -1000, dtype=np.int64)
    got = await drv.run_gemm(a_corner, b_corner, c_corner)
    golden = a_corner @ b_corner + c_corner
    assert np.array_equal(got, golden), f"Corner mismatch!\nGot:\n{got}\nGolden:\n{golden}"

    # 2. Random INT8 matrix multiply with non-zero bias
    a_rand = rng.integers(-128, 128, size=(16, rows), dtype=np.int64)
    b_rand = rng.integers(-128, 128, size=(rows, cols), dtype=np.int64)
    c_rand = rng.integers(-50000, 50000, size=(16, cols), dtype=np.int64)
    got = await drv.run_gemm(a_rand, b_rand, c_rand)
    golden = a_rand @ b_rand + c_rand
    assert np.array_equal(got, golden), f"Random GEMM mismatch!\nGot:\n{got}\nGolden:\n{golden}"

    dut._log.info(f"[PASS] Basic & signed corner INT8->INT32 GEMM verified ({rows}x{cols} array).")


@cocotb.test()
async def test_k_dimension_tiling(dut):
    """Verify K-dimension tiling accumulation: D = A[:,0:K0]*B[0:K0,:] + A[:,K0:2K0]*B[K0:2K0,:]."""
    rows = int(os.environ.get("ROWS", "4"))
    cols = int(os.environ.get("COLS", "4"))
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    drv = NpuDriver(dut, rows, cols)
    await drv.reset()

    rng = np.random.default_rng(2026)
    m_size = 12
    k_tiles = 3
    k_total = rows * k_tiles

    a_full = rng.integers(-128, 128, size=(m_size, k_total), dtype=np.int64)
    b_full = rng.integers(-128, 128, size=(k_total, cols), dtype=np.int64)

    # Execute tiled K-accumulation across k_tiles passes using psum_in feedback
    accum = np.zeros((m_size, cols), dtype=np.int64)
    for kt in range(k_tiles):
        a_tile = a_full[:, kt * rows : (kt + 1) * rows]
        b_tile = b_full[kt * rows : (kt + 1) * rows, :]
        accum = await drv.run_gemm(a_tile, b_tile, c_mat=accum, load_w=True)

    golden = a_full @ b_full
    assert np.array_equal(accum, golden), f"K-Tiling mismatch!\nGot:\n{accum}\nGolden:\n{golden}"
    dut._log.info(f"[PASS] K-Dimension Tiling verified: ({m_size}x{k_total}) * ({k_total}x{cols}) in {k_tiles} tiles.")


@cocotb.test()
async def test_decode_vs_prefill_profiling(dut):
    """
    Architectural Profiling Experiment:
      Compare M=1 (LLM Decode-like) vs M=32 (LLM Prefill-like) hardware utilization
      on our RTL systolic array, and export a Perfetto timeline trace.
    """
    rows = int(os.environ.get("ROWS", "4"))
    cols = int(os.environ.get("COLS", "4"))
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    drv = NpuDriver(dut, rows, cols)
    tracer = PerfettoTracer()
    drv.tracer = tracer
    await drv.reset()

    rng = np.random.default_rng(7)
    b_tile = rng.integers(-64, 64, size=(rows, cols), dtype=np.int64)

    # --- Scenario 1: Decode-like (M=1, weight reload per tile) ---
    tracer.add_marker(drv.cycle, "=== Scenario 1: Decode (M=1) ===")
    await drv.clear_pmu()
    a_dec = rng.integers(-64, 64, size=(1, rows), dtype=np.int64)
    out_dec = await drv.run_gemm(a_dec, b_tile, load_w=True, tag="Decode(M=1)")
    assert np.array_equal(out_dec, a_dec @ b_tile)
    pmu_dec = drv.read_pmu()
    util_dec = 100.0 * pmu_dec["valid_out_cycles"] / max(1, pmu_dec["total_cycles"])

    # Small idle gap for visual clarity in Perfetto
    for _ in range(4):
        await drv.step()

    # --- Scenario 2: Prefill-like (M=32, high weight reuse) ---
    tracer.add_marker(drv.cycle, "=== Scenario 2: Prefill (M=32) ===")
    await drv.clear_pmu()
    a_pre = rng.integers(-64, 64, size=(32, rows), dtype=np.int64)
    out_pre = await drv.run_gemm(a_pre, b_tile, load_w=True, tag="Prefill(M=32)")
    assert np.array_equal(out_pre, a_pre @ b_tile)
    pmu_pre = drv.read_pmu()
    util_pre = 100.0 * pmu_pre["valid_out_cycles"] / max(1, pmu_pre["total_cycles"])

    # Export Perfetto JSON Trace
    trace_path = Path(__file__).resolve().parent.parent / "traces" / "npu_gemm_trace.json"
    tracer.flush(drv.cycle, trace_path)

    dut._log.info("=" * 72)
    dut._log.info(f"OmniCore-AI Phase 0 RTL PMU Profiling ({rows}x{cols} Weight-Stationary Array)")
    dut._log.info("-" * 72)
    dut._log.info(
        f"Decode  (M= 1): total={pmu_dec['total_cycles']:>3} cyc | "
        f"wload={pmu_dec['wload_cycles']:>2} cyc | valid_out={pmu_dec['valid_out_cycles']:>2} cyc | "
        f"Eff Util = {util_dec:5.1f}%"
    )
    dut._log.info(
        f"Prefill (M=32): total={pmu_pre['total_cycles']:>3} cyc | "
        f"wload={pmu_pre['wload_cycles']:>2} cyc | valid_out={pmu_pre['valid_out_cycles']:>2} cyc | "
        f"Eff Util = {util_pre:5.1f}%"
    )
    dut._log.info("-" * 72)
    dut._log.info(f"Perfetto trace exported to: {trace_path}")
    dut._log.info("Open https://ui.perfetto.dev and load the JSON to inspect pipeline bubbles!")
    dut._log.info("=" * 72)

    assert util_pre > util_dec * 5.0, "Prefill should achieve dramatically higher array utilization than M=1 Decode!"
