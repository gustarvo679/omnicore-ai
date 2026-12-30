// =============================================================================
// Module: npu_gemm_core
// Description:
//   OmniCore-AI Phase 0 NPU Minimal Vertical Slice Top.
//   Wraps the ROWS x COLS Weight-Stationary Systolic Array with:
//     1. Input Activation Skewing Network (row r delayed by r cycles)
//     2. Input Psum/Bias Skewing Network (col c delayed by c cycles, enables K-tiling)
//     3. Output De-skewing Network (col c delayed by COLS-1-c cycles)
//     4. Exact Valid Pipeline (fixed latency = ROWS + COLS - 1 cycles)
//     5. Built-in Hardware Performance Monitoring Unit (PMU) counters
//
//   Packed flat bus ports are exposed at the top level for clean EDA/Cocotb
//   interoperability (element i occupies [(i+1)*W-1 : i*W]).
// =============================================================================
module npu_gemm_core #(
    parameter int ROWS   = 4,
    parameter int COLS   = 4,
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32
) (
    input  logic                        clk,
    input  logic                        rst_n,

    // Weight loading interface (shift in ROWS cycles: B[ROWS-1,:] down to B[0,:])
    input  logic                        w_load_en,
    input  logic [COLS*DATA_W-1:0]      w_in_flat,

    // Unskewed compute input interface (1 row of A and optional bias/psum C per cycle)
    input  logic                        in_valid,
    input  logic [ROWS*DATA_W-1:0]      a_in_flat,
    input  logic [COLS*ACC_W-1:0]       psum_in_flat,

    // De-skewed compute output interface (1 aligned row of D = A*B + C per cycle)
    output logic                        out_valid,
    output logic [COLS*ACC_W-1:0]       d_out_flat,

    // Hardware Performance Monitoring Unit (PMU / DFD)
    input  logic                        perf_clear,
    output logic [31:0]                 perf_total_cycles,
    output logic [31:0]                 perf_wload_cycles,
    output logic [31:0]                 perf_active_in_cycles,
    output logic [31:0]                 perf_valid_out_cycles,
    output logic                        perf_array_busy
);
    localparam int PIPE_LATENCY = ROWS + COLS - 1;

    // Unpacked internal vectors
    logic signed [DATA_W-1:0] w_in_vec     [COLS];
    logic signed [DATA_W-1:0] a_in_vec     [ROWS];
    logic signed [ACC_W-1:0]  psum_in_vec  [COLS];

    logic signed [DATA_W-1:0] a_skewed     [ROWS];
    logic signed [ACC_W-1:0]  psum_skewed  [COLS];
    logic signed [ACC_W-1:0]  psum_bot     [COLS];
    logic signed [ACC_W-1:0]  d_out_vec    [COLS];

    // Pack / Unpack flat interfaces
    genvar i;
    generate
        for (i = 0; i < COLS; i++) begin : gen_col_unpack
            assign w_in_vec[i]    = $signed(w_in_flat[i*DATA_W +: DATA_W]);
            assign psum_in_vec[i] = $signed(psum_in_flat[i*ACC_W +: ACC_W]);
            assign d_out_flat[i*ACC_W +: ACC_W] = d_out_vec[i];
        end

        for (i = 0; i < ROWS; i++) begin : gen_row_unpack
            assign a_in_vec[i] = $signed(a_in_flat[i*DATA_W +: DATA_W]);
        end
    endgenerate

    // -------------------------------------------------------------------------
    // 1. Activation Input Skew Network (row r delayed by r cycles)
    // -------------------------------------------------------------------------
    genvar r;
    generate
        for (r = 0; r < ROWS; r++) begin : gen_a_skew
            if (r == 0) begin : gen_r0
                assign a_skewed[0] = a_in_vec[0];
            end else begin : gen_rn
                logic signed [DATA_W-1:0] sr [r];
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        for (int k = 0; k < r; k++) begin
                            sr[k] <= '0;
                        end
                    end else begin
                        sr[0] <= a_in_vec[r];
                        for (int k = 1; k < r; k++) begin
                            sr[k] <= sr[k-1];
                        end
                    end
                end
                assign a_skewed[r] = sr[r-1];
            end
        end
    endgenerate

    // -------------------------------------------------------------------------
    // 2. Psum / Bias Input Skew Network (col c delayed by c cycles)
    // -------------------------------------------------------------------------
    genvar c;
    generate
        for (c = 0; c < COLS; c++) begin : gen_psum_skew
            if (c == 0) begin : gen_c0
                assign psum_skewed[0] = psum_in_vec[0];
            end else begin : gen_cn
                logic signed [ACC_W-1:0] sr [c];
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        for (int k = 0; k < c; k++) begin
                            sr[k] <= '0;
                        end
                    end else begin
                        sr[0] <= psum_in_vec[c];
                        for (int k = 1; k < c; k++) begin
                            sr[k] <= sr[k-1];
                        end
                    end
                end
                assign psum_skewed[c] = sr[c-1];
            end
        end
    endgenerate

    // -------------------------------------------------------------------------
    // 3. Core Systolic Array Instance
    // -------------------------------------------------------------------------
    systolic_array #(
        .ROWS   (ROWS),
        .COLS   (COLS),
        .DATA_W (DATA_W),
        .ACC_W  (ACC_W)
    ) u_array (
        .clk          (clk),
        .rst_n        (rst_n),
        .w_load_en    (w_load_en),
        .w_in_top     (w_in_vec),
        .a_in_left    (a_skewed),
        .psum_in_top  (psum_skewed),
        .psum_out_bot (psum_bot)
    );

    // -------------------------------------------------------------------------
    // 4. Output De-skew Network (col c delayed by COLS-1-c cycles)
    // -------------------------------------------------------------------------
    generate
        for (c = 0; c < COLS; c++) begin : gen_out_deskew
            localparam int DELAY = COLS - 1 - c;
            if (DELAY == 0) begin : gen_d0
                assign d_out_vec[c] = psum_bot[c];
            end else begin : gen_dn
                logic signed [ACC_W-1:0] sr [DELAY];
                always_ff @(posedge clk or negedge rst_n) begin
                    if (!rst_n) begin
                        for (int k = 0; k < DELAY; k++) begin
                            sr[k] <= '0;
                        end
                    end else begin
                        sr[0] <= psum_bot[c];
                        for (int k = 1; k < DELAY; k++) begin
                            sr[k] <= sr[k-1];
                        end
                    end
                end
                assign d_out_vec[c] = sr[DELAY-1];
            end
        end
    endgenerate

    // -------------------------------------------------------------------------
    // 5. Valid Pipeline (Fixed Latency = ROWS + COLS - 1)
    // -------------------------------------------------------------------------
    logic [PIPE_LATENCY-1:0] valid_pipe;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_pipe <= '0;
        end else begin
            valid_pipe <= {valid_pipe[PIPE_LATENCY-2:0], in_valid};
        end
    end

    assign out_valid       = valid_pipe[PIPE_LATENCY-1];
    assign perf_array_busy = in_valid | (|valid_pipe);

    // -------------------------------------------------------------------------
    // 6. Hardware Performance Monitoring Unit (PMU)
    // -------------------------------------------------------------------------
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            perf_total_cycles     <= '0;
            perf_wload_cycles     <= '0;
            perf_active_in_cycles <= '0;
            perf_valid_out_cycles <= '0;
        end else if (perf_clear) begin
            perf_total_cycles     <= '0;
            perf_wload_cycles     <= '0;
            perf_active_in_cycles <= '0;
            perf_valid_out_cycles <= '0;
        end else begin
            perf_total_cycles <= perf_total_cycles + 32'd1;
            if (w_load_en) begin
                perf_wload_cycles <= perf_wload_cycles + 32'd1;
            end
            if (in_valid) begin
                perf_active_in_cycles <= perf_active_in_cycles + 32'd1;
            end
            if (valid_pipe[PIPE_LATENCY-2]) begin
                perf_valid_out_cycles <= perf_valid_out_cycles + 32'd1;
            end
        end
    end

endmodule
