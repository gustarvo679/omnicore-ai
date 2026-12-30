// =============================================================================
// Module: systolic_pe
// Description:
//   Weight-Stationary (WS) Processing Element for OmniCore-AI Phase 0 NPU.
//   - Holds a stationary signed INT8 weight loaded via top-to-bottom shift chain.
//   - Streams activation left-to-right (1 cycle latency).
//   - Accumulates partial sum top-to-bottom: psum_out <= psum_in + a_in * w_reg.
// =============================================================================
module systolic_pe #(
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32
) (
    input  logic                     clk,
    input  logic                     rst_n,

    // Weight shift-chain loading interface
    input  logic                     w_load_en,
    input  logic signed [DATA_W-1:0] w_in,
    output logic signed [DATA_W-1:0] w_out,

    // Activation streaming interface (Left -> Right)
    input  logic signed [DATA_W-1:0] a_in,
    output logic signed [DATA_W-1:0] a_out,

    // Partial sum accumulation interface (Top -> Bottom)
    input  logic signed [ACC_W-1:0]  psum_in,
    output logic signed [ACC_W-1:0]  psum_out
);
    localparam int PROD_W = 2 * DATA_W;

    logic signed [DATA_W-1:0] w_reg;
    logic signed [PROD_W-1:0] prod;
    logic signed [ACC_W-1:0]  prod_ext;

    // Stationary weight register (Phase 2 upgrade: double-buffered shadow reg)
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            w_reg <= '0;
        end else if (w_load_en) begin
            w_reg <= w_in;
        end
    end

    assign w_out = w_reg;

    // Signed multiply + explicit sign extension to ACC_W
    assign prod     = a_in * w_reg;
    assign prod_ext = {{(ACC_W - PROD_W){prod[PROD_W-1]}}, prod};

    // Datapath pipeline registers
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a_out    <= '0;
            psum_out <= '0;
        end else begin
            a_out    <= a_in;
            psum_out <= psum_in + prod_ext;
        end
    end

endmodule
