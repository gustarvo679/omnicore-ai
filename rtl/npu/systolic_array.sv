// =============================================================================
// Module: systolic_array
// Description:
//   Parameterized ROWS x COLS Weight-Stationary Systolic Array.
//   - Computes C[m, c] = psum_in[m, c] + sum_{r=0..ROWS-1}(A[m, r] * B[r, c])
//   - Requires externally skewed activations (row r delayed by r cycles) and
//     skewed psum_in_top (col c delayed by c cycles).
// =============================================================================
module systolic_array #(
    parameter int ROWS   = 4,
    parameter int COLS   = 4,
    parameter int DATA_W = 8,
    parameter int ACC_W  = 32
) (
    input  logic                     clk,
    input  logic                     rst_n,

    // Weight loading (broadcast enable, column-parallel top shift-in)
    input  logic                     w_load_en,
    input  logic signed [DATA_W-1:0] w_in_top     [COLS],

    // Skewed activations entering left edge
    input  logic signed [DATA_W-1:0] a_in_left    [ROWS],

    // Skewed partial sums / bias entering top edge
    input  logic signed [ACC_W-1:0]  psum_in_top  [COLS],

    // Skewed output partial sums leaving bottom edge
    output logic signed [ACC_W-1:0]  psum_out_bot [COLS]
);
    // Inter-PE wiring meshes
    logic signed [DATA_W-1:0] w_mesh [ROWS+1][COLS];
    logic signed [DATA_W-1:0] a_mesh [ROWS][COLS+1];
    logic signed [ACC_W-1:0]  p_mesh [ROWS+1][COLS];

    // Connect top/left/bottom boundaries
    genvar r, c;
    generate
        for (c = 0; c < COLS; c++) begin : gen_col_io
            assign w_mesh[0][c]    = w_in_top[c];
            assign p_mesh[0][c]    = psum_in_top[c];
            assign psum_out_bot[c] = p_mesh[ROWS][c];
        end

        for (r = 0; r < ROWS; r++) begin : gen_row_io
            assign a_mesh[r][0] = a_in_left[r];
        end

        // Instantiate 2D PE grid
        for (r = 0; r < ROWS; r++) begin : gen_row
            for (c = 0; c < COLS; c++) begin : gen_col
                systolic_pe #(
                    .DATA_W (DATA_W),
                    .ACC_W  (ACC_W)
                ) u_pe (
                    .clk      (clk),
                    .rst_n    (rst_n),
                    .w_load_en(w_load_en),
                    .w_in     (w_mesh[r][c]),
                    .w_out    (w_mesh[r+1][c]),
                    .a_in     (a_mesh[r][c]),
                    .a_out    (a_mesh[r][c+1]),
                    .psum_in  (p_mesh[r][c]),
                    .psum_out (p_mesh[r+1][c])
                );
            end
        end
    endgenerate

endmodule
