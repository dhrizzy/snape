// One 32-element block dot product, exact integer: sum_{i<32} w_i * x_i   (spec 3, v1 numerics).
//   W4 (w_fmt = 0): GGML Q4_0 nibbles in w[127:0]; byte j low nibble = element j, high nibble = element j+16;
//                   value = nibble - 8. GGUF Q4_0 blocks stream in unchanged.
//   W8 (w_fmt = 1): GGML Q8_0 int8 values, element i at w[8i+7:8i].
//   Activations: A16, int16 element i at x[16i+15:16i] (A8 broke outlier tokens, see context.md).
// Each product is <= 8 x 16 bits: one DSP48E2 (27 x 18) per product. Block scales are applied downstream in FP32.
// 2-stage pipeline: stage 1 = 32 products + 8 partial sums of 4, stage 2 = balanced sum of the 8 partials.
module mac_block_dot (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                in_valid,
    input  logic                w_fmt,  // 0 = W4 (Q4_0), 1 = W8 (Q8_0)
    input  logic [255:0]        w,      // W4: 16 bytes of nibbles in [127:0]; W8: 32 x int8
    input  logic [511:0]        x,      // 32 x int16
    output logic                out_valid,
    output logic signed [27:0]  sum     // |sum| <= 32 * 127 * 32767 = 133,169,152 < 2^27
);
    logic signed [7:0]  wv [32];
    logic signed [15:0] xv [32];
    logic signed [25:0] part_d [8];     // 4 products of <= 2^22 each
    logic signed [25:0] part_q [8];
    logic               v1;

    always_comb begin
        for (int j = 0; j < 16; j++) begin
            if (w_fmt) begin
                wv[j]      = w[8*j +: 8];
                wv[j + 16] = w[8*(j + 16) +: 8];
            end else begin
                wv[j]      = $signed({4'b0, w[8*j +: 4]})     - 8'sd8;
                wv[j + 16] = $signed({4'b0, w[8*j + 4 +: 4]}) - 8'sd8;
            end
        end
        for (int i = 0; i < 32; i++) xv[i] = x[16*i +: 16];
        for (int p = 0; p < 8; p++) begin
            part_d[p] = '0;
            for (int k = 0; k < 4; k++) part_d[p] += 26'(wv[4*p + k] * xv[4*p + k]);
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 1'b0; out_valid <= 1'b0; sum <= '0;
        end else begin
            v1 <= in_valid;
            for (int p = 0; p < 8; p++) part_q[p] <= part_d[p];
            out_valid <= v1;
            sum <= ((28'(part_q[0]) + 28'(part_q[1])) + (28'(part_q[2]) + 28'(part_q[3])))
                 + ((28'(part_q[4]) + 28'(part_q[5])) + (28'(part_q[6]) + 28'(part_q[7])));
        end
    end
endmodule
