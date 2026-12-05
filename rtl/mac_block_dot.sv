// One Q4_0 x Q8_0 block dot product: sum_{i<32} (w_i - 8) * x_i, exact integer.
// Weight bytes use GGML Q4_0 packing: byte j low nibble = element j, high nibble = element j+16,
// so GGUF Q4_0 blocks stream in unchanged. Scales are applied downstream in FP32 (spec 3).
// 2-stage pipeline: stage 1 = 32 products + 8 partial sums of 4, stage 2 = sum of the 8 partials.
module mac_block_dot (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                in_valid,
    input  logic [127:0]        w_q4,   // 16 bytes of Q4_0 nibbles
    input  logic [255:0]        x_q8,   // 32 x int8, element i at [8i+7:8i]
    output logic                out_valid,
    output logic signed [17:0]  sum     // |sum| <= 32*8*127 = 32512
);
    logic signed [4:0]  w [32];
    logic signed [7:0]  x [32];
    logic signed [15:0] part_d [8];
    logic signed [15:0] part_q [8];
    logic               v1;

    always_comb begin
        for (int j = 0; j < 16; j++) begin
            w[j]      = $signed({1'b0, w_q4[8*j +: 4]})     - 5'sd8;
            w[j + 16] = $signed({1'b0, w_q4[8*j + 4 +: 4]}) - 5'sd8;
        end
        for (int i = 0; i < 32; i++) x[i] = x_q8[8*i +: 8];
        for (int p = 0; p < 8; p++) begin
            part_d[p] = '0;
            for (int k = 0; k < 4; k++) part_d[p] += w[4*p + k] * x[4*p + k];
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            v1 <= 1'b0; out_valid <= 1'b0; sum <= '0;
        end else begin
            v1 <= in_valid;
            for (int p = 0; p < 8; p++) part_q[p] <= part_d[p];
            out_valid <= v1;
            sum <= ((18'(part_q[0]) + 18'(part_q[1])) + (18'(part_q[2]) + 18'(part_q[3])))
                 + ((18'(part_q[4]) + 18'(part_q[5])) + (18'(part_q[6]) + 18'(part_q[7])));
        end
    end
endmodule
