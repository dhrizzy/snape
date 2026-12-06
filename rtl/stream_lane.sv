// Stream-engine lane: consumes the 16-byte beats of one row-set exactly as HBPrince lays them out in DDR
// (spec 4.2) and produces one FP32 result per row, bit-exact with the reference GEMV.
//   per row: nsb super-blocks;  per super-block: W4 = 8 data beats (one 32-block each) + 1 scale beat,
//                                                W8 = 16 data beats (two per block)      + 1 scale beat (8 x fp16)
// Scales arrive after their blocks, and integer block sums don't need them: the lane keeps 8 int sums per
// super-block (not the weights) and runs acc += f32(sum_k) * (f32(d_k) * dx_k) in block order when the scale
// beat lands. Input stalls (beat_ready = 0) during that 8-step chain; a double-buffered version removes the stall.
module stream_lane #(parameter int MAXB = 1024) (
    input  logic          clk,
    input  logic          rst_n,
    // activation buffer: A16 blocks of the GEMV input vector, loaded before the stream starts
    input  logic          x_we,
    input  logic [$clog2(MAXB)-1:0] x_addr,
    input  logic [511:0]  x_q,
    input  logic [31:0]   x_d,
    // per-GEMV configuration
    input  logic          w_fmt,          // 0 = W4, 1 = W8
    input  logic [15:0]   nsb,            // super-blocks per row
    // weight beats of this lane's row-set
    input  logic          beat_valid,
    input  logic [127:0]  beat,
    output logic          beat_ready,
    output logic          out_valid,
    output logic [31:0]   y
);
    localparam int AW = $clog2(MAXB);
    logic [511:0] xq [MAXB];
    logic [31:0]  xd [MAXB];
    always_ff @(posedge clk) if (x_we) begin xq[x_addr] <= x_q; xd[x_addr] <= x_d; end

    // ---- data phase: beats -> MAC
    logic [4:0]   bi;                     // beat index inside the super-block
    logic [15:0]  sb;                     // super-block index inside the row
    logic [127:0] lo;                     // W8: first half of a block
    logic         mac_v, mac_ov;
    logic [255:0] mac_w;
    logic [AW-1:0] blk;
    logic signed [27:0] mac_sum;
    logic [2:0]   kq [2];                 // block index travelling with the MAC pipe
    logic signed [27:0] sums [8];
    logic [3:0]   nsums;
    logic [127:0] scales;
    logic         chain, have_scales;
    logic [3:0]   ck;                     // chain step
    logic [31:0]  acc;
    wire  [4:0]   ndata = w_fmt ? 5'd16 : 5'd8;
    wire          is_scale = bi == ndata;
    wire  [2:0]   kblk = w_fmt ? 3'(bi >> 1) : 3'(bi);

    assign beat_ready = !chain && !have_scales;
    assign blk = AW'({sb, 3'b000} + kblk);
    always_comb begin
        mac_v = beat_valid && beat_ready && !is_scale && (!w_fmt || bi[0]);
        mac_w = w_fmt ? {beat, lo} : {128'd0, beat};
    end
    mac_block_dot mac (.clk, .rst_n, .in_valid(mac_v), .w_fmt, .w(mac_w), .x(xq[blk]), .out_valid(mac_ov),
                       .sum(mac_sum));

    // ---- chain: acc += f32(sum_k) * (f32(d_k) * dx_k), k = 0..7
    logic [31:0] dwk, sfk, scl, term, acc_next;
    logic [AW-1:0] cblk;
    assign cblk = AW'({sb, 3'b000} + ck[2:0]);
    fp16_to_fp32  c1 (.h(scales[16*ck[2:0] +: 16]), .y(dwk));
    int28_to_fp32 c2 (.v(sums[ck[2:0]]), .y(sfk));
    fp32_mul      m1 (.a(dwk), .b(xd[cblk]), .y(scl));
    fp32_mul      m2 (.a(sfk), .b(scl), .y(term));
    fp32_add      a1 (.a(acc), .b(term), .y(acc_next));

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bi <= 0; sb <= 0; nsums <= 0; chain <= 0; have_scales <= 0; ck <= 0; acc <= 0; out_valid <= 0;
        end else begin
            out_valid <= 1'b0;
            kq[0] <= kblk;  kq[1] <= kq[0];
            if (mac_ov) begin
                sums[kq[1]] <= mac_sum;
                nsums <= nsums + 4'd1;
            end
            if (beat_valid && beat_ready) begin
                if (is_scale) begin
                    scales <= beat;
                    have_scales <= 1'b1;
                    bi <= 0;
                end else begin
                    if (w_fmt && !bi[0]) lo <= beat;
                    bi <= bi + 5'd1;
                end
            end
            if (have_scales && !chain && nsums == 4'd8 && !mac_ov) begin   // all 8 sums landed: start the chain
                chain <= 1'b1;
                ck <= 0;
            end
            if (chain) begin
                acc <= acc_next;
                ck <= ck + 4'd1;
                if (ck == 4'd7) begin
                    chain <= 1'b0; have_scales <= 1'b0; nsums <= 0;
                    if (sb == nsb - 16'd1) begin             // row done: emit and restart from +0.0
                        y <= acc_next; out_valid <= 1'b1;
                        acc <= 32'd0; sb <= 0;
                    end else sb <= sb + 16'd1;
                end
            end
        end
    end
endmodule
