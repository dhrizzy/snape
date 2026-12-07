// Stream-engine lane: consumes the 16-byte beats of one row-set exactly as HBPrince lays them out in DDR
// (spec 4.2) and produces one FP32 result per row, bit-exact with the reference GEMV.
//   per row: nsb super-blocks;  per super-block: W4 = 8 data beats (one 32-block each) + 1 scale beat,
//                                                W8 = 16 data beats (two per block)      + 1 scale beat (8 x fp16)
// Scales arrive after their blocks, and integer block sums don't need them: the lane keeps 8 int sums per
// super-block (not the weights) and runs acc += f32(sum_k) * (f32(d_k) * dx_k) in block order when the scale
// beat lands. Sums and scales are double-buffered by super-block parity: the chain runs on one buffer while the
// next super-block fills the other, so input stalls only when the buffer it needs is still owned by a chain.
module stream_lane #(parameter int MAXB = 1024) (
    input  logic          clk,
    input  logic          rst_n,
    // activation buffer: A16 blocks of the GEMV input vector, loaded before the stream starts
    input  logic          x_we,
    input  logic [$clog2(MAXB)-1:0] x_addr,
    input  logic [511:0]  x_q,
    input  logic [31:0]   x_d,
    input  logic [1023:0] x_f,            // the same 32-block as raw fp32 (W16 rows use x unquantised)
    // per-GEMV configuration
    input  logic [1:0]    w_fmt,          // 0 = W4, 1 = W8, 2 = W16 (BF16 rows, raw fp32 x)
    input  logic [15:0]   nsb,            // super-blocks per row (W4/W8); W16: beats per row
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
    logic [1023:0] xf [MAXB];
    always_ff @(posedge clk) if (x_we) begin xq[x_addr] <= x_q; xd[x_addr] <= x_d; xf[x_addr] <= x_f; end

    // ---- data phase: beats -> MAC
    logic [4:0]   bi;                     // beat index inside the super-block
    logic [15:0]  sb;                     // super-block index inside the row
    logic [127:0] lo;                     // W8: first half of a block
    logic         mac_v, mac_ov;
    logic [255:0] mac_w;
    logic [AW-1:0] blk;
    logic signed [27:0] mac_sum;
    logic [2:0]   kq [2];                 // block index travelling with the MAC pipe
    logic         pq [2];                 // ... and its buffer
    logic signed [27:0] sums [2][8];
    logic [3:0]   nsums [2];
    logic [127:0] scales [2];
    logic [15:0]  sbq [2];                // super-block index held in each buffer
    logic [1:0]   busy;                   // buffer's scale arrived, chain not finished
    logic         dpar, cpar;             // buffer being filled / next to chain
    logic         chain;
    logic [3:0]   ck;                     // chain step
    logic [31:0]  acc;
    wire          w8 = w_fmt == 2'd1, w16 = w_fmt == 2'd2;
    wire  [4:0]   ndata = w8 ? 5'd16 : 5'd8;
    wire          is_scale = bi == ndata;
    wire  [2:0]   kblk = w8 ? 3'(bi >> 1) : 3'(bi);

    assign beat_ready = w16 || !busy[dpar];
    assign blk = AW'({sb, 3'b000} + kblk);
    always_comb begin
        mac_v = !w16 && beat_valid && beat_ready && !is_scale && (!w8 || bi[0]);
        mac_w = w8 ? {beat, lo} : {128'd0, beat};
    end
    mac_block_dot mac (.clk, .rst_n, .in_valid(mac_v), .w_fmt(w8), .w(mac_w), .x(xq[blk]), .out_valid(mac_ov),
                       .sum(mac_sum));

    // ---- chain: acc += f32(sum_k) * (f32(d_k) * dx_k), k = 0..7
    logic [31:0] dwk, sfk, scl, term, acc_next;
    wire  [127:0] cscl = scales[cpar];
    wire  signed [27:0] csum = sums[cpar][ck[2:0]];
    logic [AW-1:0] cblk;
    assign cblk = AW'({sbq[cpar], 3'b000} + ck[2:0]);
    fp16_to_fp32  c1 (.h(cscl[16*ck[2:0] +: 16]), .y(dwk));
    int28_to_fp32 c2 (.v(csum), .y(sfk));
    fp32_mul      m1 (.a(dwk), .b(xd[cblk]), .y(scl));
    fp32_mul      m2 (.a(sfk), .b(scl), .y(term));
    fp32_add      a1 (.a(acc), .b(term), .y(acc_next));


    // ---- W16: beat t holds elements 8t..8t+7; acc += ((p0+p1)+(p2+p3)) + ((p4+p5)+(p6+p7))
    logic [15:0]  wt;                     // beat index within the row
    logic [31:0]  wp [8], wl1 [4], wl2 [2], wsum, wacc_next;
    wire  [1023:0] xfb = xf[AW'(wt >> 2)];
    for (genvar e = 0; e < 8; e++) begin : w16p
        fp32_mul m (.a({beat[16*e +: 16], 16'd0}), .b(xfb[32 * (8 * wt[1:0] + e) +: 32]), .y(wp[e]));
    end
    for (genvar e = 0; e < 4; e++) begin : w16a
        fp32_add a (.a(wp[2*e]), .b(wp[2*e+1]), .y(wl1[e]));
    end
    fp32_add w2a (.a(wl1[0]), .b(wl1[1]), .y(wl2[0]));
    fp32_add w2b (.a(wl1[2]), .b(wl1[3]), .y(wl2[1]));
    fp32_add w3  (.a(wl2[0]), .b(wl2[1]), .y(wsum));
    fp32_add w4  (.a(acc), .b(wsum), .y(wacc_next));

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wt <= 0;
            bi <= 0; sb <= 0; nsums[0] <= 0; nsums[1] <= 0; busy <= 0; dpar <= 0; cpar <= 0; chain <= 0; ck <= 0; acc <= 0; out_valid <= 0;
        end else begin
            out_valid <= 1'b0;
            kq[0] <= kblk;  kq[1] <= kq[0];
            pq[0] <= dpar;  pq[1] <= pq[0];
            if (mac_ov) begin
                sums[pq[1]][kq[1]] <= mac_sum;
                nsums[pq[1]] <= nsums[pq[1]] + 4'd1;
            end
            if (w16 && beat_valid) begin                     // W16: accumulate every beat, row ends after nsb beats
                if (wt == nsb - 16'd1) begin y <= wacc_next; out_valid <= 1'b1; acc <= 32'd0; wt <= 0; end
                else begin acc <= wacc_next; wt <= wt + 16'd1; end
            end
            if (!w16 && beat_valid && beat_ready) begin
                if (is_scale) begin
                    scales[dpar] <= beat; sbq[dpar] <= sb; busy[dpar] <= 1'b1; dpar <= ~dpar;
                    sb <= (sb == nsb - 16'd1) ? 16'd0 : sb + 16'd1;
                    bi <= 0;
                end else begin
                    if (w8 && !bi[0]) lo <= beat;
                    bi <= bi + 5'd1;
                end
            end
            if (busy[cpar] && !chain && nsums[cpar] == 4'd8) begin      // all 8 sums of that buffer landed
                chain <= 1'b1; ck <= 0;
            end
            if (chain) begin
                acc <= acc_next;
                ck <= ck + 4'd1;
                if (ck == 4'd7) begin
                    chain <= 1'b0; busy[cpar] <= 1'b0; nsums[cpar] <= 0; cpar <= ~cpar;
                    if (sbq[cpar] == nsb - 16'd1) begin            // row done: emit and restart from +0.0
                        y <= acc_next; out_valid <= 1'b1;
                        acc <= 32'd0;
                    end
                end
            end
        end
    end
endmodule
