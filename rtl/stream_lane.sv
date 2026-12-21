// Stream-engine lane (v3, pipelined): consumes the 16-byte beats of one row-set exactly as HBPrince lays them out in
// DDR (spec 4.2) and produces one FP32 result per row, bit-exact with the reference GEMV (formats.dot_q / dot_w16).
//   per row: nsb super-blocks;  per super-block: W4 = 8 data beats (one 32-block each) + 1 scale beat,
//                                                W8 = 16 data beats (two per block)      + 1 scale beat (8 x fp16)
// Data beats go through the exact integer MAC; the lane keeps 8 int sums per super-block, double-buffered by
// super-block parity, so input stalls only when the buffer it needs is still owned by a chain. When a buffer's scales
// and sums are in, a pipelined chain folds term_k = f32(sum_k) * (f32(d_k) * dx_k) into partial sum k mod 4, one
// block per cycle (spec 3 v2, formats.fold_psums: the row result is (p0 + p1) + (p2 + p3)). A partial is touched every
// 4th block, so its adder may take up to 3 cycles. W16 rows: 8 products per beat (fixed pairwise tree), beat sums folded
// the same way, one beat per cycle. Activation buffers are synchronous-read RAMs read one cycle ahead of use; the raw
// fp32 block (W16) is written at once, the A16 block (q, d) when the pipelined quantiser delivers it.
module stream_lane #(parameter int MAXB = 1024) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          xf_we,                  // raw fp32 block (W16 rows use x unquantised)
    input  logic [$clog2(MAXB)-1:0] xf_addr,
    input  logic [1023:0] x_f,
    input  logic          xq_we,                  // A16 block and its scale
    input  logic [$clog2(MAXB)-1:0] xq_addr,
    input  logic [511:0]  x_q,
    input  logic [31:0]   x_d,
    // per-GEMV configuration
    input  logic [1:0]    w_fmt,                  // 0 = W4, 1 = W8, 2 = W16 (BF16 rows, raw fp32 x)
    input  logic [15:0]   nsb,                    // super-blocks per row (W4/W8); W16: beats per row
    // weight beats of this lane's row-set
    input  logic          beat_valid,
    input  logic [127:0]  beat,
    output logic          beat_ready,
    output logic          out_valid,
    output logic [31:0]   y
);
    `include "fp_lat.svh"
    localparam int AW  = $clog2(MAXB);
    localparam int LCV = 2;                       // fp16 / int28 -> fp32 conversion + retimed register
    localparam int LC  = LCV + 2 * LM;            // chain step issue -> term
    localparam int LW  = 1 + LM + 3 * LA;         // W16 beat -> beat sum
    logic [511:0]  xq [MAXB];
    logic [31:0]   xd [MAXB];
    logic [1023:0] xf [MAXB];

    // ---------------- data phase: beats -> MAC (x block read one cycle ahead)
    logic [4:0]   bi;                             // beat index inside the super-block
    logic [15:0]  sb;                             // super-block index inside the row
    logic [127:0] lo;                             // W8: first half of a block
    logic signed [27:0] sums [2][8];
    logic [3:0]   nsums [2];
    logic [127:0] scales [2];
    logic [15:0]  sbq [2];                        // super-block index held in each buffer
    logic [1:0]   busy;                           // buffer's scale arrived, chain not finished
    logic         dpar, cpar;                     // buffer being filled / next to chain
    wire          w8 = w_fmt == 2'd1, w16 = w_fmt == 2'd2;
    wire  [4:0]   ndata = w8 ? 5'd16 : 5'd8;
    wire          is_scale = bi == ndata;
    wire  [2:0]   kblk = w8 ? 3'(bi >> 1) : 3'(bi);
    wire  [AW-1:0] blk = AW'({sb, 3'b000} + kblk);
    assign beat_ready = w16 || !busy[dpar];
    wire          take  = beat_valid && beat_ready;
    wire          mac_v = !w16 && take && !is_scale && (!w8 || bi[0]);

    logic         mac_v1, mac_ov, p1;
    logic [255:0] mac_w1;
    logic [2:0]   k1;
    logic [511:0] xq_rd;
    logic signed [27:0] mac_sum;
    logic [2:0]   kq [2];                         // block index travelling with the MAC pipe
    logic         pq [2];                         // ... and its buffer
    always_ff @(posedge clk) begin
        if (xq_we) begin xq[xq_addr] <= x_q; xd[xq_addr] <= x_d; end
        if (xf_we) xf[xf_addr] <= x_f;
        xq_rd  <= xq[blk];
        mac_w1 <= w8 ? {beat, lo} : {128'd0, beat};
        k1 <= kblk; p1 <= dpar;
        kq[0] <= k1; kq[1] <= kq[0];
        pq[0] <= p1; pq[1] <= pq[0];
    end
    always_ff @(posedge clk or negedge rst_n) if (!rst_n) mac_v1 <= 0; else mac_v1 <= mac_v;
    mac_block_dot mac (.clk, .rst_n, .in_valid(mac_v1), .w_fmt(w8), .w(mac_w1), .x(xq_rd), .out_valid(mac_ov),
                       .sum(mac_sum));

    // ---------------- chain: one step per cycle, term_k = f32(sum_k) * (f32(d_k) * dx_k) into partial k mod 4
    logic         chain;
    logic [3:0]   ck;
    wire  [127:0] cscl = scales[cpar];
    wire  signed [27:0] csum = sums[cpar][ck[2:0]];
    wire  [AW-1:0] cblk = AW'({sbq[cpar], 3'b000} + ck[2:0]);
    logic [31:0]  dwk_c, sfk_c, dwk, sfk, sfk_d, xd_rd, xd2, scl, term;
    fp16_to_fp32  c1 (.h(cscl[16*ck[2:0] +: 16]), .y(dwk_c));
    int28_to_fp32 c2 (.v(csum), .y(sfk_c));
    dly #(32, LCV) dc1 (.clk, .d(dwk_c), .q(dwk));
    dly #(32, LCV) dc2 (.clk, .d(sfk_c), .q(sfk));
    always_ff @(posedge clk) xd_rd <= xd[cblk];
    dly #(32, LCV - 1) dxd (.clk, .d(xd_rd), .q(xd2));
    fmul m1 (.clk, .a(dwk), .b(xd2), .y(scl));                         // d_w * d_x
    dly #(32, LM) dsf (.clk, .d(sfk), .q(sfk_d));
    fmul m2 (.clk, .a(sfk_d), .b(scl), .y(term));                       // f32(sum) * (d_w * d_x)
    // step tag: {partial, first block of the row (starts from +0), one of the last 4 blocks, the row's last block}
    wire          cl = sbq[cpar] == nsb - 16'd1 && ck >= 4'd4;
    logic [4:0]   ctag;
    dly #(5, LC) dct (.clk, .d({ck[1:0], sbq[cpar] == 16'd0 && ck < 4'd4, cl, cl && ck == 4'd7}), .q(ctag));
    logic [LC-1:0] cv_sr;                                               // step valid (with reset)
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) cv_sr <= '0; else cv_sr <= {cv_sr[LC-2:0], chain};

    // ---------------- W16: products, pairwise tree, fold into partial (beat mod 4)
    logic [15:0]  wt;                             // beat index within the row
    logic [1023:0] xf_rd;
    logic [127:0] beat1;
    logic [1:0]   wq1;
    always_ff @(posedge clk) begin                   // the W16 path only sees beats of W16 GEMVs (power, sim speed)
        xf_rd <= xf[AW'(wt >> 2)]; wq1 <= wt[1:0];
        if (w16) beat1 <= beat;
    end
    logic [31:0]  wp [8], wl1 [4], wl2 [2], wsum;
    for (genvar e = 0; e < 8; e++) begin : w16p
        fmul m (.clk, .a({beat1[16*e +: 16], 16'd0}), .b(xf_rd[32 * (8 * wq1 + e) +: 32]), .y(wp[e]));
    end
    for (genvar e = 0; e < 4; e++) begin : w16a
        fadd a (.clk, .a(wp[2*e]), .b(wp[2*e+1]), .y(wl1[e]));
    end
    fadd w2a (.clk, .a(wl1[0]), .b(wl1[1]), .y(wl2[0]));
    fadd w2b (.clk, .a(wl1[2]), .b(wl1[3]), .y(wl2[1]));
    fadd w3  (.clk, .a(wl2[0]), .b(wl2[1]), .y(wsum));
    wire          wv = w16 && beat_valid;
    logic [4:0]   wtag;
    dly #(5, LW) dwt (.clk, .d({wt[1:0], wt < 16'd4, 17'(wt) + 17'd4 >= 17'(nsb), wt == nsb - 16'd1}), .q(wtag));
    logic [LW-1:0] wv_sr;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) wv_sr <= '0; else wv_sr <= {wv_sr[LW-2:0], wv};

    // ---------------- partial-sum adder (chain or W16, never both in one GEMV)
    logic [31:0]  acc [4], fin [4];
    wire  [4:0]   tg = w16 ? wtag : ctag;
    wire          av = w16 ? wv_sr[LW-1] : cv_sr[LC-1];
    logic [31:0]  asum;
    fadd pa (.clk, .a(tg[2] ? 32'd0 : acc[tg[4:3]]), .b(w16 ? wsum : term), .y(asum));
    logic [LA-1:0] av_sr;
    logic [4:0]   tg_d;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) av_sr <= '0; else av_sr <= {av_sr[LA-2:0], av};
    dly #(5, LA) dtg (.clk, .d(tg), .q(tg_d));
    wire          ares = av_sr[LA-1];
    always_ff @(posedge clk) if (ares) begin
        acc[tg_d[4:3]] <= asum;
        if (tg_d[1]) fin[tg_d[4:3]] <= asum;
    end

    // ---------------- row end: (p0 + p1) + (p2 + p3), the partial just finished taken from the adder
    logic [31:0]  f [4], c01, c23, yv;
    always_comb
        for (int q = 0; q < 4; q++) begin
            f[q] = (q == int'(tg_d[4:3])) ? asum : fin[q];
            if (w16 && nsb < 16'd4 && q >= int'(nsb)) f[q] = 32'd0;       // partials a short row never touched
        end
    fadd fc0 (.clk, .a(f[0]), .b(f[1]), .y(c01));
    fadd fc1 (.clk, .a(f[2]), .b(f[3]), .y(c23));
    fadd fc2 (.clk, .a(c01), .b(c23), .y(yv));
    logic [2 * LA - 1:0] yo_sr;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin yo_sr <= '0; out_valid <= 0; end
        else begin yo_sr <= {yo_sr[2 * LA - 2:0], ares && tg_d[0]}; out_valid <= yo_sr[2 * LA - 1]; end
    always_ff @(posedge clk) y <= yv;

    // ---------------- control
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wt <= 0; bi <= 0; sb <= 0; nsums[0] <= 0; nsums[1] <= 0; busy <= 0; dpar <= 0; cpar <= 0; chain <= 0; ck <= 0;
        end else begin
            if (mac_ov) begin
                sums[pq[1]][kq[1]] <= mac_sum;
                nsums[pq[1]] <= nsums[pq[1]] + 4'd1;
            end
            if (wv) wt <= (wt == nsb - 16'd1) ? 16'd0 : wt + 16'd1;    // W16: row ends after nsb beats
            if (!w16 && take) begin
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
            if (chain) begin                                           // steps read sums/scales only when issued
                ck <= ck + 4'd1;
                if (ck == 4'd7) begin
                    chain <= 1'b0; busy[cpar] <= 1'b0; nsums[cpar] <= 0; cpar <= ~cpar;
                end
            end
        end
    end
endmodule
