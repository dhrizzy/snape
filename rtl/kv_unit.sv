// KV unit (v3, pipelined) for the BF16 KV format (spec 4.3 v1 default), bit-exact with the reference (ref.py KV ops):
//   KVSTORE  row = bf16(sp[b : b+hd]) (round to nearest even), written as hd*2/16 beats at addr
//   KVDOT    y[a + h*pad16(n) + j] = K_j . q_h  (W16 beat tree: 8 products, pairwise; beat sums folded into 4 partials,
//            spec 3 v2), q_h at b + h*hd, h < g: one K row read serves g query heads (grouped GQA)
//   KVAXPY   out[a + h*hd + i] = sum_j p_h[j] * V_j[i], folded in order j = 0..n-1, p_h at b + h*pad16(n)
// One (beat, head) per cycle: the next K/V beat is fetched while the last head of the current one issues, so a beat
// costs g cycles. A local 8-bank buffer holds the q vectors (KVDOT, preloaded 4 words a cycle) or the out accumulators
// (KVAXPY, copied to the scratchpad at the end); all FP is pipelined (fp_pipe.sv). Scratchpad reads are synchronous.
// shortcut: g * hd <= MAXQ words and hd >= 32 (4+ beats a row keeps a buffer row's next update LX cycles away).
module kv_unit #(parameter int MAXQ = 16384) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          cmd_valid,
    input  logic [7:0]    op,              // 0x21 KVDOT, 0x22 KVAXPY, 0x23 KVSTORE
    input  logic [17:0]   a, b,
    input  logic [17:0]   n,
    input  logic [9:0]    hd,
    input  logic [4:0]    g,
    input  logic [39:0]   addr,
    output logic          busy,
    // scratchpad: synchronous reads (data the cycle after sp_raddr; sp_rdata4 = sp[sp_raddr +: 4]), one write
    output logic [17:0]   sp_raddr,
    input  logic [31:0]   sp_rdata,
    input  logic [127:0]  sp_rdata4,
    output logic          sp_we,
    output logic [17:0]   sp_waddr,
    output logic [31:0]   sp_wdata,
    // memory: blocking beat read / write
    output logic          rd_valid,
    output logic [39:0]   rd_addr,
    input  logic          rd_done,
    input  logic [127:0]  rd_data,
    output logic          wr_valid,
    output logic [39:0]   wr_addr,
    output logic [127:0]  wr_data,
    input  logic          wr_done
);
    `include "fp_lat.svh"
    localparam logic [7:0] KVDOT = 8'h21, KVAXPY = 8'h22, KVSTORE = 8'h23;
    localparam int QR = MAXQ / 8, QW = $clog2(QR);
    localparam int LP = 1 + LM;                       // issue -> products
    localparam int LD = LP + 3 * LA;                  // issue -> KVDOT beat sum
    localparam int LX = LP + LA;                      // issue -> KVAXPY new out values
    typedef enum logic [3:0] {IDLE, ST_RD, ST_WR, Q_LD, D_FETCH, D_ISSUE, P_LD, X_FETCH, X_ISSUE, X_OUT, DRAIN} st_t;
    st_t st;
    logic [7:0]   op_;
    logic [17:0]  a_, b_, n_, ns, j;
    logic [9:0]   hd_, bt, k;
    logic [4:0]   g_, h;
    logic [39:0]  base;
    logic [127:0] beat;
    logic [31:0]  preg [16];
    logic [7:0]   drain;
    logic [17:0]  w;                                  // Q_LD / X_OUT word counter
    wire  [9:0]   nbeats = hd_ >> 3;                  // 8 bf16 per 16-byte beat
    wire  [2:0]   km1 = k[2:0] - 3'd1;               // KVSTORE: element whose read was issued last cycle
    wire  [17:0]  gw = 18'(g_) * 18'(hd_);            // words of q / out
    assign busy = st != IDLE;

    function automatic logic [15:0] to_bf16(input logic [31:0] u);
        logic [32:0] t;
        t = {1'b0, u} + 33'h7FFF + 33'(u[16]);
        return t[31:16];
    endfunction

    // ---------------- local buffer: row = h * nbeats + bt, bank = element of the beat
    logic [QW-1:0] qb_ra, qb_wa;
    logic [7:0]    qb_we;
    logic [31:0]   qb_wd [8], qb_rd [8];
    for (genvar e = 0; e < 8; e++) begin : qbank
        logic [31:0] m [QR];
        always_ff @(posedge clk) begin
            if (qb_we[e]) m[qb_wa] <= qb_wd[e];
            qb_rd[e] <= m[qb_ra];
        end
    end

    // ---------------- issue: one (beat, head) per cycle in D_ISSUE / X_ISSUE
    wire          iss = st == D_ISSUE || st == X_ISSUE;
    wire          dot = op_ == KVDOT;
    wire  [QW-1:0] irow = QW'(h) * QW'(nbeats) + QW'(bt);
    logic [127:0] beat_q;
    logic [31:0]  p_q;
    always_ff @(posedge clk) begin beat_q <= beat; p_q <= preg[h]; end
    // tag: {head, partial, first beat of the row, one of the last 4, last beat, j == 0, j, bt}
    localparam int TW = 5 + 2 + 1 + 1 + 1 + 1 + 18 + 10;
    localparam int TH = TW - 1, TP = TW - 6, TF = TW - 8, TL = TW - 9, TE = TW - 10, TJ0 = 28;
    logic [TW-1:0] itag, tp, tx, td, td2, td3;
    assign itag = {h, bt[1:0], bt < 10'd4, 11'(bt) + 11'd4 >= 11'(nbeats), bt == nbeats - 10'd1, j == 18'd0, j, bt};
    dly #(TW, LP) dtp (.clk, .d(itag), .q(tp));
    dly #(TW, LX) dtx (.clk, .d(itag), .q(tx));
    dly #(TW, LD) dtd (.clk, .d(itag), .q(td));
    logic [LD:1]  iv_sr;                                                 // issue valid, delayed
    always_ff @(posedge clk or negedge rst_n) if (!rst_n) iv_sr <= '0; else iv_sr <= {iv_sr[LD-1:1], iss};

    // products: KVDOT K_e * q_e, KVAXPY p * V_e (operand order as the reference)
    logic [31:0]  pr [8], l1 [4], l2 [2], tsum, old_d [8], xo [8];
    for (genvar e = 0; e < 8; e++) begin : prod
        fmul m (.clk, .a(dot ? {beat_q[16*e +: 16], 16'd0} : p_q), .b(dot ? qb_rd[e] : {beat_q[16*e +: 16], 16'd0}),
                .y(pr[e]));
        dly #(32, LM) dold (.clk, .d(qb_rd[e]), .q(old_d[e]));
        fadd ax (.clk, .a(tp[TJ0] ? 32'd0 : old_d[e]), .b(pr[e]), .y(xo[e]));   // KVAXPY: j == 0 starts from +0
    end
    for (genvar e = 0; e < 4; e++) begin : t1
        fadd ad (.clk, .a(pr[2*e]), .b(pr[2*e+1]), .y(l1[e]));
    end
    fadd t2a (.clk, .a(l1[0]), .b(l1[1]), .y(l2[0]));
    fadd t2b (.clk, .a(l1[2]), .b(l1[3]), .y(l2[1]));
    fadd t3  (.clk, .a(l2[0]), .b(l2[1]), .y(tsum));
    wire          xv = iv_sr[LX] && !dot;                                // KVAXPY: new out values for row tx

    // KVDOT: partial (beat mod 4) + beat sum, then (p0 + p1) + (p2 + p3) after the row's last beat
    logic [31:0]  acc [16][4], fin [16][4], psum, f [4], s01, s23, score;
    fadd pa (.clk, .a(td[TF] ? 32'd0 : acc[td[TH -: 5]][td[TP -: 2]]), .b(tsum), .y(psum));
    dly #(TW, LA) dtd2 (.clk, .d(td), .q(td2));
    logic [LA-1:0] pv_sr;
    always_ff @(posedge clk or negedge rst_n) if (!rst_n) pv_sr <= '0; else pv_sr <= {pv_sr[LA-2:0], iv_sr[LD] && dot};
    wire          pres = pv_sr[LA-1];
    wire  [4:0]   ph = td2[TH -: 5];
    wire  [1:0]   pp = td2[TP -: 2];
    always_ff @(posedge clk) if (pres) begin
        acc[ph][pp] <= psum;
        if (td2[TL]) fin[ph][pp] <= psum;
    end
    always_comb for (int q = 0; q < 4; q++) f[q] = (q == int'(pp)) ? psum : fin[ph][q];
    fadd sa (.clk, .a(f[0]), .b(f[1]), .y(s01));
    fadd sb (.clk, .a(f[2]), .b(f[3]), .y(s23));
    fadd sc (.clk, .a(s01), .b(s23), .y(score));
    logic [2 * LA - 1:0] sv_sr;
    always_ff @(posedge clk or negedge rst_n) if (!rst_n) sv_sr <= '0; else sv_sr <= {sv_sr[2 * LA - 2:0], pres && td2[TE]};
    dly #(TW, 2 * LA) dtd3 (.clk, .d(td2), .q(td3));
    wire          sv = sv_sr[2 * LA - 1];

    // next beat: KVDOT walks (j, bt) over all n rows; KVAXPY stays inside row j (P_LD between rows)
    logic [9:0]   nbt;
    logic [17:0]  nj;
    logic         last_beat;
    always_comb begin
        nbt = bt + 10'd1; nj = j;
        if (nbt == nbeats) begin nbt = 0; nj = j + 18'd1; end
        last_beat = (st == X_ISSUE) ? bt + 10'd1 == nbeats : nj == n_;
    end

    // ---------------- scratchpad, buffer and memory ports
    logic         xo_v;                                // X_OUT: word w-1 is on qb_rd
    always_comb begin
        sp_raddr = 0; sp_we = 0; sp_waddr = 0; sp_wdata = 0;
        qb_ra = irow; qb_wa = 0; qb_we = 0;
        for (int e = 0; e < 8; e++) qb_wd[e] = 0;
        rd_valid = 0; rd_addr = base + 40'(j) * 40'(hd_) * 40'd2 + 40'(bt) * 40'd16;
        wr_valid = 0; wr_addr = base + 40'(bt) * 40'd16; wr_data = beat;
        case (st)
            ST_RD:   sp_raddr = b_ + 18'(bt) * 18'd8 + 18'(k);
            ST_WR:   wr_valid = 1;
            Q_LD:    sp_raddr = b_ + w;                                          // q of all heads, 4 words a cycle
            D_FETCH, X_FETCH: rd_valid = 1;
            P_LD:    sp_raddr = b_ + 18'(h) * ns + j;                            // p_h[j]
            X_OUT:   qb_ra = QW'(w >> 3);
            default: ;
        endcase
        if (iss && h + 5'd1 >= g_ && !last_beat) begin                           // next beat while the last head issues
            rd_valid = 1;
            rd_addr  = base + 40'(nj) * 40'(hd_) * 40'd2 + 40'(nbt) * 40'd16;
        end
        if (st == Q_LD && w != 0) begin                                          // words w-4 .. w-1 arrived
            qb_wa = QW'((w - 18'd4) >> 3);
            for (int e = 0; e < 4; e++) begin
                qb_we[4 * (((w - 18'd4) >> 2) & 18'd1) + e] = 1'b1;
                qb_wd[4 * (((w - 18'd4) >> 2) & 18'd1) + e] = sp_rdata4[32 * e +: 32];
            end
        end
        if (xv) begin
            qb_wa = QW'(tx[TH -: 5]) * QW'(nbeats) + QW'(tx[9:0]); qb_we = 8'hFF;
            for (int e = 0; e < 8; e++) qb_wd[e] = xo[e];
        end
        if (sv) begin sp_we = 1; sp_waddr = a_ + 18'(td3[TH -: 5]) * ns + td3[27:10]; sp_wdata = score; end
        if (xo_v) begin sp_we = 1; sp_waddr = a_ + w - 18'd1; sp_wdata = qb_rd[3'(w - 18'd1)]; end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin st <= IDLE; xo_v <= 0; end
        else begin
            xo_v <= 1'b0;
            case (st)
                IDLE: if (cmd_valid) begin
                    op_ <= op; a_ <= a; b_ <= b; n_ <= n; hd_ <= hd; g_ <= (g == 0) ? 5'd1 : g; base <= addr;
                    ns <= (n + 18'd15) & ~18'd15;
                    j <= 0; bt <= 0; k <= 0; h <= 0; w <= 0;
                    if (op == KVSTORE) st <= ST_RD;
                    else if (op == KVDOT) st <= Q_LD;
                    else st <= P_LD;
                end
                // ---- KVSTORE: gather 8 words -> one bf16 beat -> write
                ST_RD: begin                                   // k = 0..8: word k-1 arrives while k is addressed
                    if (k != 0) beat[16 * km1 +: 16] <= to_bf16(sp_rdata);
                    k <= k + 1;
                    if (k == 8) st <= ST_WR;
                end
                ST_WR: if (wr_done) begin
                    k <= 0; bt <= bt + 1;
                    if (bt + 1 == nbeats) st <= IDLE;
                    else st <= ST_RD;
                end
                // ---- KVDOT: load q (g * hd words), then one (beat, head) per cycle over all rows
                Q_LD: begin
                    w <= w + 18'd4;
                    if (w >= gw) st <= D_FETCH;                // the last 4 words are written this cycle
                end
                D_FETCH: if (rd_done) begin beat <= rd_data; h <= 0; st <= D_ISSUE; end
                D_ISSUE:
                    if (h + 5'd1 < g_) h <= h + 5'd1;
                    else begin
                        h <= 0;
                        if (last_beat) begin st <= DRAIN; drain <= 8'(LD + 3 * LA + 4); end
                        else begin beat <= rd_data; bt <= nbt; j <= nj; end
                    end
                // ---- KVAXPY: per row, p for every head, then (beat, head) issues accumulating in the buffer
                P_LD: begin                                    // h = 0..g: p_{h-1}[j] arrives while h is addressed
                    if (h != 0) preg[h - 5'd1] <= sp_rdata;
                    if (h < g_) h <= h + 5'd1;
                    else begin h <= 0; bt <= 0; st <= X_FETCH; end
                end
                X_FETCH: if (rd_done) begin beat <= rd_data; h <= 0; st <= X_ISSUE; end
                X_ISSUE:
                    if (h + 5'd1 < g_) h <= h + 5'd1;
                    else begin
                        h <= 0;
                        if (!last_beat) begin beat <= rd_data; bt <= bt + 10'd1; end
                        else if (j + 18'd1 < n_) begin j <= j + 18'd1; st <= P_LD; end
                        else begin st <= DRAIN; drain <= 8'(LX + LA + 4); end
                    end
                X_OUT: begin                                   // out buffer -> scratchpad, one word a cycle
                    w <= w + 18'd1;
                    xo_v <= w < gw;
                    if (w >= gw) st <= IDLE;
                end
                DRAIN: if (drain != 0) drain <= drain - 8'd1;
                       else if (op_ == KVAXPY) begin w <= 0; st <= X_OUT; end
                       else st <= IDLE;
                default: st <= IDLE;
            endcase
        end
    end
endmodule
