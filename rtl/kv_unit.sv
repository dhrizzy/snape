// KV unit for the BF16 KV format (spec 4.3 v1 default), bit-exact with the reference (ref.py KV ops, fmt = W16):
//   KVSTORE  row = bf16(sp[b : b+hd]) (round to nearest even), written as hd*2/16 beats at addr
//   KVDOT    y[a + h*pad16(n) + j] = K_j . q_h  (W16 beat tree: 8 products, pairwise, acc += beat sum),
//            q_h at b + h*hd, h < g: one K row read serves g query heads (grouped GQA)
//   KVAXPY   out[a + h*hd + i] = sum_j p_h[j] * V_j[i], folded in order j = 0..n-1, p_h at b + h*pad16(n)
// One memory beat at a time (blocking): correctness first; the cycle model covers the pipelined version.
module kv_unit (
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
    // scratchpad (one read, one write per cycle)
    output logic [17:0]   sp_raddr,
    input  logic [31:0]   sp_rdata,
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
    localparam logic [7:0] KVDOT = 8'h21, KVAXPY = 8'h22, KVSTORE = 8'h23;
    typedef enum logic [3:0] {IDLE, ST_RD, ST_WR, D_FETCH, D_Q, D_ACC, D_OUT, X_P, X_FETCH, X_ACC} st_t;
    st_t st;
    logic [7:0]   op_;
    logic [17:0]  a_, b_, n_, ns;
    logic [9:0]   hd_;
    logic [4:0]   g_, h;
    logic [39:0]  base;
    logic [17:0]  j;                       // row
    logic [9:0]   bt, k;                   // beat in row, element in beat (or word counter)
    logic [127:0] beat;
    logic [31:0]  acc [16], preg [16], qreg [8];
    wire  [9:0]   nbeats = hd_ >> 3;       // 8 bf16 per 16-byte beat

    assign busy = st != IDLE;

    // BF16 helpers
    function automatic logic [15:0] to_bf16(input logic [31:0] u);
        logic [32:0] t;
        t = {1'b0, u} + 33'h7FFF + 33'(u[16]);
        return t[31:16];
    endfunction
    function automatic logic [31:0] bf(input int idx);           // element idx of the current beat, as f32
        return {beat[16*idx +: 16], 16'd0};
    endfunction

    // KVDOT beat tree for head h: ((p0+p1)+(p2+p3)) + ((p4+p5)+(p6+p7)), then acc + tree
    logic [31:0] pr [8], l1 [4], l2 [2], tsum, dacc;
    for (genvar e = 0; e < 8; e++) begin : pm
        fp32_mul mu (.a({beat[16*e +: 16], 16'd0}), .b(qreg[e]), .y(pr[e]));
    end
    for (genvar e = 0; e < 4; e++) begin : t1
        fp32_add ad (.a(pr[2*e]), .b(pr[2*e+1]), .y(l1[e]));
    end
    fp32_add t2a (.a(l1[0]), .b(l1[1]), .y(l2[0]));
    fp32_add t2b (.a(l1[2]), .b(l1[3]), .y(l2[1]));
    fp32_add t3  (.a(l2[0]), .b(l2[1]), .y(tsum));
    fp32_add ta  (.a(acc[h]), .b(tsum), .y(dacc));
    // KVAXPY: out + p_h * v
    logic [31:0] xv, xp, xo;
    assign xv = {beat[16*k[2:0] +: 16], 16'd0};
    fp32_mul xm (.a(preg[h]), .b(xv), .y(xp));
    fp32_add xa (.a(j == 0 ? 32'd0 : sp_rdata), .b(xp), .y(xo));

    always_comb begin
        sp_raddr = 0; sp_we = 0; sp_waddr = 0; sp_wdata = 0;
        rd_valid = 0; rd_addr = base + 40'(j) * 40'(hd_) * 40'd2 + 40'(bt) * 40'd16;
        wr_valid = 0; wr_addr = base + 40'(bt) * 40'd16; wr_data = beat;
        case (st)
            ST_RD:   sp_raddr = b_ + 18'(bt) * 18'd8 + 18'(k);
            ST_WR:   wr_valid = 1;
            D_FETCH, X_FETCH: rd_valid = 1;
            D_Q:     sp_raddr = b_ + 18'(h) * 18'(hd_) + 18'(bt) * 18'd8 + 18'(k);
            D_OUT:   begin sp_we = 1; sp_waddr = a_ + 18'(h) * ns + j; sp_wdata = acc[h]; end
            X_P:     sp_raddr = b_ + 18'(h) * ns + j;
            X_ACC:   begin
                sp_raddr = a_ + 18'(h) * 18'(hd_) + 18'(bt) * 18'd8 + 18'(k);
                sp_we = 1; sp_waddr = sp_raddr; sp_wdata = xo;
            end
            default: ;
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) st <= IDLE;
        else case (st)
            IDLE: if (cmd_valid) begin
                op_ <= op; a_ <= a; b_ <= b; n_ <= n; hd_ <= hd; g_ <= (g == 0) ? 5'd1 : g; base <= addr;
                ns <= (n + 18'd15) & ~18'd15;
                j <= 0; bt <= 0; k <= 0; h <= 0;
                for (int q = 0; q < 16; q++) acc[q] <= 32'd0;
                if (op == KVSTORE) st <= ST_RD;
                else if (op == KVDOT) st <= D_FETCH;
                else st <= X_P;
            end
            // ---- KVSTORE: gather 8 words -> one bf16 beat -> write
            ST_RD: begin
                beat[16*k[2:0] +: 16] <= to_bf16(sp_rdata);
                k <= k + 1;
                if (k == 7) st <= ST_WR;
            end
            ST_WR: if (wr_done) begin
                k <= 0; bt <= bt + 1;
                if (bt + 1 == nbeats) st <= IDLE;
                else st <= ST_RD;
            end
            // ---- KVDOT
            D_FETCH: if (rd_done) begin beat <= rd_data; h <= 0; k <= 0; st <= D_Q; end
            D_Q: begin                                     // load q_h[beat*8 .. +7], then accumulate
                qreg[k[2:0]] <= sp_rdata;
                k <= k + 1;
                if (k == 7) st <= D_ACC;
            end
            D_ACC: begin
                acc[h] <= dacc;
                k <= 0;
                if (h + 1 < g_) begin h <= h + 1; st <= D_Q; end
                else begin
                    h <= 0;
                    if (bt + 1 < nbeats) begin bt <= bt + 1; st <= D_FETCH; end
                    else st <= D_OUT;
                end
            end
            D_OUT: begin                                   // write this row's score for every head
                acc[h] <= 32'd0;
                if (h + 1 < g_) h <= h + 1;
                else begin
                    h <= 0; bt <= 0;
                    if (j + 1 < n_) begin j <= j + 1; st <= D_FETCH; end
                    else st <= IDLE;
                end
            end
            // ---- KVAXPY
            X_P: begin                                     // p_h[j] for every head
                preg[h] <= sp_rdata;
                if (h + 1 < g_) h <= h + 1;
                else begin h <= 0; st <= X_FETCH; end
            end
            X_FETCH: if (rd_done) begin beat <= rd_data; h <= 0; k <= 0; st <= X_ACC; end
            X_ACC: begin                                   // out[h][bt*8+k] (+)= p_h * v
                if (k[2:0] == 7) begin
                    k <= 0;
                    if (h + 1 < g_) h <= h + 1;
                    else begin
                        h <= 0;
                        if (bt + 1 < nbeats) begin bt <= bt + 1; st <= X_FETCH; end
                        else begin
                            bt <= 0;
                            if (j + 1 < n_) begin j <= j + 1; st <= X_P; end
                            else st <= IDLE;
                        end
                    end
                end else k <= k + 1;
            end
            default: st <= IDLE;
        endcase
    end
endmodule
