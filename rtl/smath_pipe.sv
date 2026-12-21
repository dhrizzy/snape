// v3 pipelined Snape math: the exact op sequences of smath_exp / smath_tanh / smath_log / smath_softplus (and so of
// compiler/potionmaster/smath.py), built from fadd / fmul / fdiv with side operands delayed to meet them.
// One input per cycle, registered output; latencies LEXP / LTANH / LLOG / LSP in fp_lat.svh.

module exp_p (input logic clk, input logic [31:0] x, output logic [31:0] y);
    `include "smath_consts.svh"
    `include "fp_lat.svh"
    localparam int TN = LM + 2 * LA;                    // n = round(x * log2e)
    localparam int TR = TN + LM + 2 * LA;               // r = (x - n*LN2_HI) - n*LN2_LO
    localparam int TP = TR + 6 * (LM + LA);             // Horner polynomial
    function automatic int f2i(input logic [31:0] v);   // integer-valued float -> int (saturating beyond the clamp)
        int e, m;
        e = int'(v[30:23]);
        if (e < 127) return 0;
        if (e > 135) return v[31] ? -300 : 300;
        m = int'({1'b1, v[22:0]}) >>> (150 - e);
        return v[31] ? -m : m;
    endfunction
    function automatic logic [31:0] pow2(input int k);  // 2^k, k in [-126, 127]
        return {1'b0, 8'(k + 127), 23'd0};
    endfunction
    function automatic logic fgt(input logic [31:0] a, input logic [31:0] c);   // a > c, c finite
        if (a[31] != c[31]) return !a[31] && (a[30:0] != 0 || c[30:0] != 0);
        return a[31] ? (a[30:0] < c[30:0]) : (a[30:0] > c[30:0]);
    endfunction

    logic [31:0] t0, t1, n, h, l, ld, xd, xh, r, s1, s2, xe, p2a, p2r, p2a_d, p2r_d;
    fmul u0 (.clk, .a(x),  .b(LOG2E),  .y(t0));
    fadd u1 (.clk, .a(t0), .b(MAGIC),  .y(t1));
    fadd u2 (.clk, .a(t1), .b(NMAGIC), .y(n));                        // TN
    fmul u3 (.clk, .a(n),  .b(LN2_HI), .y(h));
    fmul u5 (.clk, .a(n),  .b(LN2_LO), .y(l));
    dly #(32, TN + LM) dx (.clk, .d(x), .q(xd));
    fadd u4 (.clk, .a(xd), .b({~h[31], h[30:0]}), .y(xh));
    dly #(32, LA) dl (.clk, .d(l), .q(ld));
    fadd u6 (.clk, .a(xh), .b({~ld[31], ld[30:0]}), .y(r));          // TR
    logic [31:0] pa [7], pm [6], rk [6];
    assign pa[0] = C[0];
    for (genvar k = 0; k < 6; k++) begin : horner                     // p = p*r + c
        dly #(32, k * (LM + LA)) dr (.clk, .d(r), .q(rk[k]));
        fmul m (.clk, .a(pa[k]), .b(rk[k]), .y(pm[k]));
        fadd a (.clk, .a(pm[k]), .b(C[k + 1]), .y(pa[k + 1]));
    end
    int ni, ai, ri;
    always_comb begin
        ni = f2i(n);
        ni = ni < -252 ? -252 : (ni > 128 ? 128 : ni);
        ai = ni < -126 ? -126 : (ni > 127 ? 127 : ni);
        ri = ni - ai;
        ri = ri < -126 ? -126 : (ri > 1 ? 1 : ri);
        p2a = pow2(ai);
        p2r = pow2(ri);
    end
    dly #(32, TP - TN)      da (.clk, .d(p2a), .q(p2a_d));
    dly #(32, TP + LM - TN) dr (.clk, .d(p2r), .q(p2r_d));
    fmul u7 (.clk, .a(pa[6]), .b(p2a_d), .y(s1));
    fmul u8 (.clk, .a(s1), .b(p2r_d), .y(s2));                        // TP + 2 LM
    dly #(32, TP + 2 * LM) dx2 (.clk, .d(x), .q(xe));
    always_ff @(posedge clk)
        if (xe[30:23] == 8'hFF && xe[22:0] != 0) y <= xe;               // NaN passes through
        else if (fgt(xe, X_MAX))                 y <= 32'h7F800000;
        else if (fgt(X_MIN, xe))                 y <= 32'h00000000;
        else                                     y <= s2;
endmodule

// tanh: ax = |x|; t = 1 - 2 / (exp(2 ax) + 1); |x| < 2^-12 -> ax; copysign(t, x)
module tanh_p (input logic clk, input logic [31:0] x, output logic [31:0] y);
    `include "smath_consts.svh"
    `include "fp_lat.svh"
    localparam logic [31:0] ONE = 32'h3F800000, TWO = 32'h40000000;
    localparam int T = LM + LEXP + 2 * LA + LDIV;
    logic [31:0] m2, e, d, q, t, xd, mag;
    fmul  u0 (.clk, .a(TWO), .b({1'b0, x[30:0]}), .y(m2));
    exp_p u1 (.clk, .x(m2), .y(e));
    fadd  u2 (.clk, .a(e), .b(ONE), .y(d));
    fdiv  u3 (.clk, .a(TWO), .b(d), .y(q));
    fadd  u4 (.clk, .a(ONE), .b({~q[31], q[30:0]}), .y(t));
    dly #(32, T) dx (.clk, .d(x), .q(xd));
    assign mag = (xd[30:0] < TANH_TINY[30:0]) ? {1'b0, xd[30:0]} : t;
    always_ff @(posedge clk) y <= (xd[30:23] == 8'hFF && xd[22:0] != 0) ? 32'h7FC00000 : {xd[31], mag[30:0]};
endmodule

// log: x = m * 2^e, m in (sqrt2/2, sqrt2], s = (m-1)/(m+1), lm = 2s * P(s^2), y = e*LN2_HI + (lm + e*LN2_LO)
module log_p (input logic clk, input logic [31:0] x, output logic [31:0] y);
    `include "smath_consts.svh"
    `include "fp_lat.svh"
    localparam logic [31:0] ONE = 32'h3F800000, NEG_ONE = 32'hBF800000, TWO = 32'h40000000, P24 = 32'h4B800000;
    localparam int TS = LM + LA + LDIV;                 // s
    localparam int TH = TS + LM + 4 * (LM + LA);        // Horner in s^2
    localparam int TE = TH + LM + 2 * LA;               // y before specials
    logic [31:0] xs24, x1, xs, m0, m, num, den, s, s2, s2s, s2s_d, lm, ef, ef_d, ehi, ehi_d, elo, inner, yv, xe;
    logic        sub, big;
    logic signed [9:0] ei;
    fmul u0 (.clk, .a(x), .b(P24), .y(xs24));                         // exact: x * 2^24
    dly #(32, LM) d1 (.clk, .d(x), .q(x1));
    always_comb begin
        sub = x1[30:23] == 8'd0;
        xs  = sub ? xs24 : x1;
        m0  = {9'h07F, xs[22:0]};                                     // mantissa | 1.0
        big = m0 > SQRT2_T;
        m   = big ? {9'h07E, xs[22:0]} : m0;                          // m * 0.5 (exact)
        ei  = 10'(xs[30:23]) - 10'sd127 - (sub ? 10'sd24 : 10'sd0) + (big ? 10'sd1 : 10'sd0);
    end
    logic [31:0] efc;
    int28_to_fp32 u1 (.v(28'(ei)), .y(efc));
    always_ff @(posedge clk) ef <= efc;                               // LM + 1
    fadd u2 (.clk, .a(m), .b(NEG_ONE), .y(num));
    fadd u3 (.clk, .a(m), .b(ONE), .y(den));
    fdiv u4 (.clk, .a(num), .b(den), .y(s));                          // TS
    fmul u5 (.clk, .a(s), .b(s), .y(s2));
    logic [31:0] pa [4], pm [4], s2k [4];
    for (genvar k = 0; k < 4; k++) begin : horner                     // p = p*s2 + LC[k+1], p0 = LC[0]
        dly #(32, k * (LM + LA)) ds (.clk, .d(s2), .q(s2k[k]));
        fmul hm (.clk, .a(k == 0 ? LC[0] : pa[k == 0 ? 0 : k - 1]), .b(s2k[k]), .y(pm[k]));
        fadd ha (.clk, .a(pm[k]), .b(LC[k + 1]), .y(pa[k]));
    end
    fmul u6 (.clk, .a(TWO), .b(s), .y(s2s));                          // TS + LM
    dly #(32, TH - TS - LM) dss (.clk, .d(s2s), .q(s2s_d));
    fmul u7 (.clk, .a(s2s_d), .b(pa[3]), .y(lm));                     // TH + LM
    dly #(32, TH - LM - 1) de (.clk, .d(ef), .q(ef_d));               // ef at LM + 1 -> TH
    fmul u8 (.clk, .a(ef_d), .b(LN2_HI), .y(ehi));
    fmul u9 (.clk, .a(ef_d), .b(LN2_LO), .y(elo));                    // TH + LM
    fadd u10 (.clk, .a(lm), .b(elo), .y(inner));                      // TH + LM + LA
    dly #(32, LA) dh (.clk, .d(ehi), .q(ehi_d));
    fadd u11 (.clk, .a(ehi_d), .b(inner), .y(yv));                    // TE
    dly #(32, TE) dx (.clk, .d(x), .q(xe));
    always_ff @(posedge clk)
        if (xe[30:0] == 0) y <= 32'hFF800000;
        else if (xe[31] || (xe[30:23] == 8'hFF && xe[22:0] != 0)) y <= 32'h7FC00000;
        else if (xe[30:23] == 8'hFF) y <= 32'h7F800000;
        else y <= yv;
endmodule

// softplus(x) = log(1 + exp(x)); x > 20 -> x, x < -15 -> exp(x)
module softplus_p (input logic clk, input logic [31:0] x, output logic [31:0] y);
    `include "smath_consts.svh"
    `include "fp_lat.svh"
    localparam int T = LEXP + LA + LLOG;
    logic [31:0] ex, op1, lg, xd, exd;
    logic        nan;
    exp_p  ue (.clk, .x(x), .y(ex));
    fadd   ua (.clk, .a(32'h3F800000), .b(ex), .y(op1));
    log_p  ul (.clk, .x(op1), .y(lg));
    dly #(32, T) dx (.clk, .d(x), .q(xd));
    dly #(32, LA + LLOG) de (.clk, .d(ex), .q(exd));
    assign nan = xd[30:23] == 8'hFF && xd[22:0] != 0;
    always_ff @(posedge clk)
        if (!nan && !xd[31] && xd[30:0] > SP_HI[30:0]) y <= xd;
        else if (!nan && xd[31] && xd[30:0] > SP_LO[30:0]) y <= exd;
        else y <= lg;
endmodule
