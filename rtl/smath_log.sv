// Snape log(x), the exact op sequence of smath.log (spec 6.2): subnormals normalised by 2^24, x = m * 2^e with
// m in (sqrt2/2, sqrt2], s = (m-1)/(m+1), lm = 2s * P(s^2) (Horner, deg 4 in s^2), y = e*LN2_HI + (lm + e*LN2_LO).
// Specials: +-0 -> -inf, x < 0 or NaN -> NaN, +inf -> +inf. Built from the verified fp32 units.
module smath_log (
    input  logic [31:0] x,
    output logic [31:0] y
);
    `include "smath_consts.svh"
    localparam logic [31:0] ONE = 32'h3F800000, NEG_ONE = 32'hBF800000, TWO = 32'h40000000, P24 = 32'h4B800000;
    logic [31:0] xs24, xs, m0, m, ef, num, den, s, s2, s2s, lm, ehi, elo, inner, yv;
    logic [31:0] pm [4], pa [4];
    logic        sub, big;
    logic signed [9:0] ei;
    assign sub = x[30:23] == 8'd0;
    fp32_mul u0 (.a(x), .b(P24), .y(xs24));                      // exact: x * 2^24
    assign xs  = sub ? xs24 : x;
    assign m0  = {9'h07F, xs[22:0]};                             // mantissa | 1.0
    assign big = m0 > SQRT2_T;                                   // both positive: bit order == value order
    assign m   = big ? {9'h07E, xs[22:0]} : m0;                  // m * 0.5 (exact)
    assign ei  = 10'(xs[30:23]) - 10'sd127 - (sub ? 10'sd24 : 10'sd0) + (big ? 10'sd1 : 10'sd0);
    int28_to_fp32 u1 (.v(28'(ei)), .y(ef));
    fp32_add u2 (.a(m), .b(NEG_ONE), .y(num));
    fp32_add u3 (.a(m), .b(ONE), .y(den));
    fp32_div u4 (.a(num), .b(den), .y(s));
    fp32_mul u5 (.a(s), .b(s), .y(s2));
    for (genvar k = 0; k < 4; k++) begin : g_horner          // p = p * s2 + LC[k+1], p0 = LC[0]
        fp32_mul hm (.a(k == 0 ? LC[0] : pa[k == 0 ? 0 : k - 1]), .b(s2), .y(pm[k]));
        fp32_add ha (.a(pm[k]), .b(LC[k + 1]), .y(pa[k]));
    end
    fp32_mul u6 (.a(TWO), .b(s), .y(s2s));
    fp32_mul u7 (.a(s2s), .b(pa[3]), .y(lm));
    fp32_mul u8 (.a(ef), .b(LN2_HI), .y(ehi));
    fp32_mul u9 (.a(ef), .b(LN2_LO), .y(elo));
    fp32_add u10 (.a(lm), .b(elo), .y(inner));
    fp32_add u11 (.a(ehi), .b(inner), .y(yv));
    always_comb begin
        y = yv;
        if (x[30:0] == 0) y = 32'hFF800000;
        else if (x[31] || (x[30:23] == 8'hFF && x[22:0] != 0)) y = 32'h7FC00000;
        else if (x[30:23] == 8'hFF) y = 32'h7F800000;
    end
endmodule

// softplus(x) = log(1 + exp(x)); x > 20 -> x, x < -15 -> exp(x) (smath.softplus).
module smath_softplus (
    input  logic [31:0] x,
    output logic [31:0] y
);
    `include "smath_consts.svh"
    logic [31:0] ex, op1, lg;
    logic        nan;
    smath_exp ue (.x(x), .y(ex));
    fp32_add  ua (.a(32'h3F800000), .b(ex), .y(op1));
    smath_log ul (.x(op1), .y(lg));
    assign nan = x[30:23] == 8'hFF && x[22:0] != 0;
    always_comb
        if (!nan && !x[31] && x[30:0] > SP_HI[30:0]) y = x;
        else if (!nan && x[31] && x[30:0] > SP_LO[30:0]) y = ex;
        else y = lg;
endmodule
