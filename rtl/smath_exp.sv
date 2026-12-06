// Snape exp(x), the exact op sequence of compiler/potionmaster/smath.py:exp (spec 6.2), built from the verified
// fp32_mul/fp32_add, so it is bit-identical to the reference by construction:
//   n = (x*LOG2E + MAGIC) - MAGIC;  r = (x - n*LN2_HI) - n*LN2_LO;  p = Horner(deg 6, r);
//   ni = clamp(int(n), -252, 128); a = clamp(ni, -126, 127); y = (p * 2^a) * 2^clamp(ni - a, -126, 1)
//   x > X_MAX -> +inf, x < X_MIN -> +0, NaN -> x.   Combinational; the VPU pipelines it.
module smath_exp (
    input  logic [31:0] x,
    output logic [31:0] y
);
    `include "smath_consts.svh"

    logic [31:0] t0, t1, n, h, xh, l, r;
    logic [31:0] pm [6], pa [7];
    fp32_mul u0 (.a(x),  .b(LOG2E), .y(t0));
    fp32_add u1 (.a(t0), .b(MAGIC), .y(t1));
    fp32_add u2 (.a(t1), .b(NMAGIC), .y(n));                     // nearest integer (as float)
    fp32_mul u3 (.a(n),  .b(LN2_HI), .y(h));                     // exact
    fp32_add u4 (.a(x),  .b({~h[31], h[30:0]}), .y(xh));         // x - n*LN2_HI
    fp32_mul u5 (.a(n),  .b(LN2_LO), .y(l));
    fp32_add u6 (.a(xh), .b({~l[31], l[30:0]}), .y(r));          // - n*LN2_LO
    assign pa[0] = C[0];
    for (genvar k = 0; k < 6; k++) begin : horner                // p = p*r + c
        fp32_mul m (.a(pa[k]), .b(r), .y(pm[k]));
        fp32_add a (.a(pm[k]), .b(C[k + 1]), .y(pa[k + 1]));
    end

    // n is an integer-valued float: convert exactly (|n| saturates beyond the clamp range)
    function automatic int f2i(input logic [31:0] v);
        int e, m;
        e = int'(v[30:23]);
        if (e < 127) return 0;
        if (e > 135) return v[31] ? -300 : 300;
        m = int'({1'b1, v[22:0]}) >>> (150 - e);
        return v[31] ? -m : m;
    endfunction
    function automatic logic [31:0] pow2(input int k);           // 2^k, k in [-126, 127]
        return {1'b0, 8'(k + 127), 23'd0};
    endfunction
    // x > c / x < c for finite c, as float comparisons on sign-magnitude bits
    function automatic logic fgt(input logic [31:0] a, input logic [31:0] c);
        if (a[31] != c[31]) return !a[31] && (a[30:0] != 0 || c[30:0] != 0);
        return a[31] ? (a[30:0] < c[30:0]) : (a[30:0] > c[30:0]);
    endfunction

    int ni, ai, ri;
    logic [31:0] s1, s2;
    always_comb begin
        ni = f2i(n);
        ni = ni < -252 ? -252 : (ni > 128 ? 128 : ni);
        ai = ni < -126 ? -126 : (ni > 127 ? 127 : ni);
        ri = ni - ai;
        ri = ri < -126 ? -126 : (ri > 1 ? 1 : ri);
    end
    fp32_mul u7 (.a(pa[6]), .b(pow2(ai)), .y(s1));
    fp32_mul u8 (.a(s1), .b(pow2(ri)), .y(s2));
    always_comb begin
        if (x[30:23] == 8'hFF && x[22:0] != 0) y = x;                // NaN passes through
        else if (fgt(x, X_MAX))                y = 32'h7F800000;
        else if (fgt(X_MIN, x))                y = 32'h00000000;
        else                                   y = s2;
    end
endmodule
