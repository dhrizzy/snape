// Snape tanh(x), the exact op sequence of smath.tanh (spec 6.2):
//   ax = |x|;  t = 1 - 2 / (exp(2*ax) + 1);  ax < 2^-12 -> ax;  result = copysign(t, x).
// Built from the verified fp32 units and smath_exp, so it matches the reference bit for bit.
module smath_tanh (
    input  logic [31:0] x,
    output logic [31:0] y
);
    `include "smath_consts.svh"
    localparam logic [31:0] ONE = 32'h3F800000, TWO = 32'h40000000, NEG_ONE_DUMMY = 32'h0;
    logic [31:0] ax, m2, e, d, q, t;
    assign ax = {1'b0, x[30:0]};
    fp32_mul  u0 (.a(TWO), .b(ax), .y(m2));
    smath_exp u1 (.x(m2), .y(e));
    fp32_add  u2 (.a(e), .b(ONE), .y(d));
    fp32_div  u3 (.a(TWO), .b(d), .y(q));
    fp32_add  u4 (.a(ONE), .b({~q[31], q[30:0]}), .y(t));
    logic [31:0] mag;
    always_comb begin
        mag = (ax[30:0] < TANH_TINY[30:0]) ? ax : t;          // |x| < 2^-12 returns |x| (then the sign below)
        y = {x[31], mag[30:0]};                                // np.copysign(t, x)
        if (x[30:23] == 8'hFF && x[22:0] != 0) y = 32'h7FC00000;
    end
endmodule
