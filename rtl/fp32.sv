// IEEE-754 binary32 multiply and add, round-to-nearest-even, full subnormal support, bit-exact with numpy float32.
// NaN results are the canonical quiet NaN 0x7FC00000 (payloads are not propagated; the reference never relies on
// them). Combinational: the GEMV lane / VPU pipelines wrap these with registers.

// Round-to-nearest-even of a sign/exponent-field/significand triple. `sig` holds the 24-bit significand (hidden bit
// at [26]) followed by guard, round and sticky bits [2:0]. `e` is the biased exponent of `sig` when its hidden
// bit is set (normal); for e <= 0 the value is denormalised here. The rounding increment is added to {exp, frac},
// so a carry out of the fraction bumps the exponent (and 0x7F7FFFFF + 1 becomes infinity) for free.
module fp32_round (
    input  logic               s,
    input  logic signed [11:0] e,
    input  logic        [26:0] sig,
    output logic        [31:0] y
);
    logic [26:0] sh;
    logic [7:0]  ef;
    logic        sticky, up;
    logic [31:0] base;
    always_comb begin
        if (e >= 12'sd1) begin
            sh = sig;
            ef = e[7:0];
        end else begin                                   // subnormal: shift right by 1 - e, keep a sticky bit
            sh = (12'sd1 - e) > 12'sd26 ? 27'(|sig) : (sig >> (12'sd1 - e)) | 27'(|(sig << (12'sd27 - (12'sd1 - e))));
            ef = 8'd0;
        end
        sticky = sh[1] | sh[0];
        up     = sh[2] & (sticky | sh[3]);              // guard and (round|sticky or lsb odd)
        if (e >= 12'sd255)
            y = {s, 8'hFF, 23'd0};                       // overflow before rounding
        else begin
            base = {s, ef, sh[25:3]};
            y    = base + {31'd0, up};
        end
    end
endmodule

module fp32_mul (
    input  logic [31:0] a,
    input  logic [31:0] b,
    output logic [31:0] y
);
    logic        sa, sb, s;
    logic [7:0]  ea, eb;
    logic [23:0] ma, mb;
    logic [47:0] p;
    logic [5:0]  msb;
    logic signed [11:0] e;
    logic [26:0] sig;
    logic [31:0] r;
    logic        a_nan, b_nan, a_inf, b_inf, a_zero, b_zero;

    fp32_round rnd (.s(s), .e(e), .sig(sig), .y(r));

    always_comb begin
        {sa, ea} = {a[31], a[30:23]};
        {sb, eb} = {b[31], b[30:23]};
        s  = sa ^ sb;
        ma = {ea != 0, a[22:0]};
        mb = {eb != 0, b[22:0]};
        a_nan = ea == 8'hFF && a[22:0] != 0;  b_nan = eb == 8'hFF && b[22:0] != 0;
        a_inf = ea == 8'hFF && a[22:0] == 0;  b_inf = eb == 8'hFF && b[22:0] == 0;
        a_zero = ea == 0 && a[22:0] == 0;     b_zero = eb == 0 && b[22:0] == 0;
        p = ma * mb;
        msb = 0;
        for (int i = 0; i < 48; i++) if (p[i]) msb = 6'(i);
        // value = p * 2^(ea' + eb' - 300) with ea' = max(ea, 1); normalised exponent puts p's msb at the hidden bit
        e = 12'(msb) + 12'(ea == 0 ? 8'd1 : ea) + 12'(eb == 0 ? 8'd1 : eb) - 12'sd173;
        // 27-bit significand+GRS: msb at [26]; bits below the window fold into sticky
        if (msb >= 26) sig = 27'(p >> (msb - 26)) | 27'(|(p & ((48'd1 << (msb - 26)) - 48'd1)));
        else           sig = 27'(p << (26 - msb));
        if (a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero)) y = 32'h7FC00000;
        else if (a_inf || b_inf) y = {s, 8'hFF, 23'd0};
        else if (a_zero || b_zero) y = {s, 31'd0};
        else y = r;
    end
endmodule

module fp32_add (
    input  logic [31:0] a,
    input  logic [31:0] b,
    output logic [31:0] y
);
    logic        sx, sy, s, sub;
    logic [7:0]  ex, ey;
    logic [7:0]  exe, eye;              // effective exponents (subnormal -> 1)
    logic [23:0] mx, my;
    logic [7:0]  d;
    logic [27:0] fx, fy, f;              // [27] carry, [26:3] significand, [2:0] guard/round/sticky
    logic [4:0]  lz;
    logic signed [11:0] e;
    logic [26:0] sig;
    logic [31:0] r;
    logic        a_nan, b_nan, a_inf, b_inf;

    fp32_round rnd (.s(s), .e(e), .sig(sig), .y(r));

    always_comb begin
        a_nan = a[30:23] == 8'hFF && a[22:0] != 0;  b_nan = b[30:23] == 8'hFF && b[22:0] != 0;
        a_inf = a[30:23] == 8'hFF && a[22:0] == 0;  b_inf = b[30:23] == 8'hFF && b[22:0] == 0;
        // order by magnitude: x = larger |.|
        if (a[30:0] >= b[30:0]) begin
            {sx, ex, mx} = {a[31], a[30:23], a[30:23] != 0, a[22:0]};
            {sy, ey, my} = {b[31], b[30:23], b[30:23] != 0, b[22:0]};
        end else begin
            {sx, ex, mx} = {b[31], b[30:23], b[30:23] != 0, b[22:0]};
            {sy, ey, my} = {a[31], a[30:23], a[30:23] != 0, a[22:0]};
        end
        exe = ex == 0 ? 8'd1 : ex;
        eye = ey == 0 ? 8'd1 : ey;
        d   = exe - eye;
        sub = sx ^ sy;
        s   = sx;
        fx  = {1'b0, mx, 3'b000};
        fy  = {1'b0, my, 3'b000};
        if (d > 8'd26) fy = {27'd0, |my};                                    // fully shifted out: sticky only
        else fy = (fy >> d) | 28'(|(fy & ((28'd1 << d) - 28'd1)));
        f = sub ? fx - fy : fx + fy;
        e = 12'(exe);
        if (f[27]) begin                                                     // carry: shift right, keep sticky
            f = {1'b0, f[27:2], f[1] | f[0]};
            e = e + 12'sd1;
        end
        lz = 0;                                                              // cancellation: normalise left
        for (int i = 0; i < 27; i++) if (f[i]) lz = 5'(26 - i);              // (last hit = highest set bit)
        if (e - 12'(lz) < 12'sd1) begin                                      // but not below the subnormal range:
            sig = f[26:0] << (e - 12'sd1);                                   // exponent field 0, no hidden bit
            e   = 12'sd0;
        end else begin
            sig = f[26:0] << lz;
            e   = e - 12'(lz);
        end
        if (a_nan || b_nan || (a_inf && b_inf && a[31] != b[31])) y = 32'h7FC00000;
        else if (a_inf) y = a;
        else if (b_inf) y = b;
        else if (f == 0) y = {sx & sy, 31'd0};                               // exact zero: +0 unless both -0
        else if (e == 12'sd0) y = {s, 8'd0, sig[25:3]} + {31'd0, sig[2] & ((sig[1] | sig[0]) | sig[3])};
        else y = r;
    end
endmodule
