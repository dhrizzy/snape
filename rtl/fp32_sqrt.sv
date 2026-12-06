// IEEE-754 binary32 square root, round-to-nearest-even, subnormal inputs, bit-exact with numpy float32.
// sqrt(-0) = -0, sqrt(+inf) = +inf, negative or NaN -> canonical qNaN. Combinational integer square root.
module fp32_sqrt (
    input  logic [31:0] a,
    output logic [31:0] y
);
    logic [23:0] m;
    logic [4:0]  p;
    logic [23:0] nm;                     // significand normalised so bit 23 is set
    logic signed [11:0] e;               // unbiased exponent of nm * 2^-23
    logic [51:0] rad;                    // radicand: nm << (27 or 28) so the root has 26 significant bits
    logic [25:0] root;
    logic [51:0] rem;
    logic [26:0] sig;
    logic signed [11:0] eo;
    logic [31:0] r;

    fp32_round rnd (.s(1'b0), .e(eo), .sig(sig), .y(r));

    always_comb begin
        m = {a[30:23] != 0, a[22:0]};
        p = 0;
        for (int i = 0; i < 24; i++) if (m[i]) p = 5'(i);
        nm = m << (23 - p);
        e = 12'((a[30:23] == 0 ? -126 : int'(a[30:23]) - 127) - (23 - int'(p)));   // int math: keep the sign
        // value = nm * 2^(e-23). Make the exponent even: rad = nm * 2^(28 + (e odd)), root = isqrt(rad)
        rad = e[0] ? {nm, 28'd0} : {1'b0, nm, 27'd0};
        root = 0;
        rem = 0;
        for (int i = 25; i >= 0; i--) begin                     // restoring integer square root, bit by bit
            logic [25:0] t;
            t = root | (26'd1 << i);
            if (52'(t) * 52'(t) <= rad) root = t;
        end
        rem = rad - 52'(root) * 52'(root);
        // root has its msb at bit 25 (rad in [2^50, 2^52)); value = root * 2^((e - (e odd) - 28 - 23*... )/2)
        sig = {root, 1'b0} | 27'(rem != 0);                      // hidden at 26, sticky in bit 0
        eo = 12'((int'(e) - int'(e[0])) / 2 + 127);              // e - (e odd) is even: exact halving
        if (a[30:23] == 8'hFF && a[22:0] != 0) y = 32'h7FC00000; // NaN
        else if (a[30:0] == 0)                 y = a;            // +-0
        else if (a[31])                        y = 32'h7FC00000; // negative
        else if (a[30:23] == 8'hFF)            y = a;            // +inf
        else                                   y = r;
    end
endmodule
