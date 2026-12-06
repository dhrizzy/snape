// IEEE-754 binary32 divide, round-to-nearest-even, subnormals, bit-exact with numpy float32 (canonical qNaN).
// Combinational (integer divide of normalised significands); a pipelined/iterative divider replaces it for timing.
module fp32_div (
    input  logic [31:0] a,
    input  logic [31:0] b,
    output logic [31:0] y
);
    logic        s;
    logic [7:0]  ea, eb;
    logic [23:0] ma, mb;
    logic [4:0]  pa, pb;
    logic [23:0] na, nb;                 // significands normalised so bit 23 is set
    logic [49:0] num;
    logic [26:0] q;                      // quotient: 26 or 27 significant bits
    logic        rem_nz;
    logic signed [11:0] e;
    logic [26:0] sig;
    logic [31:0] r;
    logic        a_nan, b_nan, a_inf, b_inf, a_zero, b_zero;

    fp32_round rnd (.s(s), .e(e), .sig(sig), .y(r));

    always_comb begin
        s  = a[31] ^ b[31];
        ea = a[30:23];  eb = b[30:23];
        ma = {ea != 0, a[22:0]};
        mb = {eb != 0, b[22:0]};
        a_nan = ea == 8'hFF && a[22:0] != 0;  b_nan = eb == 8'hFF && b[22:0] != 0;
        a_inf = ea == 8'hFF && a[22:0] == 0;  b_inf = eb == 8'hFF && b[22:0] == 0;
        a_zero = a[30:0] == 0;                b_zero = b[30:0] == 0;
        pa = 0; pb = 0;
        for (int i = 0; i < 24; i++) begin
            if (ma[i]) pa = 5'(i);
            if (mb[i]) pb = 5'(i);
        end
        na = ma << (23 - pa);
        nb = mb << (23 - pb);
        // na/nb in (0.5, 2): quotient (na << 26) / nb has its msb at bit 26 (ratio >= 1) or 25
        num = {na, 26'd0};
        q = 27'(num / {26'd0, nb});
        rem_nz = (num % {26'd0, nb}) != 0;
        // value = (na/nb) * 2^((ea'-127-(23-pa)) - (eb'-127-(23-pb)) ) with ea' = max(ea, 1)
        e = 12'(ea == 0 ? 8'd1 : ea) - 12'(eb == 0 ? 8'd1 : eb) + 12'sd127 - (12'sd23 - 12'(pa)) + (12'sd23 - 12'(pb));
        if (q[26]) sig = q | 27'(rem_nz);            // msb at 26: e as computed
        else begin
            sig = {q[25:0], 1'b0} | 27'(rem_nz);     // msb at 25: shift up, one exponent lower
            e = e - 12'sd1;
        end
        if (a_nan || b_nan || (a_inf && b_inf) || (a_zero && b_zero)) y = 32'h7FC00000;
        else if (a_inf || b_zero) y = {s, 8'hFF, 23'd0};
        else if (a_zero || b_inf) y = {s, 31'd0};
        else y = r;
    end
endmodule
