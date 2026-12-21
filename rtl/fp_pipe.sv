// v3 pipelined floating point. Every result is bit-identical to the combinational units (fp32.sv, fp32_div.sv,
// fp32_sqrt.sv, fp_conv.sv), only later; latencies are in fp_lat.svh.
//   fadd / fmul: the combinational operator followed by plain registers (no reset, no enable) that synthesis retiming
//                (synth_design -retiming) moves into the logic.
//   fdiv / fsqrt: radix-2 digit recurrence, 2 bits per stage, giving the same quotient/root and sticky bit as the
//                integer divide / square root of the originals.

module dly #(parameter int W = 32, parameter int L = 1) (
    input  logic         clk,
    input  logic [W-1:0] d,
    output logic [W-1:0] q
);
    if (L <= 0) begin : g_wire
        assign q = d;
    end else begin : g_reg
        logic [W-1:0] r [L];
        always_ff @(posedge clk) begin
            r[0] <= d;
            for (int i = 1; i < L; i++) r[i] <= r[i - 1];
        end
        assign q = r[L - 1];
    end
endmodule

module fadd (input logic clk, input logic [31:0] a, b, output logic [31:0] y);
    `include "fp_lat.svh"
    logic [31:0] c;
    fp32_add u (.a, .b, .y(c));
    dly #(32, LA) d (.clk, .d(c), .q(y));
endmodule

module fmul (input logic clk, input logic [31:0] a, b, output logic [31:0] y);
    `include "fp_lat.svh"
    logic [31:0] c;
    fp32_mul u (.a, .b, .y(c));
    dly #(32, LM) d (.clk, .d(c), .q(y));
endmodule

// a / b, as fp32_div: q = floor(na * 2^26 / nb) with a sticky remainder, then fp32_round.
module fdiv (input logic clk, input logic [31:0] a, b, output logic [31:0] y);
    localparam int G = 2, NS = 14;                      // 27 quotient bits (26..0), G per stage
    logic        s_q [NS + 1], sp_q [NS + 1];
    logic [31:0] spy_q [NS + 1];
    logic signed [11:0] e_q [NS + 1];
    logic [23:0] nb_q [NS + 1];
    logic [24:0] r_q [NS + 1];
    logic [26:0] q_q [NS + 1];

    // ---- unpack and normalise (combinational part of fp32_div)
    logic [7:0]  ea, eb;
    logic [23:0] ma, mb, na, nb;
    logic [4:0]  pa, pb;
    logic        a_nan, b_nan, a_inf, b_inf, a_zero, b_zero, s, nan, inf, zero;
    logic signed [11:0] e;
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
        e = 12'(ea == 0 ? 8'd1 : ea) - 12'(eb == 0 ? 8'd1 : eb) + 12'sd127 - (12'sd23 - 12'(pa)) + (12'sd23 - 12'(pb));
        nan  = a_nan || b_nan || (a_inf && b_inf) || (a_zero && b_zero);
        inf  = a_inf || b_zero;
        zero = a_zero || b_inf;
    end
    always_ff @(posedge clk) begin
        s_q[0] <= s; e_q[0] <= e; nb_q[0] <= nb; r_q[0] <= {1'b0, na}; q_q[0] <= '0;
        sp_q[0]  <= nan || inf || zero;
        spy_q[0] <= nan ? 32'h7FC00000 : inf ? {s, 8'hFF, 23'd0} : {s, 31'd0};
    end

    // ---- quotient bits: if r >= nb { q_i = 1; r -= nb } then r <<= 1 (no shift after bit 0: r is the remainder)
    for (genvar k = 0; k < NS; k++) begin : g_it
        logic [24:0] r;
        logic [26:0] q;
        always_comb begin
            r = r_q[k]; q = q_q[k];
            for (int j = 0; j < G; j++)
                if (26 - (k * G + j) >= 0) begin
                    if (r >= {1'b0, nb_q[k]}) begin q[26 - (k * G + j)] = 1'b1; r = r - {1'b0, nb_q[k]}; end
                    if (26 - (k * G + j) > 0) r = r << 1;
                end
        end
        always_ff @(posedge clk) begin
            r_q[k + 1] <= r; q_q[k + 1] <= q; nb_q[k + 1] <= nb_q[k]; e_q[k + 1] <= e_q[k]; s_q[k + 1] <= s_q[k];
            sp_q[k + 1] <= sp_q[k]; spy_q[k + 1] <= spy_q[k];
        end
    end

    // ---- normalise the quotient, round, specials
    logic [26:0] sig;
    logic signed [11:0] eo;
    logic [31:0] rr;
    fp32_round rnd (.s(s_q[NS]), .e(eo), .sig(sig), .y(rr));
    always_comb begin
        eo = e_q[NS];
        if (q_q[NS][26]) sig = q_q[NS] | 27'(r_q[NS] != 0);
        else begin sig = {q_q[NS][25:0], 1'b0} | 27'(r_q[NS] != 0); eo = e_q[NS] - 12'sd1; end
    end
    always_ff @(posedge clk) y <= sp_q[NS] ? spy_q[NS] : rr;
endmodule

// sqrt(a), as fp32_sqrt: root = isqrt(rad) by the subtractive digit recurrence (no multipliers), sticky = rem != 0.
module fsqrt (input logic clk, input logic [31:0] a, output logic [31:0] y);
    localparam int G = 2, NS = 13;                      // 26 root bits (25..0), G per stage
    logic        sp_q [NS + 1];
    logic [31:0] spy_q [NS + 1];
    logic signed [11:0] eo_q [NS + 1];
    logic [51:0] rad_q [NS + 1];
    logic [29:0] rem_q [NS + 1];
    logic [25:0] root_q [NS + 1];

    logic [23:0] m, nm;
    logic [4:0]  p;
    logic signed [11:0] e;
    always_comb begin
        m = {a[30:23] != 0, a[22:0]};
        p = 0;
        for (int i = 0; i < 24; i++) if (m[i]) p = 5'(i);
        nm = m << (23 - p);
        e = 12'((a[30:23] == 0 ? -126 : int'(a[30:23]) - 127) - (23 - int'(p)));
    end
    always_ff @(posedge clk) begin
        rad_q[0]  <= e[0] ? {nm, 28'd0} : {1'b0, nm, 27'd0};
        eo_q[0]   <= 12'((int'(e) - int'(e[0])) / 2 + 127);
        rem_q[0]  <= '0; root_q[0] <= '0;
        sp_q[0]   <= (a[30:23] == 8'hFF) || (a[30:0] == 0) || a[31];
        spy_q[0]  <= (a[30:23] == 8'hFF && a[22:0] != 0) ? 32'h7FC00000 :    // NaN
                     (a[30:0] == 0) ? a :                                     // +-0
                     a[31] ? 32'h7FC00000 : a;                                // negative -> NaN, +inf -> +inf
    end

    for (genvar k = 0; k < NS; k++) begin : g_it
        logic [29:0] rem;
        logic [25:0] root;
        always_comb begin
            rem = rem_q[k]; root = root_q[k];
            for (int j = 0; j < G; j++) begin                   // root bit i = 25 - (k*G + j)
                rem = {rem[27:0], rad_q[k][2 * (25 - (k * G + j)) +: 2]};
                if (rem >= {2'b0, root, 2'b01}) begin rem = rem - {2'b0, root, 2'b01}; root = {root[24:0], 1'b1}; end
                else root = {root[24:0], 1'b0};
            end
        end
        always_ff @(posedge clk) begin
            rem_q[k + 1] <= rem; root_q[k + 1] <= root; rad_q[k + 1] <= rad_q[k]; eo_q[k + 1] <= eo_q[k];
            sp_q[k + 1] <= sp_q[k]; spy_q[k + 1] <= spy_q[k];
        end
    end

    logic [31:0] rr;
    fp32_round rnd (.s(1'b0), .e(eo_q[NS]), .sig({root_q[NS], 1'b0} | 27'(rem_q[NS] != 0)), .y(rr));
    always_ff @(posedge clk) y <= sp_q[NS] ? spy_q[NS] : rr;
endmodule
