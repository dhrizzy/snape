// A16 activation quantiser for one 32-element block, bit-exact with formats.quant_a16 (spec 3, v1):
//   amax = max |x_i|;  d = amax / 32767;  inv = 32767 / amax (0 if amax == 0);
//   q_i = clamp(round_half_away(x_i * inv), -32767, 32767)
// |x| ordering is an unsigned compare of bits [30:0] (inputs are finite activations).
// Pipelined (v3): one block per cycle in, q / d out LQ = 3 + LDIV + LM cycles later (max tree 2, divide, multiply, round).
module a16_quant (
    input  logic          clk,
    input  logic [1023:0] x,          // 32 x fp32
    output logic [511:0]  q,          // 32 x int16
    output logic [31:0]   d           // block scale, fp32
);
    `include "fp_lat.svh"
    localparam logic [31:0] K = 32'h46FFFE00;   // 32767.0f
    function automatic logic [31:0] amx(input logic [31:0] a, input logic [31:0] b);   // larger magnitude, sign cleared
        return (a[30:0] > b[30:0]) ? {1'b0, a[30:0]} : {1'b0, b[30:0]};
    endfunction
    function automatic logic signed [15:0] rha16(input logic [31:0] v);   // round half away, clamp to +-32767
        logic [7:0]  e;
        logic [47:0] m;               // |v| * 2^24 as an integer (exact for |v| < 2^24)
        logic [24:0] t;
        e = v[30:23];
        if (e < 8'd126) return 16'sd0;                                   // |v| < 0.5 (incl. zero/subnormal)
        if (e >= 8'd142) return v[31] ? -16'sd32767 : 16'sd32767;        // |v| >= 32768
        m = 48'({1'b1, v[22:0]}) << (e - 8'd126);                        // |v| * 2^24 = {1,f} * 2^(e-126)
        t = 25'((m + 48'd8388608) >> 24);                                // floor(|v| + 0.5)
        if (t > 25'd32767) t = 25'd32767;
        return v[31] ? -16'(t) : 16'(t);
    endfunction

    // max |x| as a tree (same value as the serial scan): 32 -> 4, register, 4 -> 1, register
    function automatic logic [31:0] max8(input logic [255:0] v);       // 8 consecutive fp32 words
        return amx(amx(amx(v[31:0], v[63:32]), amx(v[95:64], v[127:96])),
                   amx(amx(v[159:128], v[191:160]), amx(v[223:192], v[255:224])));
    endfunction
    logic [31:0] m4 [4], m4_q [4], amax;
    always_comb for (int g = 0; g < 4; g++) m4[g] = max8(x[256 * g +: 256]);
    always_ff @(posedge clk) begin
        for (int g = 0; g < 4; g++) m4_q[g] <= m4[g];
        amax <= amx(amx(m4_q[0], m4_q[1]), amx(m4_q[2], m4_q[3]));
    end
    logic [31:0] dv, inv, amax_d, inv_q;
    logic [1023:0] xd;
    fdiv dd (.clk, .a(amax), .b(K), .y(dv));
    fdiv di (.clk, .a(K), .b(amax), .y(inv));
    dly #(32, LDIV)       dam (.clk, .d(amax), .q(amax_d));
    dly #(1024, 2 + LDIV) dx  (.clk, .d(x), .q(xd));
    assign inv_q = amax_d[30:0] == 0 ? 32'd0 : inv;
    logic [31:0] p [32];
    for (genvar i = 0; i < 32; i++) begin : g
        fmul m (.clk, .a(xd[32*i +: 32]), .b(inv_q), .y(p[i]));
    end
    logic [31:0] d_pre;
    dly #(32, LM) ddv (.clk, .d(dv), .q(d_pre));
    always_ff @(posedge clk) begin
        for (int i = 0; i < 32; i++) q[16*i +: 16] <= rha16(p[i]);
        d <= d_pre;
    end
endmodule
