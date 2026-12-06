// A16 activation quantiser for one 32-element block, bit-exact with formats.quant_a16 (spec 3, v1):
//   amax = max |x_i|;  d = amax / 32767;  inv = 32767 / amax (0 if amax == 0);
//   q_i = clamp(round_half_away(x_i * inv), -32767, 32767)
// |x| ordering is an unsigned compare of bits [30:0] (inputs are finite activations).
module a16_quant (
    input  logic [1023:0] x,          // 32 x fp32
    output logic [511:0]  q,          // 32 x int16
    output logic [31:0]   d           // block scale, fp32
);
    localparam logic [31:0] K = 32'h46FFFE00;   // 32767.0f
    logic [31:0] amax, inv, inv_q, xi;
    logic [31:0] p [32];
    fp32_div dd (.a(amax), .b(K), .y(d));
    fp32_div di (.a(K), .b(amax), .y(inv));
    assign inv_q = amax[30:0] == 0 ? 32'd0 : inv;
    for (genvar i = 0; i < 32; i++) begin : g
        fp32_mul m (.a(x[32*i +: 32]), .b(inv_q), .y(p[i]));
    end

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

    always_comb begin
        amax = '0;
        for (int i = 0; i < 32; i++) begin
            xi = x[32*i +: 32];
            if (xi[30:0] > amax[30:0]) amax = {1'b0, xi[30:0]};
        end
        for (int i = 0; i < 32; i++) q[16*i +: 16] = rha16(p[i]);
    end
endmodule
