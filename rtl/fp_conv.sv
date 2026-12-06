// Format converters for the GEMV lane, bit-exact with numpy:
//   fp16_to_fp32: exact widening (fp16 subnormals become fp32 normals), Inf/NaN kept.
//   int28_to_fp32: signed block sum -> float32 with round-to-nearest-even (W8 x A16 sums exceed 2^24).

module fp16_to_fp32 (
    input  logic [15:0] h,
    output logic [31:0] y
);
    logic [4:0]  p;
    logic [9:0]  f;
    logic [23:0] fs;                    // f shifted so its leading one lands on bit 23 (dropped: hidden bit)
    always_comb begin
        f = h[9:0];
        p = 0;
        for (int i = 0; i < 10; i++) if (f[i]) p = 5'(i);
        fs = {14'd0, f} << (23 - p);
        if (h[14:10] == 5'h1F)      y = {h[15], 8'hFF, f, 13'd0};                  // Inf / NaN
        else if (h[14:10] != 0)     y = {h[15], 8'(h[14:10]) + 8'd112, f, 13'd0};   // normal: rebias 15 -> 127
        else if (f == 0)            y = {h[15], 31'd0};                             // zero
        else                        y = {h[15], 8'(p) + 8'd103, fs[22:0]};          // subnormal: f * 2^-24
    end
endmodule

module int28_to_fp32 (
    input  logic signed [27:0] v,
    output logic        [31:0] y
);
    logic        s;
    logic [26:0] m;
    logic [4:0]  p;
    logic [26:0] sig;
    logic signed [11:0] e;
    logic [31:0] r;
    fp32_round rnd (.s(s), .e(e), .sig(sig), .y(r));
    always_comb begin
        s = v[27];
        m = 27'(s ? -v : v);                // |v| < 2^27
        p = 0;
        for (int i = 0; i < 27; i++) if (m[i]) p = 5'(i);
        sig = m << (26 - p);                // msb at the hidden-bit position; low bits become guard/round/sticky
        e = 12'sd127 + 12'(p);
        y = (m == 0) ? 32'd0 : r;
    end
endmodule
