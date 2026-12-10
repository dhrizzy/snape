// Timing probes for vivado/scripts/synth_units.tcl: one combinational operator between two register stages, so the
// reported reg-to-reg delay is exactly that operator's (sets how much logic one pipeline stage can hold).
module fp_add_timing (input logic clk, input logic [31:0] a, b, output logic [31:0] y);
    logic [31:0] ra, rb, r;
    fp32_add u (.a(ra), .b(rb), .y(r));
    always_ff @(posedge clk) begin ra <= a; rb <= b; y <= r; end
endmodule

module fp_mul_timing (input logic clk, input logic [31:0] a, b, output logic [31:0] y);
    logic [31:0] ra, rb, r;
    fp32_mul u (.a(ra), .b(rb), .y(r));
    always_ff @(posedge clk) begin ra <= a; rb <= b; y <= r; end
endmodule

// v3 pipelined operators behind input registers: with synth_design -retiming the output registers move into the
// operator, so these report the per-stage delay the real pipelines get.
module fadd_probe (input logic clk, input logic [31:0] a, b, output logic [31:0] y);
    logic [31:0] ra, rb;
    always_ff @(posedge clk) begin ra <= a; rb <= b; end
    fadd u (.clk, .a(ra), .b(rb), .y(y));
endmodule

module fmul_probe (input logic clk, input logic [31:0] a, b, output logic [31:0] y);
    logic [31:0] ra, rb;
    always_ff @(posedge clk) begin ra <= a; rb <= b; end
    fmul u (.clk, .a(ra), .b(rb), .y(y));
endmodule

module fdiv_probe (input logic clk, input logic [31:0] a, b, output logic [31:0] y);
    logic [31:0] ra, rb;
    always_ff @(posedge clk) begin ra <= a; rb <= b; end
    fdiv u (.clk, .a(ra), .b(rb), .y(y));
endmodule

module exp_probe (input logic clk, input logic [31:0] a, output logic [31:0] y);
    logic [31:0] ra;
    always_ff @(posedge clk) ra <= a;
    exp_p u (.clk, .x(ra), .y(y));
endmodule
