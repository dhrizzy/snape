// Test harness: the v3 pipelined units side by side on one input stream (a, b), latencies exported for the test.
module fp_pipe_top (
    input  logic        clk,
    input  logic [31:0] a, b,
    output logic [31:0] y_div, y_sqrt, y_exp, y_tanh, y_log, y_sp,
    output logic [7:0]  l_div, l_sqrt, l_exp, l_tanh, l_log, l_sp
);
    `include "fp_lat.svh"
    assign {l_div, l_sqrt, l_exp, l_tanh, l_log, l_sp} = {8'(LDIV), 8'(LSQRT), 8'(LEXP), 8'(LTANH), 8'(LLOG), 8'(LSP)};
    fdiv       u0 (.clk, .a, .b, .y(y_div));
    fsqrt      u1 (.clk, .a, .y(y_sqrt));
    exp_p      u2 (.clk, .x(a), .y(y_exp));
    tanh_p     u3 (.clk, .x(a), .y(y_tanh));
    log_p      u4 (.clk, .x(a), .y(y_log));
    softplus_p u5 (.clk, .x(a), .y(y_sp));
endmodule
