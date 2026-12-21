// v3 pipeline latencies (cycles from operands to registered result). Every consumer balances its paths with these.
localparam int LA    = 2;                                  // fadd: fp32_add + 2 retimed register stages
localparam int LM    = 2;                                  // fmul: fp32_mul + 2 retimed register stages
localparam int LDIV  = 16;                                 // fdiv: unpack, 14 x 2 quotient bits, round
localparam int LSQRT = 15;                                 // fsqrt: unpack, 13 x 2 root bits, round
localparam int LEXP  = 10 * LM + 10 * LA + 1;              // exp_p (smath_pipe.sv)
localparam int LTANH = LM + LEXP + 2 * LA + LDIV + 1;      // tanh_p
localparam int LLOG  = 7 * LM + 7 * LA + LDIV + 1;         // log_p
localparam int LSP   = LEXP + LA + LLOG + 1;               // softplus_p
