// VPU core (spec 6.2, ISA v0.3): micro-sequenced, one element per cycle, bit-exact with the reference
// (potionmaster/ref.py _vpu/_macro). Implements the ops the v0.3 programs use:
//   VADD VMUL VSCALE VMOV VBCAST VEXP VSIGMOID VTANH VSOFTPLUS VRECIP VRSQRT VSUM VMAX + VNORM VSOFTMAX VSWIGLU VGEGLU VROPE
// Reductions follow the reference's order exactly: lane l = i mod 16 folds its elements (zero/-inf padded to a
// multiple of 16), then a pairwise tree 16 -> 8 -> 4 -> 2 -> 1. VROPE processes pairs (i, i + n/2) so the in-place
// rotation reads before it writes. The scratchpad is internal here (SPW words) with a test/host port.
module vpu_core #(parameter int SPW = 4096) (
    input  logic        clk,
    input  logic        rst_n,
    // command (fields as decoded by the sequencer)
    input  logic        cmd_valid,
    input  logic [7:0]  op,
    input  logic [7:0]  flags,
    input  logic [17:0] a, b, c,
    input  logic [17:0] n,            // element count (imm[17:0] + R[ra])
    input  logic [15:0] rows,         // aux (macros)
    input  logic [17:0] par,          // VNORM parameter block address (imm[31:18] * 16)
    output logic        busy,
    // host / test scratchpad port
    input  logic        h_we,
    input  logic [17:0] h_addr,
    input  logic [31:0] h_wdata,
    output logic [31:0] h_rdata,
    output logic [127:0] h_rdata4          // sp[h_addr +: 4] (stream engine x loads)
);
    localparam logic [7:0] VADD = 8'h40, VMUL = 8'h41, VSCALE = 8'h42, VEXP = 8'h43, VSIGMOID = 8'h44,
                           VSUM = 8'h48, VMAX = 8'h49, VRSQRT = 8'h4A, VRECIP = 8'h4B, VMOV = 8'h4E, VBCAST = 8'h4F,
                           VNORM = 8'h50, VSOFTMAX = 8'h51, VROPE = 8'h52, VSWIGLU = 8'h53, VTANH = 8'h45,
                           VGEGLU = 8'h54, VTOPK = 8'h4C, VSOFTPLUS = 8'h46;
    `include "smath_consts.svh"
    localparam logic [31:0] ONE = 32'h3F800000, ZERO = 32'h00000000, NINF = 32'hFF800000, NEG1 = 32'hBF800000;

    logic [31:0] sp [SPW];
    assign h_rdata = sp[h_addr];
    assign h_rdata4 = {sp[h_addr + 18'd3], sp[h_addr + 18'd2], sp[h_addr + 18'd1], sp[h_addr]};

    // ---- datapath: shared FP units on two operands (u, v) + composed functions
    logic [31:0] u, v, f_add, f_mul, f_exp, f_div, f_sqrt, f_rsq, f_sig, f_swi, t_e, t_a, t_m;
    fp32_add  ua (.a(u), .b(v), .y(f_add));
    fp32_mul  um (.a(u), .b(v), .y(f_mul));
    smath_exp ue (.x(u), .y(f_exp));
    fp32_div  ud (.a(ONE), .b(u), .y(f_div));                         // recip(u)
    fp32_sqrt uq (.a(u), .y(f_sqrt));
    fp32_div  ur (.a(ONE), .b(f_sqrt), .y(f_rsq));                    // rsqrt = 1 / sqrt(u), two roundings
    smath_exp us (.x({~u[31], u[30:0]}), .y(t_e));                    // sigmoid(u) = 1 / (1 + exp(-u))
    fp32_add  us2 (.a(ONE), .b(t_e), .y(t_a));
    fp32_div  us3 (.a(ONE), .b(t_a), .y(f_sig));
    fp32_mul  uw (.a(f_sig), .b(u), .y(t_m));                         // swiglu: (sigmoid(g) * g) * up
    fp32_mul  uw2 (.a(t_m), .b(v), .y(f_swi));
    logic [31:0] f_tanh, g1, g2, g3, g4, g5, g6, g7, g8, g9, f_geg;
    smath_tanh ut (.x(u), .y(f_tanh));
    logic [31:0] f_sp;
    smath_softplus usp (.x(u), .y(f_sp));
    // gelu_tanh(g) * up, in the reference order: ((tanh((g*g*g*C + g) * S) + 1) * g) * 0.5 * up
    fp32_mul ug1 (.a(u),  .b(u), .y(g1));
    fp32_mul ug2 (.a(g1), .b(u), .y(g2));
    fp32_mul ug3 (.a(g2), .b(GELU_C), .y(g3));
    fp32_add ug4 (.a(g3), .b(u), .y(g4));
    fp32_mul ug5 (.a(g4), .b(GELU_S), .y(g5));
    smath_tanh ug6 (.x(g5), .y(g6));
    fp32_add ug7 (.a(g6), .b(ONE), .y(g7));
    fp32_mul ug8 (.a(g7), .b(u), .y(g8));
    fp32_mul ug9 (.a(g8), .b(32'h3F000000), .y(g9));
    fp32_mul ugA (.a(g9), .b(v), .y(f_geg));

    // ---- VTOPK: k selection passes; each takes the first strict maximum among untaken (ties -> lower index)
    logic [1023:0] taken;
    logic [31:0]   tk_best;
    logic [17:0]   tk_idx;
    logic          tk_have;
    logic [31:0]   tk_idx_f;
    int28_to_fp32  tkc (.v(28'(tk_idx)), .y(tk_idx_f));
    function automatic logic fgt_s(input logic [31:0] x, input logic [31:0] y);    // x > y as floats
        if (x[30:0] == 0 && y[30:0] == 0) return 1'b0;
        if (x[31] != y[31]) return !x[31];
        return x[31] ? (x[30:0] < y[30:0]) : (x[30:0] > y[30:0]);
    endfunction

    // ---- sequencer state
    typedef enum logic [3:0] {IDLE, ELEM, RED, TREE, N_POST, N_OUT, SM_EXP, SM_SUM, SM_RCP, SM_SCL, ROPE, TK_SCAN, TK_WR} st_t;
    st_t st;
    logic [17:0] i, m16, rbase, n_, h;                 // element index, padded length, row base, count, half
    logic [15:0] r, rows_;
    logic [7:0]  op_, fl_;
    logic [17:0] a_, b_, c_, par_;
    logic [31:0] acc [16];
    logic [3:0]  lvl;
    logic [31:0] sc, smax;                             // per-row scalars
    logic        is_max;
    logic [17:0] stride;

    assign busy = st != IDLE;

    // operand selection per state
    logic [31:0] xin, red_in;
    always_comb begin
        u = ZERO; v = ZERO;
        xin = (i < n_) ? sp[rbase + i] : (is_max ? NINF : ZERO);   // reduction input incl. padding
        red_in = xin;
        case (st)
            ELEM: begin
                u = sp[b_ + i];
                v = (op_ == VSCALE) ? sp[c_] : sp[c_ + i];
                if (op_ == VSWIGLU || op_ == VGEGLU) v = sp[c_ + i];
            end
            RED: begin                                     // lane fold: sum -> acc + x (VNORM: x*x first)
                if (op_ == VNORM) begin u = xin; v = xin; end
                else if (op_ == VSOFTMAX && fl_[0] && i < n_) begin u = xin; v = sp[c_]; end   // scaled score
            end
            default: ;
        endcase
    end

    // second-level helpers (kept separate to avoid combinational loops through u/v)
    logic [31:0] p_in, p_add, p_max_sel, t1, t2, t3, t4, nrm_s, nrm_y1, nrm_y, sm_x, sm_e, sm_neg, sm_xe;
    logic [31:0] tr_a, tr_b, tr_add;
    fp32_add  pa (.a(acc[i[3:0]]), .b(p_in), .y(p_add));
    fp32_add  ta (.a(tr_a), .b(tr_b), .y(tr_add));
    // VNORM post: s = 1/sqrt(sum*inv + eps)
    fp32_mul  n1 (.a(sc), .b(sp[par_]), .y(t1));
    fp32_add  n2 (.a(t1), .b(sp[par_ + 1]), .y(t2));
    fp32_sqrt n3 (.a(t2), .y(t3));
    fp32_div  n4 (.a(ONE), .b(t3), .y(nrm_s));
    fp32_mul  n5 (.a(sp[rbase + i]), .b(sc), .y(nrm_y1));             // (x * s) * w
    fp32_mul  n6 (.a(nrm_y1), .b(sp[c_ + i]), .y(nrm_y));
    // VSOFTMAX: x' = x*scale (if flag); e = exp(x' + max*(-1)); y = e * (1/sum)
    fp32_mul  s1 (.a(sp[rbase + i]), .b(sp[c_]), .y(sm_x));
    fp32_mul  s2 (.a(smax), .b(NEG1), .y(sm_neg));
    fp32_add  s3 (.a(fl_[0] ? sm_x : sp[rbase + i]), .b(sm_neg), .y(sm_xe));
    smath_exp s4 (.x(sm_xe), .y(sm_e));
    logic [31:0] sm_y, sm_r;
    fp32_mul  s5 (.a(sp[a_ + r * stride + i]), .b(sc), .y(sm_y));
    fp32_div  s6 (.a(ONE), .b(sc), .y(sm_r));                          // 1 / sum, once per row
    // VROPE pair (i, i+h): y_i = x_i*cos_i + x_{i+h}*sin_i ; y_{i+h} = x_{i+h}*cos_{i+h} + x_i*sin_{i+h}
    logic [31:0] ro_a, ro_b, ro_c, ro_d, ro_y0, ro_y1, xi0, xi1;
    assign xi0 = sp[rbase + i];
    assign xi1 = sp[rbase + i + h];
    fp32_mul r1 (.a(xi0), .b(sp[b_ + i]), .y(ro_a));
    fp32_mul r2 (.a(xi1), .b(sp[b_ + n_ + i]), .y(ro_b));
    fp32_add r3 (.a(ro_a), .b(ro_b), .y(ro_y0));
    fp32_mul r4 (.a(xi1), .b(sp[b_ + i + h]), .y(ro_c));
    fp32_mul r5 (.a(xi0), .b(sp[b_ + n_ + i + h]), .y(ro_d));
    fp32_add r6 (.a(ro_c), .b(ro_d), .y(ro_y1));

    always_comb begin
        p_in = red_in;
        if (op_ == VNORM && st == RED) p_in = (i < n_) ? f_mul : ZERO;          // x*x, padding +0
        if (op_ == VSOFTMAX && st == RED) p_in = (i < n_) ? (fl_[0] ? f_mul : xin) : NINF;
        if (op_ == VSOFTMAX && st == SM_SUM) p_in = (i < n_) ? sp[a_ + r * stride + i] : ZERO;
        tr_a = acc[(i << 1)];
        tr_b = acc[(i << 1) + 1];
    end
    function automatic logic fge(input logic [31:0] x, input logic [31:0] y);        // x >= y as floats
        if (x[30:0] == 0 && y[30:0] == 0) return 1'b1;                                // +0 == -0
        if (x[31] != y[31]) return !x[31];
        return x[31] ? (x[30:0] <= y[30:0]) : (x[30:0] >= y[30:0]);
    endfunction
    function automatic logic [31:0] fmax(input logic [31:0] x, input logic [31:0] y);  // numpy maximum(x, y)
        if ((x[30:23] == 8'hFF && x[22:0] != 0) || (y[30:23] == 8'hFF && y[22:0] != 0)) return 32'h7FC00000;
        return fge(x, y) ? x : y;                                                      // ties keep the first
    endfunction

    always_ff @(posedge clk) begin
        if (h_we) sp[h_addr] <= h_wdata;
        if (!rst_n) st <= IDLE;
        else case (st)
            IDLE: if (cmd_valid) begin
                op_ <= op; fl_ <= flags; a_ <= a; b_ <= b; c_ <= c; n_ <= n; par_ <= par;
                rows_ <= rows == 0 ? 16'd1 : rows; r <= 0; i <= 0;
                h <= n >> 1;
                stride <= op == VSOFTMAX ? ((n + 18'd15) & ~18'd15) : n;
                m16 <= (n + 18'd15) & ~18'd15;
                is_max <= op == VMAX || op == VSOFTMAX;
                rbase <= op == VROPE ? a : b;
                for (int k = 0; k < 16; k++) acc[k] <= (op == VMAX || op == VSOFTMAX) ? NINF : ZERO;
                case (op)
                    VSUM, VMAX, VNORM: st <= RED;
                    VSOFTMAX: st <= RED;
                    VROPE: st <= ROPE;
                    VTOPK: begin st <= TK_SCAN; taken <= '0; tk_have <= 0; end
                    VBCAST: begin st <= ELEM; sc <= sp[b]; end
                    default: st <= ELEM;
                endcase
            end
            ELEM: begin
                case (op_)
                    VADD: sp[a_ + i] <= f_add;
                    VMUL, VSCALE: sp[a_ + i] <= f_mul;
                    VEXP: sp[a_ + i] <= f_exp;
                    VSIGMOID: sp[a_ + i] <= f_sig;
                    VRECIP: sp[a_ + i] <= f_div;
                    VRSQRT: sp[a_ + i] <= f_rsq;
                    VMOV: sp[a_ + i] <= u;
                    VBCAST: sp[a_ + i] <= sc;
                    VSWIGLU: sp[a_ + i] <= f_swi;
                    VTANH: sp[a_ + i] <= f_tanh;
                    VSOFTPLUS: sp[a_ + i] <= f_sp;
                    VGEGLU: sp[a_ + i] <= f_geg;
                    default: ;
                endcase
                i <= i + 1;
                if (i + 1 >= n_) st <= IDLE;
            end
            RED: begin                                                       // fold one element into its lane
                acc[i[3:0]] <= is_max ? fmax(acc[i[3:0]], p_in) : p_add;
                i <= i + 1;
                if (i + 1 >= m16) begin i <= 0; lvl <= 0; st <= TREE; end
            end
            TREE: begin                                                      // 16 -> 8 -> 4 -> 2 -> 1, in place
                acc[i] <= is_max ? fmax(acc[i << 1], acc[(i << 1) + 1]) : tr_add;
                if (i + 1 >= (18'd8 >> lvl)) begin
                    i <= 0;
                    lvl <= lvl + 1;
                    if (lvl == 3) begin
                        i <= 0;
                        case (op_)
                            VSUM, VMAX: begin sp[a_] <= is_max ? fmax(acc[0], acc[1]) : tr_add; st <= IDLE; end
                            VNORM: begin sc <= tr_add; st <= N_POST; end
                            VSOFTMAX: if (is_max) begin smax <= fmax(acc[0], acc[1]); st <= SM_EXP; end
                                      else begin sc <= tr_add; st <= SM_RCP; end
                            default: st <= IDLE;
                        endcase
                    end
                end else i <= i + 1;
            end
            N_POST: begin sc <= nrm_s; st <= N_OUT; i <= 0; end
            N_OUT: begin
                sp[a_ + r * n_ + i] <= nrm_y;
                i <= i + 1;
                if (i + 1 >= n_) begin
                    i <= 0;
                    if (r + 1 >= rows_) st <= IDLE;
                    else begin
                        r <= r + 1; rbase <= b_ + (r + 1) * n_;
                        for (int k = 0; k < 16; k++) acc[k] <= ZERO;
                        st <= RED;
                    end
                end
            end
            SM_EXP: begin                                                    // e_i -> dst row
                sp[a_ + r * stride + i] <= sm_e;
                i <= i + 1;
                if (i + 1 >= n_) begin
                    i <= 0; is_max <= 0;
                    for (int k = 0; k < 16; k++) acc[k] <= ZERO;
                    st <= SM_SUM;
                end
            end
            SM_SUM: begin
                acc[i[3:0]] <= p_add;
                i <= i + 1;
                if (i + 1 >= m16) begin i <= 0; lvl <= 0; st <= TREE; end
            end
            SM_RCP: begin sc <= sm_r; i <= 0; st <= SM_SCL; end
            SM_SCL: begin                                                    // y_i = e_i * (1 / sum)
                sp[a_ + r * stride + i] <= sm_y;
                i <= i + 1;
                if (i + 1 >= n_) begin
                    i <= 0;
                    if (r + 1 >= rows_) st <= IDLE;
                    else begin
                        r <= r + 1; rbase <= b_ + (r + 1) * stride; is_max <= 1;
                        for (int k = 0; k < 16; k++) acc[k] <= NINF;
                        st <= RED;
                    end
                end
            end
            TK_SCAN: begin                                                   // scan all n for the next pick
                if (!taken[i] && (!tk_have || fgt_s(sp[b_ + i], tk_best))) begin
                    tk_best <= sp[b_ + i]; tk_idx <= i; tk_have <= 1;
                end
                i <= i + 1;
                if (i + 1 >= n_) st <= TK_WR;
            end
            TK_WR: begin                                                     // values at a[0:k], ids at a[k:2k]
                sp[a_ + 18'(r)] <= tk_best;
                sp[a_ + 18'(rows_) + 18'(r)] <= tk_idx_f;
                taken[tk_idx] <= 1'b1;
                tk_have <= 0; i <= 0;
                if (r + 1 >= rows_) st <= IDLE;
                else begin r <= r + 1; st <= TK_SCAN; end
            end
            ROPE: begin
                sp[rbase + i] <= ro_y0;
                sp[rbase + i + h] <= ro_y1;
                i <= i + 1;
                if (i + 1 >= h) begin
                    i <= 0;
                    if (r + 1 >= rows_) st <= IDLE;
                    else begin r <= r + 1; rbase <= a_ + (r + 1) * n_; end
                end
            end
            default: st <= IDLE;
        endcase
    end
endmodule
