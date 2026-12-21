// VPU core v3 (spec 6.2, ISA v0.3): pipelined, one element per cycle, bit-exact with the reference
// (potionmaster/ref.py _vpu/_macro). Implements the ops the v0.3 programs use:
//   VADD VMUL VSCALE VMOV VBCAST VEXP VSIGMOID VTANH VSOFTPLUS VRECIP VRSQRT VSUM VMAX + VNORM VSOFTMAX VSWIGLU VGEGLU
//   VROPE VTOPK
// Timing-ready structure: the scratchpad is synchronous-read RAM (spad) and every FP operator is pipelined
// (fp_pipe.sv, smath_pipe.sv). Each phase of an instruction issues one micro-op per cycle (the scratchpad reads for
// element i); its datapath path returns the result L(path) cycles later and a write-back stage stores it and/or
// folds it into lane i mod 16. Reductions keep the reference order (lane l = i mod 16 folds its elements, zero/-inf
// padded to a multiple of 16, then a pairwise tree 16 -> 8 -> 4 -> 2 -> 1), so the fold adder can be pipelined.
// One instruction at a time: busy until its pipeline has drained. VROPE takes 3 micro-ops per pair (6 reads).
// Host port (core access while idle): reads return data the cycle after h_addr.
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
    // host / test scratchpad port (registered reads)
    input  logic        h_we,
    input  logic [17:0] h_addr,             // write address
    input  logic [17:0] h_raddr,            // read address
    input  logic [31:0] h_wdata,
    output logic [31:0] h_rdata,
    output logic [127:0] h_rdata4          // sp[h_raddr +: 4] (stream engine x loads)
);
    localparam logic [7:0] VADD = 8'h40, VMUL = 8'h41, VSCALE = 8'h42, VEXP = 8'h43, VSIGMOID = 8'h44,
                           VSUM = 8'h48, VMAX = 8'h49, VRSQRT = 8'h4A, VRECIP = 8'h4B, VMOV = 8'h4E, VBCAST = 8'h4F,
                           VNORM = 8'h50, VSOFTMAX = 8'h51, VROPE = 8'h52, VSWIGLU = 8'h53, VTANH = 8'h45,
                           VGEGLU = 8'h54, VTOPK = 8'h4C, VSOFTPLUS = 8'h46;
    `include "smath_consts.svh"
    `include "fp_lat.svh"
    localparam logic [31:0] ONE = 32'h3F800000, ZERO = 32'h00000000, NINF = 32'hFF800000, HALF = 32'h3F000000;

    // ---------------- datapath paths and their latencies (scratchpad data -> result)
    typedef enum logic [4:0] {P_ADD, P_MUL, P_MOV, P_SQ, P_SMX, P_SME, P_SCL, P_NOUT, P_EXP, P_SIG, P_SWI, P_RCP,
                              P_RCPSC, P_RSQ, P_NPOST, P_TANH, P_GEG, P_SP, P_ROPE} path_t;
    localparam int L_SIG = LEXP + LA + LDIV;                    // exp(-x) -> 1 + . -> 1 / .
    localparam int T_G5  = 4 * LM + LA;                         // GELU tanh argument
    localparam int T_G8  = T_G5 + LTANH + LA;                   // tanh(.) + 1
    localparam int L_GEG = T_G8 + 3 * LM;
    localparam int LMAX  = LSP > L_GEG ? LSP : L_GEG;
    function automatic int plat(input path_t p);
        case (p)
            P_ADD: return LA;
            P_MUL, P_SQ, P_SMX, P_SCL: return LM;
            P_SME: return LM + LA + LEXP;
            P_NOUT: return 2 * LM;
            P_EXP: return LEXP;
            P_SIG: return L_SIG;
            P_SWI: return L_SIG + 2 * LM;
            P_RCP, P_RCPSC: return LDIV;
            P_RSQ: return LSQRT + LDIV;
            P_NPOST: return LM + LA + LSQRT + LDIV;
            P_TANH: return LTANH;
            P_GEG: return L_GEG;
            P_SP: return LSP;
            P_ROPE: return LM + LA;
            default: return 0;                                  // P_MOV
        endcase
    endfunction

    // ---------------- scratchpad
    logic [17:0]  ra, rb, wa;
    logic         we;
    logic [31:0]  wd, qb;
    logic [127:0] qa;
    spad #(.SPW(SPW)) sp (.clk, .ra, .qa, .rb, .qb, .we, .wa, .wd);
    assign h_rdata  = qa[31:0];
    assign h_rdata4 = qa;

    // ---------------- sequencer state
    typedef enum logic [3:0] {S_IDLE, S_ISSUE, S_DRAIN, S_NEXT, S_TREE, S_TWAIT, S_TDONE, S_WR1, S_WR2} st_t;
    typedef enum logic [3:0] {PH_ELEM, PH_RED, PH_NOUT, PH_SME, PH_SCL, PH_ROPE, PH_TOPK, PH_NPOST, PH_RCPSC} ph_t;
    st_t   st;
    ph_t   ph;
    path_t path;
    logic [17:0] i, cnt, n_, h, m16, stride, rbase, wbase, a_, b_, c_, par_;
    logic [15:0] r, rows_;
    logic [7:0]  op_, fl_;
    logic [1:0]  rp;                                  // VROPE micro-op of the pair
    logic [7:0]  drain;
    logic [2:0]  lvl;
    logic [3:0]  tj;
    logic [31:0] acc [16];
    logic [31:0] sc, sneg;                            // per-row scalars: VNORM scale / 1/sum, softmax -max
    logic        is_max;
    logic [1023:0] taken;
    logic [31:0] tk_best, tk_idx_f;
    logic [17:0] tk_idx;
    logic        tk_have;
    int          lat;
    assign lat  = plat(path);
    assign busy = st != S_IDLE;
    int28_to_fp32 tkc (.v(28'(tk_idx)), .y(tk_idx_f));

    // ---------------- issue: scratchpad addresses and the micro-op's write-back control
    logic        iv, iwe, ifold, ipad;
    logic [17:0] iwa;
    always_comb begin
        iv = 0; iwe = 0; ifold = 0; ipad = 0; iwa = 0;
        ra = h_raddr; rb = h_raddr;
        if (st == S_ISSUE) begin
            iv = 1;
            case (ph)
                PH_ELEM:  begin ra = (op_ == VBCAST) ? b_ : b_ + i; rb = (op_ == VSCALE) ? c_ : c_ + i; iwe = 1; iwa = a_ + i; end
                PH_RED:   begin ra = rbase + i; rb = c_; ifold = 1; ipad = i >= n_; end
                PH_SME:   begin ra = rbase + i; rb = c_; iwe = 1; iwa = wbase + i; ifold = 1; end
                PH_SCL:   begin ra = wbase + i; iwe = 1; iwa = wbase + i; end
                PH_NOUT:  begin ra = rbase + i; rb = c_ + i; iwe = 1; iwa = wbase + i; end
                PH_NPOST: begin ra = par_; rb = par_ + 18'd1; end
                PH_ROPE:  case (rp)
                              2'd0:    begin ra = rbase + i; rb = rbase + i + h; end         // x_i, x_{i+h}
                              2'd1:    begin ra = b_ + i;    rb = b_ + n_ + i; end           // cos_i, sin_i
                              default: begin ra = b_ + i + h; rb = b_ + n_ + i + h; iwe = 1; iwa = rbase + i; end
                          endcase
                PH_TOPK:  ra = b_ + i;
                default: ;
            endcase
        end
    end

    // micro-op control travels alongside the datapath; tapped at L(path)
    logic        v_sr [LMAX + 1];
    logic        we_sr [LMAX + 1], fo_sr [LMAX + 1], pd_sr [LMAX + 1];
    logic [3:0]  ln_sr [LMAX + 1];
    logic [1:0]  rp_sr [LMAX + 1];
    logic [17:0] wa_sr [LMAX + 1], ix_sr [LMAX + 1];
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) for (int k = 0; k <= LMAX; k++) v_sr[k] <= 1'b0;
        // between phases: flush, else a short phase's micro-ops reach a longer next phase's tap and fold again
        else if (st != S_ISSUE && st != S_DRAIN) for (int k = 0; k <= LMAX; k++) v_sr[k] <= 1'b0;
        else begin
            v_sr[0] <= iv;
            for (int k = 1; k <= LMAX; k++) v_sr[k] <= v_sr[k - 1];
        end
    always_ff @(posedge clk) begin
        we_sr[0] <= iwe; fo_sr[0] <= ifold; pd_sr[0] <= ipad; ln_sr[0] <= i[3:0]; rp_sr[0] <= rp; wa_sr[0] <= iwa; ix_sr[0] <= i;
        for (int k = 1; k <= LMAX; k++) begin
            we_sr[k] <= we_sr[k - 1]; fo_sr[k] <= fo_sr[k - 1]; pd_sr[k] <= pd_sr[k - 1]; ln_sr[k] <= ln_sr[k - 1];
            rp_sr[k] <= rp_sr[k - 1]; wa_sr[k] <= wa_sr[k - 1]; ix_sr[k] <= ix_sr[k - 1];
        end
    end

    // ---------------- datapath (operands A = sp[ra], B = sp[rb] arrive the cycle after issue)
    // operands are held at 0 between micro-ops: the datapath only toggles for real work (power, simulation speed)
    wire  [31:0] A = v_sr[0] ? qa[31:0] : 32'd0, B = v_sr[0] ? qb : 32'd0;
    logic [31:0] p_add, p_mul, p_sq, p_smx, p_xe, p_scl, p_nout, p_exp, p_sigd, p_t1, p_t2, p_sqrt, p_div, p_swm, p_swi;
    logic [31:0] p_tanh, p_sp, g2, g3, g4, g5, g7, g8, g9, p_geg, e_in, sq_in, dv_b, th_in;
    logic [31:0] A_m, B_m, A_3m, A_sig, B_sig, A_g8, B_g;
    dly #(32, LM)            dam (.clk, .d(A), .q(A_m));
    dly #(32, LM)            dbm (.clk, .d(B), .q(B_m));
    dly #(32, 3 * LM)        da3 (.clk, .d(A), .q(A_3m));
    dly #(32, L_SIG)         das (.clk, .d(A), .q(A_sig));
    dly #(32, L_SIG + LM)    dbs (.clk, .d(B), .q(B_sig));
    dly #(32, T_G8)          dag (.clk, .d(A), .q(A_g8));
    dly #(32, T_G8 + 2 * LM) dbg (.clk, .d(B), .q(B_g));

    fadd dp_add (.clk, .a(A), .b(B), .y(p_add));                       // VADD
    fmul dp_mul (.clk, .a(A), .b(B), .y(p_mul));                       // VMUL / VSCALE, softmax x * scale
    fmul dp_sq  (.clk, .a(A), .b(A), .y(p_sq));                        // VNORM x*x, GELU x*x
    assign p_smx = fl_[0] ? p_mul : A_m;                               // softmax score x'
    fadd dp_xe  (.clk, .a(p_smx), .b(sneg), .y(p_xe));                 // x' - max
    fmul dp_scl (.clk, .a(A), .b(sc), .y(p_scl));                      // softmax e / sum, VNORM x * s
    fmul dp_nou (.clk, .a(p_scl), .b(B_m), .y(p_nout));                // VNORM (x * s) * w
    assign e_in = (path == P_SME) ? p_xe : (path == P_SIG || path == P_SWI) ? {~A[31], A[30:0]} : A;
    exp_p dp_exp (.clk, .x(e_in), .y(p_exp));
    fadd dp_sg1 (.clk, .a(ONE), .b(p_exp), .y(p_sigd));                // 1 + exp(-x)
    fmul dp_n1  (.clk, .a(sc), .b(A), .y(p_t1));                       // VNORM post: sum * inv
    fadd dp_n2  (.clk, .a(p_t1), .b(B_m), .y(p_t2));                   //             + eps
    assign sq_in = (path == P_NPOST) ? p_t2 : A;
    fsqrt dp_sqr (.clk, .a(sq_in), .y(p_sqrt));
    assign dv_b = (path == P_RCP) ? A : (path == P_RCPSC) ? sc : (path == P_RSQ || path == P_NPOST) ? p_sqrt : p_sigd;
    fdiv dp_div (.clk, .a(ONE), .b(dv_b), .y(p_div));                  // recip / rsqrt / sigmoid / 1/sum / norm scale
    fmul dp_sw1 (.clk, .a(p_div), .b(A_sig), .y(p_swm));               // swiglu: (sigmoid(g) * g) * up
    fmul dp_sw2 (.clk, .a(p_swm), .b(B_sig), .y(p_swi));
    fmul dp_g2  (.clk, .a(p_sq), .b(A_m), .y(g2));                     // GELU (tanh form), as the reference
    fmul dp_g3  (.clk, .a(g2), .b(GELU_C), .y(g3));
    fadd dp_g4  (.clk, .a(g3), .b(A_3m), .y(g4));
    fmul dp_g5  (.clk, .a(g4), .b(GELU_S), .y(g5));
    assign th_in = (path == P_GEG) ? g5 : A;
    tanh_p dp_th (.clk, .x(th_in), .y(p_tanh));
    fadd dp_g7  (.clk, .a(p_tanh), .b(ONE), .y(g7));
    fmul dp_g8  (.clk, .a(g7), .b(A_g8), .y(g8));
    fmul dp_g9  (.clk, .a(g8), .b(HALF), .y(g9));
    fmul dp_gA  (.clk, .a(g9), .b(B_g), .y(p_geg));
    softplus_p dp_sp (.clk, .x(A), .y(p_sp));
    // VROPE pair (i, i+h): y_i = x_i*cos_i + x_{i+h}*sin_i ; y_{i+h} = x_{i+h}*cos_{i+h} + x_i*sin_{i+h}
    logic [31:0] x0r, x1r, c0r, s0r, ro_a, ro_b, ro_c, ro_d, ro_y0, ro_y1;
    always_ff @(posedge clk)
        if (v_sr[0] && rp_sr[0] == 2'd0) begin x0r <= A; x1r <= B; end
        else if (v_sr[0] && rp_sr[0] == 2'd1) begin c0r <= A; s0r <= B; end
    fmul ro1 (.clk, .a(x0r), .b(c0r), .y(ro_a));
    fmul ro2 (.clk, .a(x1r), .b(s0r), .y(ro_b));
    fadd ro3 (.clk, .a(ro_a), .b(ro_b), .y(ro_y0));
    fmul ro4 (.clk, .a(x1r), .b(A), .y(ro_c));
    fmul ro5 (.clk, .a(x0r), .b(B), .y(ro_d));
    fadd ro6 (.clk, .a(ro_c), .b(ro_d), .y(ro_y1));

    logic [31:0] presult;
    always_comb
        case (path)
            P_ADD:  presult = p_add;
            P_MUL:  presult = p_mul;
            P_SQ:   presult = p_sq;
            P_SMX:  presult = p_smx;
            P_SME, P_EXP: presult = p_exp;
            P_SCL:  presult = p_scl;
            P_NOUT: presult = p_nout;
            P_SIG, P_RCP, P_RCPSC, P_RSQ, P_NPOST: presult = p_div;
            P_SWI:  presult = p_swi;
            P_TANH: presult = p_tanh;
            P_GEG:  presult = p_geg;
            P_SP:   presult = p_sp;
            P_ROPE: presult = ro_y0;
            default: presult = A;                                       // P_MOV
        endcase

    // ---------------- write-back stage (one cycle after the tap)
    logic        wv_q, wwe_q, wfo_q, wpd_q, r2v;
    logic [3:0]  wln_q;
    logic [17:0] wwa_q, wix_q, r2a;
    logic [31:0] res_q, res2_q, r2d;
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) begin wv_q <= 0; r2v <= 0; end
        else begin
            wv_q <= v_sr[lat];
            r2v  <= wv_q && wwe_q && path == P_ROPE;                    // VROPE's second result, one cycle later
        end
    always_ff @(posedge clk) begin
        wwe_q <= we_sr[lat]; wfo_q <= fo_sr[lat]; wpd_q <= pd_sr[lat]; wln_q <= ln_sr[lat]; wwa_q <= wa_sr[lat];
        wix_q <= ix_sr[lat]; res_q <= presult; res2_q <= ro_y1;
        r2a <= wwa_q + h; r2d <= res2_q;
    end
    always_comb begin
        we = 0; wa = h_addr; wd = h_wdata;
        if (st == S_IDLE) we = h_we;
        else if (r2v) begin we = 1; wa = r2a; wd = r2d; end
        else if (wv_q && wwe_q) begin we = 1; wa = wwa_q; wd = res_q; end
        else if (st == S_WR1) begin we = 1; wa = (op_ == VTOPK) ? a_ + 18'(r) : a_; wd = (op_ == VTOPK) ? tk_best : acc[0]; end
        else if (st == S_WR2) begin we = 1; wa = a_ + 18'(rows_) + 18'(r); wd = tk_idx_f; end
    end

    // ---------------- fold unit: lane folds at write-back, tree combines from the sequencer (never both)
    function automatic logic fge(input logic [31:0] x, input logic [31:0] y);        // x >= y as floats
        if (x[30:0] == 0 && y[30:0] == 0) return 1'b1;                                // +0 == -0
        if (x[31] != y[31]) return !x[31];
        return x[31] ? (x[30:0] <= y[30:0]) : (x[30:0] >= y[30:0]);
    endfunction
    function automatic logic [31:0] fmax(input logic [31:0] x, input logic [31:0] y);  // numpy maximum(x, y)
        if ((x[30:23] == 8'hFF && x[22:0] != 0) || (y[30:23] == 8'hFF && y[22:0] != 0)) return 32'h7FC00000;
        return fge(x, y) ? x : y;                                                      // ties keep the first
    endfunction
    function automatic logic fgt_s(input logic [31:0] x, input logic [31:0] y);    // x > y as floats
        if (x[30:0] == 0 && y[30:0] == 0) return 1'b0;
        if (x[31] != y[31]) return !x[31];
        return x[31] ? (x[30:0] < y[30:0]) : (x[30:0] > y[30:0]);
    endfunction
    logic        fv, fvd;
    logic [31:0] fa, fb, fsum, fmx_d;
    logic [3:0]  fdst, fdst_d;
    always_comb begin
        fv = 0; fdst = wln_q; fa = acc[wln_q]; fb = wpd_q ? (is_max ? NINF : ZERO) : res_q;
        if (st == S_TREE) begin fv = 1; fdst = tj; fa = acc[{tj[2:0], 1'b0}]; fb = acc[{tj[2:0], 1'b1}]; end
        else if (wv_q && wfo_q) fv = 1;
    end
    fadd fo_add (.clk, .a(fa), .b(fb), .y(fsum));
    dly #(32, LA) fo_mx (.clk, .d(fmax(fa, fb)), .q(fmx_d));
    dly #(4, LA)  fo_ds (.clk, .d(fdst), .q(fdst_d));
    logic fv_sr [LA];
    always_ff @(posedge clk or negedge rst_n)
        if (!rst_n) for (int k = 0; k < LA; k++) fv_sr[k] <= 1'b0;
        else begin fv_sr[0] <= fv; for (int k = 1; k < LA; k++) fv_sr[k] <= fv_sr[k - 1]; end
    assign fvd = fv_sr[LA - 1];

    // ---------------- sequencer
    localparam int DR = LA + 6;                       // extra drain beyond L(path): write-back, fold, VROPE 2nd write
    task automatic start_phase(input ph_t p, input path_t q, input logic [17:0] count);
        ph <= p; path <= q; cnt <= count; i <= 0; rp <= 0; st <= S_ISSUE;
    endtask
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) st <= S_IDLE;
        else begin
            if (fvd) acc[fdst_d] <= is_max ? fmx_d : fsum;
            if (wv_q && (path == P_NPOST || path == P_RCPSC)) sc <= res_q;             // per-row scalar results
            if (wv_q && ph == PH_TOPK)                                                 // first strict max wins
                if (!taken[wix_q[9:0]] && (!tk_have || fgt_s(res_q, tk_best))) begin
                    tk_best <= res_q; tk_idx <= wix_q; tk_have <= 1;
                end
            case (st)
                S_IDLE: if (cmd_valid) begin
                    op_ <= op; fl_ <= flags; a_ <= a; b_ <= b; c_ <= c; n_ <= n; par_ <= par;
                    rows_ <= rows == 0 ? 16'd1 : rows; r <= 0;
                    h <= n >> 1;
                    stride <= op == VSOFTMAX ? ((n + 18'd15) & ~18'd15) : n;
                    m16 <= (n + 18'd15) & ~18'd15;
                    is_max <= op == VMAX || op == VSOFTMAX;
                    rbase <= op == VROPE ? a : b;
                    wbase <= a;
                    for (int k = 0; k < 16; k++) acc[k] <= (op == VMAX || op == VSOFTMAX) ? NINF : ZERO;
                    taken <= '0; tk_have <= 0;
                    case (op)
                        VSUM, VMAX: start_phase(PH_RED, P_MOV, (n + 18'd15) & ~18'd15);
                        VNORM:      start_phase(PH_RED, P_SQ,  (n + 18'd15) & ~18'd15);
                        VSOFTMAX:   start_phase(PH_RED, P_SMX, (n + 18'd15) & ~18'd15);
                        VROPE:      start_phase(PH_ROPE, P_ROPE, n >> 1);
                        VTOPK:      start_phase(PH_TOPK, P_MOV, n);
                        VADD:       start_phase(PH_ELEM, P_ADD, n);
                        VMUL, VSCALE: start_phase(PH_ELEM, P_MUL, n);
                        VEXP:       start_phase(PH_ELEM, P_EXP, n);
                        VSIGMOID:   start_phase(PH_ELEM, P_SIG, n);
                        VRECIP:     start_phase(PH_ELEM, P_RCP, n);
                        VRSQRT:     start_phase(PH_ELEM, P_RSQ, n);
                        VSWIGLU:    start_phase(PH_ELEM, P_SWI, n);
                        VTANH:      start_phase(PH_ELEM, P_TANH, n);
                        VSOFTPLUS:  start_phase(PH_ELEM, P_SP, n);
                        VGEGLU:     start_phase(PH_ELEM, P_GEG, n);
                        default:    start_phase(PH_ELEM, P_MOV, n);                    // VMOV, VBCAST
                    endcase
                end
                S_ISSUE: begin                                    // at least one micro-op per phase, as before
                    if (ph == PH_ROPE) begin
                        if (rp != 2'd2) rp <= rp + 2'd1;
                        else begin
                            rp <= 0; i <= i + 1;
                            if (i + 1 >= cnt) begin
                                i <= 0;
                                if (r + 1 >= rows_) begin st <= S_DRAIN; drain <= 8'(lat + DR); end
                                else begin r <= r + 1; rbase <= rbase + n_; end
                            end
                        end
                    end else begin
                        i <= i + 1;
                        if (i + 1 >= cnt) begin st <= S_DRAIN; drain <= 8'(lat + DR); end
                    end
                end
                S_DRAIN: if (drain == 0) st <= S_NEXT; else drain <= drain - 8'd1;
                S_NEXT: case (ph)
                    PH_RED, PH_SME: begin lvl <= 0; tj <= 0; st <= S_TREE; end
                    PH_NPOST: start_phase(PH_NOUT, P_NOUT, n_);
                    PH_RCPSC: start_phase(PH_SCL, P_SCL, n_);
                    PH_NOUT:                                      // next VNORM row
                        if (r + 1 >= rows_) st <= S_IDLE;
                        else begin
                            r <= r + 1; rbase <= rbase + n_; wbase <= wbase + n_;
                            for (int k = 0; k < 16; k++) acc[k] <= ZERO;
                            start_phase(PH_RED, P_SQ, m16);
                        end
                    PH_SCL:                                       // next softmax row
                        if (r + 1 >= rows_) st <= S_IDLE;
                        else begin
                            r <= r + 1; rbase <= rbase + stride; wbase <= wbase + stride; is_max <= 1;
                            for (int k = 0; k < 16; k++) acc[k] <= NINF;
                            start_phase(PH_RED, P_SMX, m16);
                        end
                    PH_TOPK: st <= S_WR1;
                    default: st <= S_IDLE;                        // ELEM, ROPE
                endcase
                S_TREE: begin                                     // level lvl: acc[j] = acc[2j] (+) acc[2j+1]
                    tj <= tj + 4'd1;
                    if (tj + 4'd1 >= (4'd8 >> lvl)) begin st <= S_TWAIT; drain <= 8'(LA + 1); end
                end
                S_TWAIT: if (drain != 0) drain <= drain - 8'd1;
                         else if (lvl == 3'd3) st <= S_TDONE;
                         else begin lvl <= lvl + 3'd1; tj <= 0; st <= S_TREE; end
                S_TDONE: case (op_)
                    VNORM: begin sc <= acc[0]; start_phase(PH_NPOST, P_NPOST, 18'd1); end
                    VSOFTMAX:
                        if (is_max) begin                         // max done: exp pass (writes e, folds the sum)
                            sneg <= (acc[0][30:23] == 8'hFF && acc[0][22:0] != 0) ? 32'h7FC00000 : {~acc[0][31], acc[0][30:0]};
                            is_max <= 0;
                            for (int k = 0; k < 16; k++) acc[k] <= ZERO;
                            start_phase(PH_SME, P_SME, n_);
                        end else begin sc <= acc[0]; start_phase(PH_RCPSC, P_RCPSC, 18'd1); end
                    default: st <= S_WR1;                         // VSUM, VMAX: result to sp[a]
                endcase
                S_WR1: if (op_ == VTOPK) st <= S_WR2; else st <= S_IDLE;
                S_WR2: begin                                      // VTOPK: values at a[0:k], ids at a[k:2k]
                    taken[tk_idx[9:0]] <= 1'b1; tk_have <= 0;
                    if (r + 1 >= rows_) st <= S_IDLE;
                    else begin r <= r + 1; start_phase(PH_TOPK, P_MOV, n_); end
                end
                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
