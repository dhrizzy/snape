// snape_core: in-order, blocking sequencer for ISA v0.3 (compiler/potionmaster/isa.py). Runs one token:
// fetch 128-bit instructions at prog_base + 16*pc, decode, execute on
//   stream_engine (GEMV W4/W8; writeback plain / ACC / ARGMAX), vpu_core (owns the scratchpad),
//   kv_unit (BF16 KVSTORE / KVDOT / KVAXPY), the row unit (LOADROW FP32 / W8 / W4) and the scalar ALU.
// Units share the scratchpad through vpu_core's host port; only the executing unit drives it.
// Runs dense, MoE (W16 router, VTOPK, LDS, GEMV SCALE) and Mamba-2 hybrids (STOREROW, STSCAN). Not yet: KV8, STS.
module snape_core #(parameter int SPW = 16384) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          start,
    input  logic [39:0]   prog_base,
    input  logic [63:0]   reg3, reg4,          // REG_BASE presets: R3 weights base, R4 KV base
    input  logic [63:0]   pos, token,
    output logic          done,
    output logic [31:0]   next_token,
    input  logic [31:0]   dbg_stop,            // debug: end the token after this many instructions (0 = off)
    // blocking beat port (same-cycle response): fetch, rows, KV
    output logic          mr_valid,
    output logic [39:0]   mr_addr,
    input  logic [127:0]  mr_data,
    output logic          mw_valid,
    output logic [39:0]   mw_addr,
    output logic [127:0]  mw_data,
    // stream engine lane ports
    output logic [3:0]    m_req_valid,
    output logic [39:0]   m_req_addr [4],
    output logic [7:0]    m_req_run [4],
    input  logic [3:0]    m_req_ready,
    input  logic [3:0]    m_rsp_valid,
    input  logic [127:0]  m_rsp_data [4],
    // host access to the scratchpad (load / readback while idle)
    input  logic          h_we,
    input  logic [17:0]   h_addr,
    input  logic [31:0]   h_wdata,
    output logic [31:0]   h_rdata
);
    localparam logic [7:0] HALT = 8'h01, WAIT = 8'h02, MARK = 8'h03, LOOP = 8'h04, BNZ = 8'h05, NOP = 8'h00,
        LI = 8'h08, ADDI = 8'h09, ADD = 8'h0A, MUL = 8'h0B, SHL = 8'h0C, ANDI = 8'h0D, MINI = 8'h0E,
        GEMV = 8'h20, KVDOT = 8'h21, KVAXPY = 8'h22, KVSTORE = 8'h23, LOADROW = 8'h26, LDS = 8'h0F,
        STOREROW = 8'h27, STSCAN = 8'h28;
    localparam logic [7:0] F_ACC = 8'h01, F_ARGMAX = 8'h02, F_SCALE = 8'h10;
    `include "fp_lat.svh"

    // ---------------- registers and decode
    logic [63:0]  R [16];
    logic [31:0]  pc, icount;
    logic [127:0] ins;
    wire  [7:0]   op    = ins[127:120];
    wire  [7:0]   flags = ins[119:112];
    wire  [15:0]  aux   = ins[111:96];
    wire  [31:0]  imm   = ins[95:64];
    wire  [17:0]  fa    = ins[63:46];
    wire  [17:0]  fb    = ins[45:28];
    wire  [17:0]  fc    = ins[27:10];
    wire  [3:0]   ra    = ins[9:6];
    wire  [3:0]   rb    = ins[5:2];
    wire  [1:0]   fmt   = flags[3:2];
    wire  [63:0]  sx    = {{32{imm[31]}}, imm};
    function automatic logic [63:0] rr(input logic [3:0] k);
        return k == 0 ? 64'd0 : R[k];
    endfunction
    // direct array reads (R[0] stays 0): a function call in a continuous assign is only re-evaluated when its
    // arguments change, so rr() there went stale after R[rb] was rewritten (wrong MoE expert address)
    wire  [63:0]  Rra = R[ra], Rrb = R[rb];
    wire  [39:0]  maddr = 40'(Rrb + 64'(imm));

    // (new states go at the end: tb/test_snape_core.py groups the per-state perf counters by index)
    typedef enum logic [4:0] {IDLE, FETCH, EXEC, WAIT_SE, WAIT_VPU, WAIT_KV, ROW_D, ROW_S, ARG_WR, FIN, ROW_W,
        SC_LD, SC_DT, SC_DA, SC_ROW, SC_RD, SC_EL, SC_WR, SC_RED, RD1, GDRAIN, ROW_W2, SC_DA2, SC_ROW2, RDRAIN,
        SC_UW, SC_EW, SC_AW, SC_TW} st_t;
    st_t st;

    // ---------------- scratchpad (inside vpu_core) port mux: synchronous reads, data the cycle after s_raddr
    logic        s_we;
    logic [17:0] s_addr, s_raddr;                                // write address, read address
    logic [31:0] s_wdata, s_rdata;
    logic [127:0] s_rdata4;

    // ---------------- VPU
    logic vpu_go, vpu_busy;
    vpu_core #(.SPW(SPW)) vpu (.clk, .rst_n, .cmd_valid(vpu_go), .op, .flags, .a(fa), .b(fb), .c(fc),
        .n(18'(imm[17:0]) + 18'(Rra)), .rows(aux), .par({imm[31:18], 4'b0000}), .busy(vpu_busy),
        .h_we(s_we), .h_addr(s_addr), .h_raddr(s_raddr), .h_wdata(s_wdata), .h_rdata(s_rdata), .h_rdata4(s_rdata4));

    // ---------------- stream engine (GEMV)
    logic        se_go, se_done, se_xen, se_yv;
    logic [17:0] se_xaddr, se_yrow;
    logic [31:0] se_ydata, wb_sum;
    stream_engine se (.clk, .rst_n, .start(se_go), .w_fmt(fmt), .rows((flags & F_SCALE) ? fc : 18'(fc + 18'(Rra))),
        .cols({aux[10:0], 5'b0}), .base(maddr), .x_rd_en(se_xen), .x_rd_addr(se_xaddr), .x_rd_data(s_rdata4),
        .m_req_valid, .m_req_addr, .m_req_run, .m_req_ready, .m_rsp_valid, .m_rsp_data,
        .y_valid(se_yv), .y_row(se_yrow), .y_data(se_ydata), .done(se_done));
    logic [31:0] scale_w, wb_scaled;
    // GEMV write-back pipeline: the SCALE multiply starts with the result, the old y[row] (read that same cycle) is
    // aligned to it, then ACC / SCALE add: y = old + (W x) [* p]. LM + LA cycles from result to scratchpad.
    localparam int LWB = LM + LA;
    wire         y_in = st == WAIT_SE && se_yv && !(flags & F_ARGMAX);
    logic [31:0] y_m, old_m, wb_y;
    logic [17:0] wb_row;
    logic [LWB-1:0] wb_sr;
    fmul wm (.clk, .a(se_ydata), .b(scale_w), .y(wb_scaled));
    dly #(32, LM)     dym (.clk, .d(se_ydata), .q(y_m));
    dly #(32, LM - 1) dol (.clk, .d(s_rdata), .q(old_m));             // old y arrives one cycle after its read
    fadd wa (.clk, .a(old_m), .b((flags & F_SCALE) ? wb_scaled : y_m), .y(wb_sum));
    dly #(32, LA)     dyw (.clk, .d(y_m), .q(wb_y));
    dly #(18, LWB)    drw (.clk, .d(se_yrow), .q(wb_row));
    always_ff @(posedge clk or negedge rst_n) if (!rst_n) wb_sr <= '0; else wb_sr <= {wb_sr[LWB-2:0], y_in};
    wire         wb_v = wb_sr[LWB-1];
    logic [31:0] amax, idx_f;
    logic [17:0] aidx;
    logic        ahave;
    int28_to_fp32 ci (.v(28'(aidx)), .y(idx_f));

    // ---------------- KV unit
    logic        kv_go, kv_busy, kv_spwe, kv_rdv, kv_wrv;
    logic [17:0] kv_raddr, kv_waddr;
    logic [31:0] kv_wdata;
    logic [39:0] kv_rdaddr, kv_wraddr;
    logic [127:0] kv_wrdata;
    kv_unit kv (.clk, .rst_n, .cmd_valid(kv_go), .op, .a(fa), .b(fb), .n(fc + 18'(Rra)),
        .hd({aux[4:0], 5'b0}), .g(5'(aux[11:8]) + 5'd1), .addr(maddr), .busy(kv_busy),
        .sp_raddr(kv_raddr), .sp_rdata(s_rdata), .sp_rdata4(s_rdata4), .sp_we(kv_spwe), .sp_waddr(kv_waddr), .sp_wdata(kv_wdata),
        .rd_valid(kv_rdv), .rd_addr(kv_rdaddr), .rd_done(kv_rdv), .rd_data(mr_data),
        .wr_valid(kv_wrv), .wr_addr(kv_wraddr), .wr_data(kv_wrdata), .wr_done(kv_wrv));

    // ---------------- row unit (LOADROW): FP32 one beat per element; W8/W4 data beat then scale beat
    logic [17:0]  rn, ri;
    logic [39:0]  raddr0;
    logic [127:0] rbeat;
    logic [39:0]  r_data_addr, r_scale_addr;
    logic [7:0]   rq;
    logic [15:0]  rd16;
    logic [31:0]  rq_c, rd_c, rq_f, rd_f, rval;
    int28_to_fp32 rc1 (.v(28'($signed(rq))), .y(rq_c));
    fp16_to_fp32  rc2 (.h(rd16), .y(rd_c));
    dly #(32, 2)  drq (.clk, .d(rq_c), .q(rq_f));                    // conversions + a retimed register
    dly #(32, 2)  drd (.clk, .d(rd_c), .q(rd_f));
    fmul          rmu (.clk, .a(rq_f), .b(rd_f), .y(rval));          // W4 / W8 element = q * d, written LRV later
    localparam int LRV = 2 + LM;
    logic [LRV-1:0] rv_sr;
    logic [17:0]  rv_a;
    always_ff @(posedge clk or negedge rst_n) if (!rst_n) rv_sr <= '0; else rv_sr <= {rv_sr[LRV-2:0], st == ROW_S};
    dly #(18, LRV) dra (.clk, .d(fa + ri), .q(rv_a));
    always_comb begin
        case (fmt)
            2'd3:    r_data_addr = raddr0 + 40'(ri >> 2) * 40'd16;
            2'd1:    r_data_addr = raddr0 + 40'(ri >> 8) * 40'd272 + 40'(ri[7:4]) * 40'd16;
            default: r_data_addr = raddr0 + 40'(ri >> 8) * 40'd144 + 40'(ri[7:5]) * 40'd16;
        endcase
        r_scale_addr = fmt == 2'd1 ? raddr0 + 40'(ri >> 8) * 40'd272 + 40'd256
                                   : raddr0 + 40'(ri >> 8) * 40'd144 + 40'd128;
        rd16 = mr_data[16 * ri[7:5] +: 16];
        if (fmt == 2'd1) rq = rbeat[8 * ri[3:0] +: 8];
        else             rq = 8'({4'b0, ri[4] ? rbeat[8 * ri[3:0] + 4 +: 4] : rbeat[8 * ri[3:0] +: 4]}) - 8'd8;
    end

    // ---------------- scan unit (STSCAN, Mamba-2): per head h, state row r: u = x*dt_h; S = dA_h*S + u*B (in DDR);
    // y = 16-lane reduction of S*C (lane = col mod 16 folded in order, then a pairwise tree), as the reference.
    localparam int MAXC = 256;   // shortcut: B|C cached in a local buffer, cols <= MAXC; size it from real configs later
    logic [31:0] bc [2 * MAXC];
    logic [31:0] sc_dt, sc_da, sc_u, sc_acc [16];
    logic [7:0]  sc_h;
    logic [17:0] sc_r, sc_c, sc_k;
    logic [1:0]  sc_e;
    wire  [17:0] sc_rows = {aux[7:0], 4'b0}, sc_cols = {aux[15:8], 4'b0}, sc_ci = sc_c + 18'(sc_e);
    wire  [39:0] sc_ba = raddr0 + ((40'(sc_h) * 40'(sc_rows) + 40'(sc_r)) * 40'(sc_cols) + 40'(sc_c)) * 40'd4;
    // pipelined: an element issues per cycle in SC_EL; S' lands LM + LA later (into sbeat), S'*C is folded into lane
    // col mod 16 another LM + LA later (a lane recurs every 16 elements = 4 beats). Row end: pipelined 16 -> 1 tree.
    wire  [31:0] sc_old = rbeat[32 * sc_e +: 32], sc_b = bc[sc_ci], sc_cv = bc[sc_cols + sc_ci];
    logic [31:0] sc_xu, sc_p1, sc_p2, sc_new, sc_p3, sc_accn, sc_cvd, t8 [8], t4 [4], t2 [2], t1, sbeat_d;
    logic [127:0] sbeat;                                           // S' of the current beat, written in SC_WR
    localparam int LS1 = LM + LA, LS2 = 2 * (LM + LA);             // element issue -> S' / -> lane fold result
    logic [LS2-1:0] se_sr;                                         // element valid
    logic [1:0]  se_e1;
    logic [3:0]  se_l2;
    always_ff @(posedge clk or negedge rst_n) if (!rst_n) se_sr <= '0; else se_sr <= {se_sr[LS2-2:0], st == SC_EL};
    dly #(2, LS1) dse (.clk, .d(sc_e), .q(se_e1));
    dly #(4, LS1 + LM) dsl (.clk, .d(sc_ci[3:0]), .q(se_l2));
    fmul sm1 (.clk, .a(s_rdata), .b(sc_dt), .y(sc_xu));                  // u = x * dt
    fmul sm2 (.clk, .a(sc_da), .b(sc_old), .y(sc_p1));
    fmul sm3 (.clk, .a(sc_u), .b(sc_b), .y(sc_p2));
    fadd sa1 (.clk, .a(sc_p1), .b(sc_p2), .y(sc_new));                   // S' = dA*S + u*B
    dly #(32, LS1) dcv (.clk, .d(sc_cv), .q(sc_cvd));
    fmul sm4 (.clk, .a(sc_new), .b(sc_cvd), .y(sc_p3));
    fadd sa2 (.clk, .a(sc_acc[se_l2]), .b(sc_p3), .y(sc_accn));          // lane + S'*C
    logic [3:0]  se_l3;
    dly #(4, LA) dsl3 (.clk, .d(se_l2), .q(se_l3));
    for (genvar g = 0; g < 8; g++) begin : g_t8 fadd a (.clk, .a(sc_acc[2 * g]), .b(sc_acc[2 * g + 1]), .y(t8[g])); end
    for (genvar g = 0; g < 4; g++) begin : g_t4 fadd a (.clk, .a(t8[2 * g]), .b(t8[2 * g + 1]), .y(t4[g])); end
    for (genvar g = 0; g < 2; g++) begin : g_t2 fadd a (.clk, .a(t4[2 * g]), .b(t4[2 * g + 1]), .y(t2[g])); end
    fadd st1 (.clk, .a(t2[0]), .b(t2[1]), .y(t1));
    logic [7:0]  sc_w;                                             // scan wait counter

    // ---------------- scratchpad / memory port muxing
    logic [127:0] wbn;    // STOREROW: beat being assembled
    always_comb begin
        wbn = rbeat; wbn[32 * ri[1:0] +: 32] = s_rdata;
        s_we = 0; s_addr = h_addr; s_raddr = h_addr; s_wdata = h_wdata;
        mr_valid = 0; mr_addr = 0; mw_valid = 0; mw_addr = 0; mw_data = 0;
        case (st)
            IDLE:    s_we = h_we;
            EXEC:    s_raddr = (op == LDS) ? fa : 18'(Rra);  // LDS word / GEMV SCALE weight word (used in RD1)
            FETCH:   begin mr_valid = 1; mr_addr = prog_base + 40'(pc) * 40'd16; end
            WAIT_SE: s_raddr = se_xen ? fb + se_xaddr : fa + se_yrow;   // x loads; old y for ACC / SCALE
            WAIT_KV: begin
                s_raddr = kv_raddr; s_addr = kv_waddr; s_we = kv_spwe; s_wdata = kv_wdata;
                mr_valid = kv_rdv; mr_addr = kv_rdaddr;
                mw_valid = kv_wrv; mw_addr = kv_wraddr; mw_data = kv_wrdata;
            end
            ROW_D: begin
                mr_valid = 1; mr_addr = r_data_addr;
                if (fmt == 2'd3) begin s_we = 1; s_addr = fa + ri; s_wdata = mr_data[32 * ri[1:0] +: 32]; end
            end
            ROW_S:  begin mr_valid = 1; mr_addr = r_scale_addr; end
            ARG_WR: begin s_we = 1; s_addr = fa + ri; s_wdata = ri == 0 ? amax : idx_f; end
            // shortcut: STOREROW writes whole beats, so n must be a multiple of 4 (true for conv rows); else add byte enables
            ROW_W:  s_raddr = fb + ri;
            ROW_W2: if (ri[1:0] == 2'd3 || ri + 1 >= rn) begin mw_valid = 1; mw_addr = raddr0 + 40'(ri >> 2) * 40'd16; mw_data = wbn; end
            SC_LD:  s_raddr = fc + sc_k;
            SC_DT:  s_raddr = 18'(Rra) + 18'(sc_h);
            SC_DA:  s_raddr = 18'(Rra) + 18'(flags) + 18'(sc_h);
            SC_ROW: s_raddr = fb + 18'(sc_h) * sc_rows + sc_r;
            SC_RD:  begin mr_valid = 1; mr_addr = sc_ba; end
            SC_WR:  begin mw_valid = 1; mw_addr = sc_ba; mw_data = sbeat; end
            SC_RED: begin s_we = 1; s_addr = fa + 18'(sc_h) * sc_rows + sc_r; s_wdata = t1; end   // tree settled
            default: ;
        endcase
        if (wb_v) begin s_we = 1; s_addr = fa + wb_row; s_wdata = (flags & (F_ACC | F_SCALE)) ? wb_sum : wb_y; end
        if (rv_sr[LRV-1]) begin s_we = 1; s_addr = rv_a; s_wdata = rval; end          // LOADROW W4 / W8 element
    end
    assign h_rdata = s_rdata;

    function automatic logic [63:0] f2i(input logic [31:0] v);   // int(float32): truncate toward zero
        logic [63:0] m;
        if (v[30:23] < 8'd127) return 64'd0;
        m = v[30:23] >= 8'd150 ? 64'({1'b1, v[22:0]}) << (v[30:23] - 8'd150) : 64'({1'b1, v[22:0]}) >> (8'd150 - v[30:23]);
        return v[31] ? -m : m;
    endfunction
    function automatic logic fgt(input logic [31:0] x, input logic [31:0] y);
        if (x[30:0] == 0 && y[30:0] == 0) return 1'b0;
        if (x[31] != y[31]) return !x[31];
        return x[31] ? (x[30:0] < y[30:0]) : (x[30:0] > y[30:0]);
    endfunction
    function automatic logic feq(input logic [31:0] x, input logic [31:0] y);
        return x == y || (x[30:0] == 0 && y[30:0] == 0);
    endfunction

    // ---------------- performance counters: cycles spent in each sequencer state during the current token
    logic [31:0] perf [32];
    always_ff @(posedge clk)
        if (st == IDLE && start) for (int k = 0; k < 32; k++) perf[k] <= 0;
        else if (st != IDLE) perf[st] <= perf[st] + 1;
    logic [31:0] wbeats;       // weight beats fetched this token (bandwidth use = 16 B * beats / (64 B * GEMV cycles))
    always_ff @(posedge clk)
        if (st == IDLE && start) wbeats <= 0;
        else wbeats <= wbeats + 32'($countones(m_req_valid & m_req_ready));
    logic [31:0] xload;        // cycles the stream engine spends loading x (no weight streaming yet)
    always_ff @(posedge clk)
        if (st == IDLE && start) xload <= 0;
        else if (se.st == 2'd1) xload <= xload + 1;

    always_ff @(posedge clk) begin
        if (se_sr[LS1 - 1]) sbeat[32 * se_e1 +: 32] <= sc_new;
    end

    // ---------------- control
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= IDLE; done <= 0; vpu_go <= 0; se_go <= 0; kv_go <= 0; next_token <= 32'hFFFFFFFF;
        end else begin
            done <= 0; vpu_go <= 0; se_go <= 0; kv_go <= 0;
            if (se_sr[LS2 - 1]) sc_acc[se_l3] <= sc_accn;                 // scan lane fold lands
            case (st)
                IDLE: if (start) begin
                    for (int k = 0; k < 16; k++) R[k] <= 64'd0;
                    R[1] <= pos; R[2] <= token; R[3] <= reg3; R[4] <= reg4;
                    pc <= 0; icount <= 0; st <= FETCH;
                end
                FETCH: if (dbg_stop != 0 && icount == dbg_stop) st <= FIN;
                       else begin ins <= mr_data; pc <= pc + 1; icount <= icount + 1; st <= EXEC; end
                EXEC: begin
                    st <= FETCH;
                    case (op)
                        HALT: st <= FIN;
                        NOP, WAIT, MARK: ;
                        LI:   if (ra != 0) R[ra] <= sx;
                        ADDI: if (ra != 0) R[ra] <= rr(rb) + sx;
                        ADD:  if (ra != 0) R[ra] <= rr(rb) + rr(fc[3:0]);
                        MUL:  if (ra != 0) R[ra] <= rr(rb) * rr(fc[3:0]);
                        SHL:  if (ra != 0) R[ra] <= rr(rb) << imm[5:0];
                        ANDI: if (ra != 0) R[ra] <= rr(rb) & sx;
                        MINI: if (ra != 0) R[ra] <= (rr(rb) < sx) ? rr(rb) : sx;
                        LOOP: begin if (ra != 0) R[ra] <= rr(ra) - 1; if (rr(ra) - 1 != 0) pc <= imm; end
                        BNZ:  if (rr(ra) != 0) pc <= imm;
                        GEMV, LDS: st <= RD1;                // scratchpad word arrives next cycle
                        KVDOT, KVAXPY, KVSTORE: begin kv_go <= 1; st <= WAIT_KV; end
                        LOADROW: begin raddr0 <= maddr; rn <= fc + 18'(rr(ra)); ri <= 0; st <= ROW_D; end
                        STOREROW: begin raddr0 <= maddr; rn <= fc + 18'(rr(ra)); ri <= 0; st <= ROW_W; end
                        STSCAN: begin raddr0 <= maddr; sc_h <= 0; sc_k <= 0; st <= SC_LD; end
                        default: if (op >= 8'h40) begin vpu_go <= 1; st <= WAIT_VPU; end
                    endcase
                end
                RD1: if (op == LDS) begin if (ra != 0) R[ra] <= f2i(s_rdata); st <= FETCH; end
                     else begin se_go <= 1; ahave <= 0; scale_w <= s_rdata; st <= WAIT_SE; end
                WAIT_VPU: if (!vpu_go && !vpu_busy) st <= FETCH;
                WAIT_KV:  if (!kv_go && !kv_busy) st <= FETCH;
                WAIT_SE: begin
                    if (se_yv && (flags & F_ARGMAX))         // keep the first max: ties -> lower row
                        if (!ahave || fgt(se_ydata, amax) || (feq(se_ydata, amax) && se_yrow < aidx)) begin
                            amax <= se_ydata; aidx <= se_yrow; ahave <= 1;
                        end
                    if (se_done) st <= GDRAIN;
                end
                GDRAIN: if (wb_sr == '0) begin             // last write-back has landed
                    if (flags & F_ARGMAX) begin ri <= 0; st <= ARG_WR; end
                    else st <= FETCH;
                end
                ARG_WR: begin
                    ri <= ri + 1;
                    if (ri == 1) begin next_token <= 32'(aidx); st <= FETCH; end
                end
                ROW_D: begin
                    if (fmt == 2'd3) begin
                        ri <= ri + 1;
                        if (ri + 1 >= rn) st <= FETCH;
                    end else begin rbeat <= mr_data; st <= ROW_S; end
                end
                ROW_S: begin
                    ri <= ri + 1;
                    if (ri + 1 >= rn) st <= RDRAIN;
                    else st <= ROW_D;
                end
                RDRAIN: if (rv_sr == '0) st <= FETCH;       // dequantised elements written
                ROW_W: st <= ROW_W2;
                ROW_W2: begin rbeat <= wbn; ri <= ri + 1; if (ri + 1 >= rn) st <= FETCH; else st <= ROW_W; end
                SC_LD: begin                               // sc_k = 0..2*cols: word sc_k-1 arrives while sc_k is addressed
                    if (sc_k != 0) bc[sc_k - 18'd1] <= s_rdata;
                    sc_k <= sc_k + 1;
                    if (sc_k == 2 * sc_cols) st <= SC_DT;
                end
                SC_DT: st <= SC_DA;
                SC_DA: begin sc_dt <= s_rdata; st <= SC_DA2; end
                SC_DA2: begin sc_da <= s_rdata; sc_r <= 0; st <= SC_ROW; end
                SC_ROW: st <= SC_ROW2;
                SC_ROW2: begin sc_w <= 8'(LM - 1); st <= SC_UW; end           // u = x * dt in flight
                SC_UW: if (sc_w != 0) sc_w <= sc_w - 8'd1;
                       else begin
                           sc_u <= sc_xu; sc_c <= 0; st <= SC_RD;
                           for (int k = 0; k < 16; k++) sc_acc[k] <= 32'd0;
                       end
                SC_RD: begin rbeat <= mr_data; sc_e <= 0; st <= SC_EL; end
                SC_EL: begin
                    sc_e <= sc_e + 1;
                    if (sc_e == 2'd3) begin sc_w <= 8'(LS1); st <= SC_EW; end
                end
                SC_EW: if (sc_w != 0) sc_w <= sc_w - 8'd1; else st <= SC_WR;  // the 4 S' are in sbeat
                SC_WR: begin
                    sc_c <= sc_c + 4;
                    if (sc_c + 4 >= sc_cols) begin sc_w <= 8'(LS1 + 2); st <= SC_AW; end
                    else st <= SC_RD;
                end
                SC_AW: if (sc_w != 0) sc_w <= sc_w - 8'd1; else begin sc_w <= 8'(4 * LA); st <= SC_TW; end   // folds in
                SC_TW: if (sc_w != 0) sc_w <= sc_w - 8'd1; else st <= SC_RED;                                // tree done
                SC_RED: begin
                    if (sc_r + 1 < sc_rows) begin sc_r <= sc_r + 1; st <= SC_ROW; end
                    else if (sc_h + 1 < flags) begin sc_h <= sc_h + 1; st <= SC_DT; end
                    else st <= FETCH;
                end
                FIN: begin done <= 1; st <= IDLE; end
                default: st <= IDLE;
            endcase
        end
    end
endmodule
