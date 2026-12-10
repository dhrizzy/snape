// FPGA shell for snape_core (ZCU102 / Zynq UltraScale+): real DDR through AXI, host control through AXI-Lite.
//  - m_axi_c   : core control memory port (instruction fetch, rows/scales, KV, scan state). The core expects these
//                reads in the same cycle, so the shell stops the core's clock (BUFGCE on FPGA) until each single-beat
//                AXI read/write completes. Read is done before write, matching the core's read-old-data semantics.
//  - m_axi_l0-3: the four weight stream lanes (read-only, in order, many outstanding). Responses that arrive while
//                the core clock is stopped wait in per-lane FIFOs; credits stop the lanes from over-issuing.
//  - s_axil    : registers (offsets): 0x00 CTRL w1=start | 0x04 STATUS {busy,done} | 0x08/0x0C PROG_BASE lo/hi
//                0x10/0x14 REG3 (weights base) | 0x18/0x1C REG4 (KV base) | 0x20 POS | 0x24 TOKEN
//                0x28 NEXT_TOKEN | 0x2C CYCLES (last token) | 0x30 STALL cycles | 0x34 SP_ADDR | 0x38 SP_DATA
// Lanes issue exact 256-byte AXI bursts sized by the stream engine's run-length hint (m_req_run).
module snape_axi #(parameter int SPW = 16384, parameter int FD = 64) (
    input  logic          clk, rst_n,
    // AXI-Lite slave
    input  logic [7:0]    s_axil_awaddr, input logic s_axil_awvalid, output logic s_axil_awready,
    input  logic [31:0]   s_axil_wdata,  input logic [3:0] s_axil_wstrb, input logic s_axil_wvalid, output logic s_axil_wready,
    output logic [1:0]    s_axil_bresp,  output logic s_axil_bvalid, input logic s_axil_bready,
    input  logic [7:0]    s_axil_araddr, input logic s_axil_arvalid, output logic s_axil_arready,
    output logic [31:0]   s_axil_rdata,  output logic [1:0] s_axil_rresp, output logic s_axil_rvalid, input logic s_axil_rready,
    // AXI4 master, control memory (single beat, 16 bytes)
    output logic [0:0]    m_axi_c_arid, m_axi_c_awid, input logic [0:0] m_axi_c_rid, m_axi_c_bid,
    output logic [39:0]   m_axi_c_araddr, output logic [7:0] m_axi_c_arlen, output logic [2:0] m_axi_c_arsize,
    output logic [1:0]    m_axi_c_arburst, output logic m_axi_c_arvalid, input logic m_axi_c_arready,
    input  logic [127:0]  m_axi_c_rdata, input logic [1:0] m_axi_c_rresp, input logic m_axi_c_rlast,
    input  logic          m_axi_c_rvalid, output logic m_axi_c_rready,
    output logic [39:0]   m_axi_c_awaddr, output logic [7:0] m_axi_c_awlen, output logic [2:0] m_axi_c_awsize,
    output logic [1:0]    m_axi_c_awburst, output logic m_axi_c_awvalid, input logic m_axi_c_awready,
    output logic [127:0]  m_axi_c_wdata, output logic [15:0] m_axi_c_wstrb, output logic m_axi_c_wlast,
    output logic          m_axi_c_wvalid, input logic m_axi_c_wready,
    input  logic [1:0]    m_axi_c_bresp, input logic m_axi_c_bvalid, output logic m_axi_c_bready,
    // AXI4 read-only masters, weight lanes 0..3
    output logic [0:0]    m_axi_l0_arid, m_axi_l1_arid, m_axi_l2_arid, m_axi_l3_arid,
    input  logic [0:0]    m_axi_l0_rid, m_axi_l1_rid, m_axi_l2_rid, m_axi_l3_rid,
    output logic [39:0]   m_axi_l0_araddr, m_axi_l1_araddr, m_axi_l2_araddr, m_axi_l3_araddr,
    output logic [7:0]    m_axi_l0_arlen, m_axi_l1_arlen, m_axi_l2_arlen, m_axi_l3_arlen,
    output logic [2:0]    m_axi_l0_arsize, m_axi_l1_arsize, m_axi_l2_arsize, m_axi_l3_arsize,
    output logic [1:0]    m_axi_l0_arburst, m_axi_l1_arburst, m_axi_l2_arburst, m_axi_l3_arburst,
    output logic          m_axi_l0_arvalid, m_axi_l1_arvalid, m_axi_l2_arvalid, m_axi_l3_arvalid,
    input  logic          m_axi_l0_arready, m_axi_l1_arready, m_axi_l2_arready, m_axi_l3_arready,
    input  logic [127:0]  m_axi_l0_rdata, m_axi_l1_rdata, m_axi_l2_rdata, m_axi_l3_rdata,
    input  logic [1:0]    m_axi_l0_rresp, m_axi_l1_rresp, m_axi_l2_rresp, m_axi_l3_rresp,
    input  logic          m_axi_l0_rlast, m_axi_l1_rlast, m_axi_l2_rlast, m_axi_l3_rlast,
    input  logic          m_axi_l0_rvalid, m_axi_l1_rvalid, m_axi_l2_rvalid, m_axi_l3_rvalid,
    output logic          m_axi_l0_rready, m_axi_l1_rready, m_axi_l2_rready, m_axi_l3_rready
);
    // ---------------- registers / AXI-Lite ----------------
    logic [63:0] prog_base, reg3, reg4;
    logic [31:0] pos_r, tok_r, cycles, stalls, sp_addr;
    logic        start_p, busy, done_s;
    logic        core_done, ce, wq_idle;
    logic [31:0] next_token, h_rdata;
    logic        h_we;
    logic [31:0] h_wdata;

    logic aw_ok, w_ok; logic [7:0] aw_a;
    assign s_axil_awready = !aw_ok;
    assign s_axil_wready  = !w_ok;
    assign s_axil_bresp = 2'b00; assign s_axil_rresp = 2'b00;
    logic [31:0] w_d;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            aw_ok <= 0; w_ok <= 0; s_axil_bvalid <= 0; start_p <= 0; h_we <= 0;
            prog_base <= 0; reg3 <= 0; reg4 <= 0; pos_r <= 0; tok_r <= 0; sp_addr <= 0;
        end else begin
            start_p <= 0; h_we <= 0;
            if (s_axil_awvalid && !aw_ok) begin aw_ok <= 1; aw_a <= s_axil_awaddr; end
            if (s_axil_wvalid && !w_ok) begin w_ok <= 1; w_d <= s_axil_wdata; end
            if (aw_ok && w_ok && !s_axil_bvalid) begin
                aw_ok <= 0; w_ok <= 0; s_axil_bvalid <= 1;
                case (aw_a)
                    8'h00: start_p <= w_d[0];
                    8'h08: prog_base[31:0] <= w_d;  8'h0C: prog_base[63:32] <= w_d;
                    8'h10: reg3[31:0] <= w_d;       8'h14: reg3[63:32] <= w_d;
                    8'h18: reg4[31:0] <= w_d;       8'h1C: reg4[63:32] <= w_d;
                    8'h20: pos_r <= w_d;            8'h24: tok_r <= w_d;
                    8'h34: sp_addr <= w_d;          8'h38: h_we <= 1;
                    default: ;
                endcase
            end
            if (s_axil_bvalid && s_axil_bready) s_axil_bvalid <= 0;
        end
    end
    assign h_wdata = w_d;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin s_axil_rvalid <= 0; s_axil_arready <= 0; end
        else begin
            s_axil_arready <= !s_axil_arready && !s_axil_rvalid && s_axil_arvalid;
            if (s_axil_arready && s_axil_arvalid) begin
                s_axil_rvalid <= 1;
                case (s_axil_araddr)
                    8'h04: s_axil_rdata <= {30'd0, busy, done_s && wq_idle};   // done once queued writes reached DDR
                    8'h08: s_axil_rdata <= prog_base[31:0]; 8'h0C: s_axil_rdata <= prog_base[63:32];
                    8'h10: s_axil_rdata <= reg3[31:0];      8'h14: s_axil_rdata <= reg3[63:32];
                    8'h18: s_axil_rdata <= reg4[31:0];      8'h1C: s_axil_rdata <= reg4[63:32];
                    8'h20: s_axil_rdata <= pos_r;           8'h24: s_axil_rdata <= tok_r;
                    8'h28: s_axil_rdata <= next_token;      8'h2C: s_axil_rdata <= cycles;
                    8'h30: s_axil_rdata <= stalls;          8'h34: s_axil_rdata <= sp_addr;
                    8'h38: s_axil_rdata <= h_rdata;
                    default: s_axil_rdata <= 0;
                endcase
            end else if (s_axil_rvalid && s_axil_rready) s_axil_rvalid <= 0;
        end
    end

    // start is held until the core sees an enabled edge; done is sticky until the next start
    logic start_hold;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin start_hold <= 0; busy <= 0; done_s <= 0; cycles <= 0; stalls <= 0; end
        else begin
            if (start_p) begin start_hold <= 1; busy <= 1; done_s <= 0; cycles <= 0; stalls <= 0; end
            else if (start_hold && ce) start_hold <= 0;
            if (busy && !start_p) begin
                cycles <= cycles + 1;
                if (!ce) stalls <= stalls + 1;
                if (core_done && ce && !start_hold) begin busy <= 0; done_s <= 1; end
            end
        end
    end

    // ---------------- core and its gated clock ----------------
    logic         mr_valid, mw_valid;
    logic [39:0]  mr_addr, mw_addr;
    logic [127:0] mw_data, mr_data;   // mr_data comes from the control-port line buffer
    logic [3:0]   m_req_valid, m_req_ready, m_rsp_valid;
    logic [39:0]  m_req_addr [4];
    logic [7:0]   m_req_run [4];
    logic [127:0] m_rsp_data [4];
    logic         gclk;
`ifdef SYNTHESIS
    BUFGCE core_bufg (.I(clk), .CE(ce), .O(gclk));
`else
    logic en_l;
    always @(clk or ce) if (!clk) en_l = ce;   // glitch-free gate, same as BUFGCE
    assign gclk = clk & en_l;
`endif
    snape_core #(.SPW(SPW)) core (.clk(gclk), .rst_n, .start(start_hold), .prog_base(prog_base[39:0]), .reg3, .reg4,
        .pos({32'd0, pos_r}), .token({32'd0, tok_r}), .done(core_done), .next_token, .dbg_stop(32'd0),
        .mr_valid, .mr_addr, .mr_data, .mw_valid, .mw_addr, .mw_data,
        .m_req_valid, .m_req_addr, .m_req_run, .m_req_ready, .m_rsp_valid, .m_rsp_data,
        .h_we, .h_addr(sp_addr[17:0]), .h_wdata, .h_rdata);

    // ---------------- control port: 8-beat line buffer (burst fill) + posted write queue; stall only on a miss or a full queue ----------------
    // Instruction fetch, row/scale loads and KV reads are mostly sequential, so one 128-byte line hides most DDR latency.
    logic [127:0] lb [8];
    logic [35:0]  lb_tag;                           // mr_addr[39:7]
    logic         lb_valid, rd_busy, ar_sent, wr_busy, aw_done, wd_done;
    logic [2:0]   rbeat;
    // posted writes: an 8-entry queue; reads that miss wait until it drains, so DDR is always current for them
    logic [39:0]  wq_a [8];
    logic [127:0] wq_d [8];
    logic [3:0]   wq_w, wq_r;
    wire          wq_empty = wq_w == wq_r;
    wire          wq_full  = (wq_w - wq_r) == 4'd8;
    assign wq_idle = wq_empty;
    wire          hit = lb_valid && lb_tag == 36'(mr_addr[39:7]);
    assign mr_data = lb[mr_addr[6:4]];
    assign ce = (!mr_valid || hit) && (!mw_valid || !wq_full);
    assign m_axi_c_arid = 0; assign m_axi_c_awid = 0;
    assign {m_axi_l0_arid, m_axi_l1_arid, m_axi_l2_arid, m_axi_l3_arid} = '0;
    assign m_axi_c_arlen = 8'd7; assign m_axi_c_arsize = 3'd4; assign m_axi_c_arburst = 2'b01;
    assign m_axi_c_awlen = 0; assign m_axi_c_awsize = 3'd4; assign m_axi_c_awburst = 2'b01;
    assign m_axi_c_wstrb = '1; assign m_axi_c_wlast = 1; assign m_axi_c_rready = 1; assign m_axi_c_bready = 1;
    assign m_axi_c_araddr = {mr_addr[39:7], 7'd0};
    assign m_axi_c_awaddr = wq_a[wq_r[2:0]]; assign m_axi_c_wdata = wq_d[wq_r[2:0]];
    assign m_axi_c_arvalid = rd_busy && !ar_sent;
    assign m_axi_c_awvalid = wr_busy && !aw_done;
    assign m_axi_c_wvalid  = wr_busy && !wd_done;
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin lb_valid <= 0; rd_busy <= 0; ar_sent <= 0; rbeat <= 0; wr_busy <= 0; aw_done <= 0; wd_done <= 0; wq_w <= 0; wq_r <= 0; end
        else begin
            if (start_p) lb_valid <= 0;                 // the host may have rewritten DDR between tokens
            if (mr_valid && !hit && !rd_busy && wq_empty && !wr_busy) begin
                rd_busy <= 1; lb_valid <= 0; lb_tag <= 36'(mr_addr[39:7]); rbeat <= 0;
            end
            if (m_axi_c_arvalid && m_axi_c_arready) ar_sent <= 1;
            if (m_axi_c_rvalid) begin
                lb[rbeat] <= m_axi_c_rdata; rbeat <= rbeat + 1;
                if (m_axi_c_rlast) begin lb_valid <= 1; rd_busy <= 0; ar_sent <= 0; end
            end
            if (ce && mw_valid) begin                    // the core's write lands on this edge, after its same-cycle read
                wq_a[wq_w[2:0]] <= mw_addr; wq_d[wq_w[2:0]] <= mw_data; wq_w <= wq_w + 1;
                if (lb_valid && lb_tag == 36'(mw_addr[39:7])) lb[mw_addr[6:4]] <= mw_data;
            end
            if (!wr_busy && !wq_empty && !rd_busy) begin wr_busy <= 1; aw_done <= 0; wd_done <= 0; end
            if (m_axi_c_awvalid && m_axi_c_awready) aw_done <= 1;
            if (m_axi_c_wvalid && m_axi_c_wready) wd_done <= 1;
            if (m_axi_c_bvalid) begin wr_busy <= 0; wq_r <= wq_r + 1; end
        end
    end

    // ---------------- weight lanes: exact AXI bursts ----------------
    // The first request of a burst issues min(BL, beats left in the lane's run, beats to the 4 KB boundary) beats; the
    // stream engine's next requests are sequential by construction and are absorbed without another AR. Beats go to
    // the core only against requests it has made, and FIFO space is reserved for every beat issued on AXI.
    localparam int BL = 16;                     // 256-byte bursts
    logic [39:0]  la [4]; logic [7:0] ll [4]; logic lv [4]; logic lr [4];
    logic [127:0] rd [4]; logic rv [4];
    assign m_axi_l0_araddr = la[0]; assign m_axi_l1_araddr = la[1]; assign m_axi_l2_araddr = la[2]; assign m_axi_l3_araddr = la[3];
    assign m_axi_l0_arlen = ll[0]; assign m_axi_l1_arlen = ll[1]; assign m_axi_l2_arlen = ll[2]; assign m_axi_l3_arlen = ll[3];
    assign m_axi_l0_arvalid = lv[0]; assign m_axi_l1_arvalid = lv[1]; assign m_axi_l2_arvalid = lv[2]; assign m_axi_l3_arvalid = lv[3];
    assign lr[0] = m_axi_l0_arready; assign lr[1] = m_axi_l1_arready; assign lr[2] = m_axi_l2_arready; assign lr[3] = m_axi_l3_arready;
    assign rd[0] = m_axi_l0_rdata; assign rd[1] = m_axi_l1_rdata; assign rd[2] = m_axi_l2_rdata; assign rd[3] = m_axi_l3_rdata;
    assign rv[0] = m_axi_l0_rvalid; assign rv[1] = m_axi_l1_rvalid; assign rv[2] = m_axi_l2_rvalid; assign rv[3] = m_axi_l3_rvalid;
    assign {m_axi_l0_rready, m_axi_l1_rready, m_axi_l2_rready, m_axi_l3_rready} = '1;   // FIFO space reserved per issued beat
    assign {m_axi_l0_arsize, m_axi_l1_arsize, m_axi_l2_arsize, m_axi_l3_arsize} = {4{3'd4}};
    assign {m_axi_l0_arburst, m_axi_l1_arburst, m_axi_l2_arburst, m_axi_l3_arburst} = {4{2'b01}};

    for (genvar j = 0; j < 4; j++) begin : lane
        localparam int AW = $clog2(FD);
        logic [127:0]  fifo [FD];
        logic [AW:0]   wp, rp, owe, req;       // owe: beats issued, not yet delivered; req: requests taken, not yet delivered
        logic [7:0]    absorb;                 // requests still covered by the last burst
        wire  [8:0]    to_pg = 9'd256 - 9'(m_req_addr[j][11:4]);
        wire  [8:0]    lmax  = to_pg < 9'(BL) ? to_pg : 9'(BL);
        wire  [7:0]    blen  = 9'(m_req_run[j]) < lmax ? m_req_run[j] : 8'(lmax);
        wire           fresh = absorb == 0;
        wire           empty = wp == rp;
        // lanes never overtake a queued write; a new burst needs AR free and FIFO room for all its beats
        assign m_req_ready[j] = wq_empty && (!fresh || ((!lv[j] || lr[j]) && 10'(owe) + 10'(blen) <= 10'(FD)));
        wire           take  = ce && m_req_valid[j] && m_req_ready[j];
        wire           pop   = ce && !empty && req != 0;
        assign m_rsp_valid[j] = !empty && req != 0;
        assign m_rsp_data[j]  = fifo[rp[AW-1:0]];
        always_ff @(posedge clk or negedge rst_n) begin
            if (!rst_n) begin lv[j] <= 0; wp <= 0; rp <= 0; owe <= 0; req <= 0; absorb <= 0; end
            else begin
                if (lv[j] && lr[j]) lv[j] <= 0;
                if (take && fresh) begin lv[j] <= 1; la[j] <= m_req_addr[j]; ll[j] <= blen - 8'd1; absorb <= blen - 8'd1; end
                else if (take) absorb <= absorb - 8'd1;
                if (rv[j]) begin fifo[wp[AW-1:0]] <= rd[j]; wp <= wp + 1; end
                if (pop) rp <= rp + 1;
                owe <= owe + (take && fresh ? (AW+1)'(blen) : '0) - (pop ? 1 : 0);
                req <= req + (take ? 1 : 0) - (pop ? 1 : 0);
            end
        end
`ifndef SYNTHESIS
        logic [39:0] nexp;   // absorbed requests must continue the burst exactly
        always @(posedge clk) if (rst_n && take) begin
            if (!fresh && m_req_addr[j] != nexp) $fatal(1, "lane %0d: absorbed request %h, expected %h", j, m_req_addr[j], nexp);
            nexp <= m_req_addr[j] + 40'd16;
        end
`endif
    end
endmodule
