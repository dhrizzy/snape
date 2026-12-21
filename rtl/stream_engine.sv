// Stream engine: executes one GEMV (spec 6: y[r] = W[r,:] . x, W4/W8) end to end, bit-exact with the reference.
//   1. LOADX : reads x[0:cols] from the scratchpad (4 words/cycle; each all-padding block up to a whole super-block
//              takes 1 cycle; cols is a multiple of 32 so padding is always whole blocks), quantises
//              each 32-block to A16 (a16_quant) and broadcasts it into the 4 lanes' activation buffers.
//   2. STREAM: lane j reads its row-set (rows j, j+4, ...) from base + j * ceil(rows/4) * row_bytes, one 16-byte
//              beat per request, credit-limited by its return FIFO (lanes stall during their FP32 chains).
//   3. results: lane j's k-th row is row j + 4k, written back to the scratchpad as (row, value).
// Memory latency is hidden by up to FD outstanding requests per lane.
module stream_engine #(parameter int MAXB = 1024, parameter int FD = 32) (
    input  logic          clk,
    input  logic          rst_n,
    input  logic          start,
    input  logic [1:0]    w_fmt,           // 0 = W4, 1 = W8, 2 = W16
    input  logic [17:0]   rows,
    input  logic [15:0]   cols,            // multiple of 32
    input  logic [39:0]   base,
    // scratchpad read: x[x_rd_addr +: 4] returned on x_rd_data (word k in bits 32k) in the next cycle
    output logic          x_rd_en,
    output logic [17:0]   x_rd_addr,
    input  logic [127:0]  x_rd_data,
    // memory: one read port per lane, 16-byte beats
    output logic [3:0]    m_req_valid,
    output logic [39:0]   m_req_addr [4],
    output logic [7:0]    m_req_run [4],     // beats left in this lane's run incl. this one (max 255): lets the shell burst
    input  logic [3:0]    m_req_ready,
    input  logic [3:0]    m_rsp_valid,
    input  logic [127:0]  m_rsp_data [4],
    // results
    output logic          y_valid,
    output logic [17:0]   y_row,
    output logic [31:0]   y_data,
    output logic          done
);
    `include "fp_lat.svh"
    localparam int AW = $clog2(MAXB);
    localparam int LQ = 3 + LDIV + LM;                                          // a16_quant latency
    typedef enum logic [1:0] {IDLE, LOADX, STREAM} st_t;
    st_t st;

    wire  [15:0] nsb    = (cols + 16'd255) >> 8;
    wire         w16    = w_fmt == 2'd2;
    wire  [31:0] rb     = w16 ? 32'(cols) * 32'd2 : w_fmt == 2'd1 ? 32'(nsb) * 32'd272 : 32'(nsb) * 32'd144;   // bytes per row
    wire  [15:0] lane_n = w16 ? cols >> 3 : nsb;                        // W16: beats per row
    wire  [17:0] per    = (rows + 18'd3) >> 2;                                 // rows per lane (padded set)
    wire  [31:0] xlen   = 32'(nsb) << 8;                                       // padded x length

    // ---- LOADX: gather 32 words, quantise, broadcast
    logic [31:0]   xi;                 // next x word index to request
    logic          inflight, xreal;    // last cycle issued 4 real words (xreal) or one zero block (!xreal)
    logic [4:0]    xk;                 // position in the current block (steps of 4)
    logic [AW-1:0] xb;                 // block being assembled
    logic [1023:0] xblk;
    logic          qv;
    logic [511:0]  qq;
    logic [31:0]   qd;
    a16_quant aq (.clk, .x(xblk), .q(qq), .d(qd));                             // block in on x_we, out LQ later

    // ---- lanes
    logic [3:0]   lane_ready, lane_ov;
    logic [31:0]  lane_y [4];
    logic [127:0] fifo_q [4];
    logic [3:0]   fifo_v;
    logic         x_we, xq_we;
    logic [AW-1:0] x_waddr, xq_addr;
    logic [LQ-1:0] xq_sr;                                                       // quantised blocks still in flight
    always_ff @(posedge clk or negedge rst_n) if (!rst_n) xq_sr <= '0; else xq_sr <= {xq_sr[LQ-2:0], x_we};
    assign xq_we = xq_sr[LQ-1];
    dly #(AW, LQ) dqa (.clk, .d(x_waddr), .q(xq_addr));
    for (genvar j = 0; j < 4; j++) begin : ln
        stream_lane #(.MAXB(MAXB)) lane (.clk, .rst_n, .xf_we(x_we), .xf_addr(x_waddr), .x_f(xblk),
                                         .xq_we, .xq_addr, .x_q(qq), .x_d(qd), .w_fmt,
                                         .nsb(lane_n), .beat_valid(fifo_v[j]), .beat(fifo_q[j]), .beat_ready(lane_ready[j]),
                                         .out_valid(lane_ov[j]), .y(lane_y[j]));
    end

    // ---- per-lane request generator + return FIFO (credit = FD - outstanding - queued)
    logic [31:0]  beats_j [4], issued [4];
    logic [17:0]  rows_j [4], outk [4];
    logic [127:0] fifo [4][FD];
    logic [$clog2(FD):0] cnt [4], credit_used [4];
    logic [$clog2(FD)-1:0] rp [4], wp [4];
    logic [17:0]  total_out;
    logic [3:0]   acc_req, pop;
    logic [3:0]   pend;
    logic [31:0]  pend_y [4];

    always_comb begin
        for (int j = 0; j < 4; j++) begin
            rows_j[j]  = rows > 18'(j) ? 18'((rows - 18'(j) + 18'd3) >> 2) : 18'd0;
            beats_j[j] = 32'(rows_j[j]) * (rb >> 4);
            m_req_valid[j] = st == STREAM && issued[j] < beats_j[j] && credit_used[j] < ($clog2(FD)+1)'(FD);
            m_req_addr[j]  = base + 40'(j) * 40'(per) * 40'(rb) + 40'(issued[j]) * 40'd16;
            m_req_run[j]   = beats_j[j] - issued[j] > 32'd255 ? 8'd255 : 8'(beats_j[j] - issued[j]);
            fifo_v[j] = cnt[j] != 0;
            fifo_q[j] = fifo[j][rp[j]];
            acc_req[j] = m_req_valid[j] && m_req_ready[j];
            pop[j] = fifo_v[j] && lane_ready[j];
        end
        x_rd_en   = st == LOADX && xi < 32'(cols);
        x_rd_addr = 18'(xi);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= IDLE; done <= 0; y_valid <= 0; x_we <= 0; inflight <= 0; xreal <= 0;
            for (int j = 0; j < 4; j++) begin issued[j] <= 0; cnt[j] <= 0; credit_used[j] <= 0; rp[j] <= 0;
                                              wp[j] <= 0; outk[j] <= 0; end
            pend <= 0;
        end else begin
            y_valid <= 1'b0; done <= 1'b0; x_we <= 1'b0;
            case (st)
                IDLE: if (start) begin
                    st <= LOADX; xi <= 0; xk <= 0; xb <= 0; total_out <= 0; inflight <= 0;
                    for (int j = 0; j < 4; j++) begin issued[j] <= 0; outk[j] <= 0; end
                end
                LOADX: begin
                    inflight <= xi < xlen;                     // 4 real words, or one whole zero block
                    xreal    <= x_rd_en;
                    if (xi < xlen) xi <= xi + (x_rd_en ? 32'd4 : 32'd32);
                    if (inflight && xreal) begin               // those 4 words are available now
                        xblk[32*xk +: 128] <= x_rd_data;
                        xk <= xk + 5'd4;
                        if (xk == 5'd28) begin x_we <= 1'b1; x_waddr <= xb; xb <= xb + 1'b1; end
                    end else if (inflight) begin               // padding block
                        xblk <= '0;
                        x_we <= 1'b1; x_waddr <= xb; xb <= xb + 1'b1;
                    end
                    if (xi == xlen && !inflight && !x_we && xq_sr == '0) st <= STREAM;   // all A16 blocks written
                end
                STREAM: ;
                default: ;
            endcase
            // memory requests / responses / FIFO
            for (int j = 0; j < 4; j++) begin
                if (acc_req[j]) issued[j] <= issued[j] + 32'd1;
                if (m_rsp_valid[j]) begin fifo[j][wp[j]] <= m_rsp_data[j]; wp[j] <= wp[j] + 1'b1; end
                if (pop[j]) rp[j] <= rp[j] + 1'b1;
                cnt[j] <= cnt[j] + (m_rsp_valid[j] ? 1 : 0) - (pop[j] ? 1 : 0);
                credit_used[j] <= credit_used[j] + (acc_req[j] ? 1 : 0) - (pop[j] ? 1 : 0);   // outstanding + queued
            end
            // results: latch each lane's row (lanes often finish together), drain one per cycle in lane order
            begin : drain
                logic sent;
                sent = 1'b0;
                for (int j = 0; j < 4; j++) begin
                    if (pend[j] && !sent) begin
                        sent = 1'b1;
                        y_valid <= 1'b1; y_row <= 18'(j) + (outk[j] << 2); y_data <= pend_y[j];
                        outk[j] <= outk[j] + 18'd1;
                        total_out <= total_out + 18'd1;
                        pend[j] <= 1'b0;
                    end
                    if (lane_ov[j]) begin pend[j] <= 1'b1; pend_y[j] <= lane_y[j]; end
                end
            end
            if (st == STREAM && total_out == rows) begin st <= IDLE; done <= 1'b1; end
        end
    end
endmodule
