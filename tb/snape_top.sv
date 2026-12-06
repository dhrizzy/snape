// Test harness for snape_core: weight/program memory and KV memory (16-byte beats) loaded with $readmemh from a
// compiled Potionmaster image, same-cycle blocking port, 4 stream lanes with a fixed in-order latency.
module snape_top #(parameter int WB = 1 << 18, parameter int KB = 1 << 14, parameter int LAT = 6) (
    input  logic          clk, rst_n, start,
    input  logic [39:0]   prog_base,
    input  logic [63:0]   pos, token,
    output logic          done,
    output logic [31:0]   next_token,
    input  logic [31:0]   dbg_stop,
    input  logic          h_we,
    input  logic [17:0]   h_addr,
    input  logic [31:0]   h_wdata,
    output logic [31:0]   h_rdata
);
    localparam logic [39:0] KV_BASE = 40'h10_0000_0000;
    logic [127:0] wmem [WB];
    logic [127:0] kmem [KB];
    string wfile;
    initial begin
        if ($value$plusargs("WMEM=%s", wfile)) $readmemh(wfile, wmem);
        for (int k = 0; k < KB; k++) kmem[k] = '0;
    end
    function automatic logic [127:0] rd(input logic [39:0] a);
        return a >= KV_BASE ? kmem[(a - KV_BASE) >> 4] : wmem[a >> 4];
    endfunction

    logic         mr_valid, mw_valid;
    logic [39:0]  mr_addr, mw_addr;
    logic [127:0] mw_data;
    logic [3:0]   m_req_valid, m_rsp_valid;
    logic [39:0]  m_req_addr [4];
    logic [127:0] m_rsp_data [4];
    snape_core core (.clk, .rst_n, .start, .prog_base, .reg3(64'd0), .reg4(64'(KV_BASE)), .pos, .token, .done,
        .next_token, .dbg_stop, .mr_valid, .mr_addr, .mr_data(rd(mr_addr)), .mw_valid, .mw_addr, .mw_data,
        .m_req_valid, .m_req_addr, .m_req_ready(4'hF), .m_rsp_valid, .m_rsp_data, .h_we, .h_addr, .h_wdata, .h_rdata);

    always_ff @(posedge clk) if (mw_valid) begin
        if (mw_addr >= KV_BASE) kmem[(mw_addr - KV_BASE) >> 4] <= mw_data;
        else wmem[mw_addr >> 4] <= mw_data;
    end
    // lane ports: every accepted request returns its beat LAT cycles later, in order
    logic [LAT-1:0] pv [4];
    logic [127:0]   pd [4][LAT];
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) for (int j = 0; j < 4; j++) pv[j] <= '0;
        else for (int j = 0; j < 4; j++) begin
            pv[j] <= {pv[j][LAT-2:0], m_req_valid[j]};
            pd[j][0] <= rd(m_req_addr[j]);
            for (int s = 1; s < LAT; s++) pd[j][s] <= pd[j][s-1];
        end
    end
    always_comb for (int j = 0; j < 4; j++) begin
        m_rsp_valid[j] = pv[j][LAT-1];
        m_rsp_data[j]  = pd[j][LAT-1];
    end
endmodule
