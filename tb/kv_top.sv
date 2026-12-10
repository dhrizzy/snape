// Test harness for kv_unit: scratchpad + 16-byte-beat memory with host load/readback ports.
module kv_top #(parameter int SPW = 8192, parameter int MEMB = 8192) (
    input  logic          clk, rst_n,
    input  logic          cmd_valid,
    input  logic [7:0]    op,
    input  logic [17:0]   a, b, n,
    input  logic [9:0]    hd,
    input  logic [4:0]    g,
    input  logic [39:0]   addr,
    output logic          busy,
    input  logic          h_sp_we, h_mem_we,
    input  logic [17:0]   h_sp_addr,
    input  logic [31:0]   h_sp_wdata,
    output logic [31:0]   h_sp_rdata,
    input  logic [15:0]   h_mem_addr,
    input  logic [127:0]  h_mem_wdata,
    output logic [127:0]  h_mem_rdata
);
    logic [31:0]  sp [SPW];
    logic [127:0] mem [MEMB];
    logic [17:0]  sp_raddr, sp_waddr;
    logic [31:0]  sp_wdata;
    logic         sp_we, rd_valid, wr_valid;
    logic [39:0]  rd_addr, wr_addr;
    logic [127:0] wr_data;
    logic [31:0]  sp_q;                          // synchronous scratchpad reads, as spad.sv
    logic [127:0] sp_q4;
    always_ff @(posedge clk) begin
        sp_q  <= sp[sp_raddr];
        sp_q4 <= {sp[sp_raddr + 18'd3], sp[sp_raddr + 18'd2], sp[sp_raddr + 18'd1], sp[sp_raddr]};
    end
    kv_unit u (.clk, .rst_n, .cmd_valid, .op, .a, .b, .n, .hd, .g, .addr, .busy,
               .sp_raddr, .sp_rdata(sp_q), .sp_rdata4(sp_q4), .sp_we, .sp_waddr, .sp_wdata,
               .rd_valid, .rd_addr, .rd_done(rd_valid), .rd_data(mem[rd_addr[19:4]]),
               .wr_valid, .wr_addr, .wr_data, .wr_done(wr_valid));
    assign h_sp_rdata  = sp[h_sp_addr];
    assign h_mem_rdata = mem[h_mem_addr];
    always_ff @(posedge clk) begin
        if (sp_we) sp[sp_waddr] <= sp_wdata;
        if (wr_valid) mem[wr_addr[19:4]] <= wr_data;
        if (h_sp_we) sp[h_sp_addr] <= h_sp_wdata;
        if (h_mem_we) mem[h_mem_addr] <= h_mem_wdata;
    end
endmodule
