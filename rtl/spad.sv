// Scratchpad (v3): synchronous-read RAM like an FPGA BRAM / ASIC SRAM macro. 4 word-interleaved banks x 2 copies:
//   port A: 4 consecutive words sp[ra .. ra+3] (any alignment), port B: sp[rb], one write port (both copies).
// Reads return the value before a same-cycle write to that word (read-first), one cycle after the address.
module spad #(parameter int SPW = 16384) (
    input  logic          clk,
    input  logic [17:0]   ra,
    output logic [127:0]  qa,
    input  logic [17:0]   rb,
    output logic [31:0]   qb,
    input  logic          we,
    input  logic [17:0]   wa,
    input  logic [31:0]   wd
);
    localparam int D = SPW / 4;
    localparam int RW = $clog2(D);
    logic [31:0] qa_k [4], qb_k [4];
    for (genvar k = 0; k < 4; k++) begin : bank
        logic [31:0] ma [D], mb [D];
        wire  [RW-1:0] rowa = RW'((ra >> 2) + 18'(k < int'(ra[1:0])));    // word ra + ((k - ra) mod 4) lives here
        always_ff @(posedge clk) begin
            if (we && wa[1:0] == 2'(k)) begin ma[RW'(wa >> 2)] <= wd; mb[RW'(wa >> 2)] <= wd; end
            qa_k[k] <= ma[rowa];
            qb_k[k] <= mb[RW'(rb >> 2)];
        end
    end
    logic [1:0] ra_lo, rb_lo;
    always_ff @(posedge clk) begin ra_lo <= ra[1:0]; rb_lo <= rb[1:0]; end
    always_comb begin
        for (int j = 0; j < 4; j++) qa[32 * j +: 32] = qa_k[2'(ra_lo + 2'(j))];
        qb = qb_k[rb_lo];
    end
endmodule
