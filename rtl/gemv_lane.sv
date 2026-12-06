// One GEMV lane: streams the 32-blocks of one weight row and accumulates, bit-exact with the reference
// (formats.dot_q): per block   acc = acc + f32(sum_int) * (f32(d_w) * d_x)   in block order, acc starting at +0.
//   in_first marks a row's first block, in_last its last; the row result appears on y with out_valid.
// Latency: 2 (MAC) + 1 (convert, scale, accumulate) cycles. The accumulate is one combinational FP32 add per
// cycle, fine for simulation; for 250 MHz the plan is 4-row interleaving per lane (rows r, r+4, ... in
// round-robin) so each accumulator is updated every 4th cycle behind a 4-stage adder, keeping block order.
module gemv_lane (
    input  logic         clk,
    input  logic         rst_n,
    input  logic         in_valid,
    input  logic         in_first,
    input  logic         in_last,
    input  logic         w_fmt,      // 0 = W4, 1 = W8
    input  logic [255:0] w,          // block weights (see mac_block_dot)
    input  logic [15:0]  dw,         // block weight scale, fp16
    input  logic [511:0] x,          // A16 activation block
    input  logic [31:0]  dx,         // activation block scale, fp32
    output logic         out_valid,
    output logic [31:0]  y
);
    logic               mv;
    logic signed [27:0] msum;
    logic [15:0] dw_q [2];
    logic [31:0] dx_q [2];
    logic [1:0]  first_q, last_q, valid_q;
    logic [31:0] acc, dw32, sf, scale, term, acc_in, acc_next;

    mac_block_dot mac (.clk, .rst_n, .in_valid, .w_fmt, .w, .x, .out_valid(mv), .sum(msum));

    always_ff @(posedge clk or negedge rst_n) begin     // carry the block's side data alongside the MAC pipe
        if (!rst_n) begin
            first_q <= '0; last_q <= '0; valid_q <= '0;
        end else begin
            dw_q[0] <= dw;  dw_q[1] <= dw_q[0];
            dx_q[0] <= dx;  dx_q[1] <= dx_q[0];
            first_q <= {first_q[0], in_first};
            last_q  <= {last_q[0], in_last};
            valid_q <= {valid_q[0], in_valid};
        end
    end

    fp16_to_fp32  cdw (.h(dw_q[1]), .y(dw32));
    int28_to_fp32 cs  (.v(msum), .y(sf));
    fp32_mul      m1  (.a(dw32), .b(dx_q[1]), .y(scale));     // d_w * d_x
    fp32_mul      m2  (.a(sf), .b(scale), .y(term));          // f32(sum) * (d_w * d_x)
    assign acc_in = first_q[1] ? 32'd0 : acc;                 // a row starts from +0.0
    fp32_add      a1  (.a(acc_in), .b(term), .y(acc_next));

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc <= '0; out_valid <= 1'b0; y <= '0;
        end else begin
            out_valid <= 1'b0;
            if (mv) begin
                acc <= acc_next;
                if (last_q[1]) begin
                    y <= acc_next;
                    out_valid <= 1'b1;
                end
            end
        end
    end
endmodule
