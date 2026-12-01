// cvt_miter (R42 clk3v): tnca_cvt2b_xls (two stages, one register, combinational output: result in the cycle after the operands' edge) against tnca_cvt_comb_xls
module cvt_miter (input wire clk, input wire rst, input wire [2:0] src, dst, input wire [31:0] x, output wire [31:0] y_ref, y_new);
    wire [31:0] comb;
    tnca_cvt_comb_xls u_ref (.src(src), .dst(dst), .x(x), .out(comb));
    reg [31:0] r1; always @(posedge clk) r1 <= comb;
    assign y_ref = r1;
    tnca_cvt2b_xls u_new (.clk(clk), .rst(rst), .src(src), .dst(dst), .x(x), .out(y_new));
endmodule
