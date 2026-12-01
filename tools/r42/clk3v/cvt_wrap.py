#!/usr/bin/env python3
"""cvt_wrap.py NAME FILE.v OUT.v -- a screen wrapper (registered x / src / dst in front, output register behind) around an XLS-generated converter module `cvt_NAME`
(codegen_main --module_name=cvt_NAME), for out-of-context synthesis of the converter's two stages alone (stage 0: x register -> p0 registers, stage 1: p0 -> y_o)."""
import sys
n = sys.argv[1]
src = open(sys.argv[2]).read()
open(sys.argv[3], 'w').write(src + f"""
module cvtw_{n} (input wire clk, input wire rst, input wire [2:0] src_i, input wire [2:0] dst_i, input wire [31:0] x_i, output reg [31:0] y_o);
    reg [2:0] src, dst; reg [31:0] x; reg rst_q;
    wire [31:0] out;
    cvt_{n} u_cvt (.clk(clk), .rst(rst_q), .src(src), .dst(dst), .x(x), .out(out));
    always @(posedge clk) begin src <= src_i; dst <= dst_i; x <= x_i; rst_q <= rst; y_o <= out; end
endmodule
""")
