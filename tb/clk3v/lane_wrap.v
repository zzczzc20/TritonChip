// lane_wrap (R42 clk3v): one FMA lane of tnca_vector_fpu (UNITP 1, CUTS 4'b1010) with the operand registers and the lane's operand selects around it,
// every input and output registered -- the synthesis / timing screen of a single lane (yosys level count, Vivado OOC). X1R 0 = the shipped lane, 1 = tnca_fmax_x1.
module lane_wrap #(parameter X1R = 0) (
    input  wire        clk,
    input  wire        i_rst_n,
    input  wire [31:0] i_a_pre, i_b_pre, i_c_pre,
    input  wire [4:0]  i_ctl_pre,
    input  wire        i_ctl_en,
    input  wire [31:0] i_acc_a, i_acc_c,
    input  wire        i_red,
    input  wire        i_ftz,
    output reg  [31:0] o_y
);
    reg rst_n; always @(posedge clk) rst_n <= i_rst_n;
    reg [31:0] a_pre, b_pre, c_pre, acc_a, acc_c; reg [4:0] ctl_pre; reg ctl_en, red, ftz_i;
    always @(posedge clk) begin a_pre <= i_a_pre; b_pre <= i_b_pre; c_pre <= i_c_pre; acc_a <= i_acc_a; acc_c <= i_acc_c; ctl_pre <= i_ctl_pre; ctl_en <= i_ctl_en; red <= i_red; ftz_i <= i_ftz; end
    // the operand registers and x_fpctl of the core
    reg [31:0] a_l, b_l, c_l; reg [4:0] fpctl;
    always @(posedge clk) begin a_l <= a_pre; b_l <= b_pre; c_l <= c_pre; if (ctl_en) fpctl <= ctl_pre; end
    wire [31:0] fa = red ? acc_a : a_l;
    wire [31:0] fc = red ? acc_c : (fpctl[0] ? b_l : (fpctl[1] ? 32'd0 : c_l));
    wire f_sub = red ? 1'b0 : fpctl[2];
    wire f_mul = red ? 1'b0 : fpctl[3];
    wire sel_u = red | fpctl[0];
    wire [31:0] y;
    tnca_fmax_fma #(.CUTS(4'b1010), .SHIFT(1), .XLS_ALIGN(0), .UNITP(1), .X1R(X1R)) u_fma_x (
        .clk(clk), .rst_n(rst_n), .a(a_l), .b(b_l), .c(fc), .sub_c(f_sub), .mul_only(f_mul), .ftz(ftz_i), .a_u(fa), .sel_u(sel_u),
        .a_pre(a_pre), .b_pre(b_pre), .c_pre(c_pre), .ctl_pre(ctl_pre[3:0]), .ctl_en(ctl_en), .ctl_chk(fpctl[3:0]), .c_l(c_l),
        .acc_a(acc_a), .acc_c(acc_c), .red(red), .y(y));
    always @(posedge clk) o_y <= y;
endmodule
