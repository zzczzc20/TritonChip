// x1_miter (R42 clk3v): tnca_fmax_fma X1R 1 (stage A + B = tnca_fmax_x1) against tnca_fmax_fma X1R 0 (tnca_fmax_mul + tnca_fmax_unitp + tnca_fmax_alignp),
// both UNITP 1, CUTS 4'b1010, driven by the model of the vector FPU's lane: the operand registers load a_pre / b_pre / c_pre every cycle, x_fpctl loads
// ctl_pre when ctl_en, the old stage takes the operand selects of tnca_vector_fpu (fa / fb / fc, sel_u, f_sub, f_mul). Compares the 150-bit FmaAligned word
// of the two (stage output, combinational) and the result y (two cycles later) every cycle.
module x1_miter #(parameter X1RV = 1, parameter X1FV = 0) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire [31:0] a_pre, b_pre, c_pre,
    input  wire [4:0]  ctl_pre,
    input  wire        ctl_en,
    input  wire [31:0] acc_a, acc_c,
    input  wire        red,
    input  wire        mod8_pre,
    input  wire        red_ftz,
    output wire [149:0] al_ref, al_new,
    output wire [31:0]  y_ref, y_new
);
    reg [31:0] a_l, b_l, c_l;
    reg [4:0]  fpctl;
    reg        mod8;
    always @(posedge clk) begin
        a_l <= a_pre; b_l <= b_pre; c_l <= c_pre;
        if (ctl_en) begin fpctl <= ctl_pre; mod8 <= mod8_pre; end
    end
    wire ftz = red ? red_ftz : mod8;
    // the vector FPU's operand selects (tnca_vector_fpu, FMA operand selection)
    wire [31:0] fa = red ? acc_a : a_l;
    wire [31:0] fc = red ? acc_c : (fpctl[0] ? b_l : (fpctl[1] ? 32'd0 : c_l));
    wire f_sub = red ? 1'b0 : fpctl[2];
    wire f_mul = red ? 1'b0 : fpctl[3];
    wire sel_u = red | fpctl[0];

    tnca_fmax_fma #(.CUTS(4'b1010), .SHIFT(1), .XLS_ALIGN(0), .UNITP(1), .X1R(0)) u_old (
        .clk(clk), .rst_n(rst_n), .a(a_l), .b(b_l), .c(fc), .sub_c(f_sub), .mul_only(f_mul), .ftz(ftz), .a_u(fa), .sel_u(sel_u), .y(y_ref));
    tnca_fmax_fma #(.CUTS(4'b1010), .SHIFT(1), .XLS_ALIGN(0), .UNITP(1), .X1R(X1RV), .X1F(X1FV)) u_new (
        .clk(clk), .rst_n(rst_n), .a(a_l), .b(b_l), .c(fc), .sub_c(f_sub), .mul_only(f_mul), .ftz(ftz), .a_u(fa), .sel_u(sel_u),
        .a_pre(a_pre), .b_pre(b_pre), .c_pre(c_pre), .ctl_pre(ctl_pre[3:0]), .ctl_en(ctl_en), .ctl_chk(fpctl[3:0]), .c_l(c_l),
        .acc_a(acc_a), .acc_c(acc_c), .red(red), .mod8_pre(mod8_pre), .red_ftz(red_ftz), .y(y_new));
    assign al_ref = u_old.al_d;
    assign al_new = u_new.al_d;
endmodule
