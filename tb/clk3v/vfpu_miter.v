// vfpu_miter (R42 clk3v): tnca_vector_fpu at the image parameters (FP_LAT 2, FMA_IMPL 465, FCUTS 4'b1010, UNITP 1, CVT2 1, SFUX 1) with X1R 1 and CVTL 1 against the same unit with
// both 0, driven by one model of the core's R/X registers: the operand registers load pa / pb / pc every cycle, the instruction registers (major, func, mod, x_fpctl) load the
// R stage's values when `en`. Compares every output of the two units every cycle.
module vfpu_miter #(parameter X1RV = 1, parameter CVTBV = 1) (
    input  wire         clk,
    input  wire         rst_n,
    input  wire [511:0] pa, pb, pc,
    input  wire [7:0]   r_major, r_func,
    input  wire [9:0]   r_mod,
    input  wire [4:0]   r_fpctl,
    input  wire         en,
    input  wire [15:0]  mask,
    input  wire         start,
    input  wire         cmp_vres,       // compare vres this cycle (the slot's instruction entered X when `en` was set two edges ago)
    output wire         ok,
    output wire [8:0]   okv,        // per-output equality: is_multicycle, busy, red_busy, done, vres, sres, pres, mc_sres, mc_vres
    output wire [511:0] vres_ref, vres_new
);
    reg [511:0] va, vb, vc;
    reg [7:0] major, func; reg [9:0] mod; reg [4:0] fpctl;
    always @(posedge clk) begin
        va <= pa; vb <= pb; vc <= pc;
        if (en) begin major <= r_major; func <= r_func; mod <= r_mod; fpctl <= r_fpctl; end
    end
    wire mc0, mc1, b0, b1, rb0, rb1, d0, d1;
    wire [511:0] vr0, vr1, mv0, mv1; wire [63:0] sr0, sr1, ms0, ms1; wire [15:0] pr0, pr1;
    tnca_vector_fpu #(.VLEN(16), .ELEN(32), .LW(4), .FP_LAT(2), .FMA_IMPL(465), .FCUTS(4'b1010), .FOREG(0), .CVTP(0), .SFUX(1), .UNITP(1), .CVT2(1), .X1R(0), .CVTL(0),
                      .SFU_LAT(6), .SFU_LANES(1), .HAS_SFU(1)) u_ref (
        .clk(clk), .rst_n(rst_n), .major(major), .func(func), .mod(mod), .mask(mask), .va(va), .vb(vb), .vc(vc), .fpctl(fpctl),
        .is_multicycle(mc0), .start(start), .busy(b0), .red_busy_o(rb0), .done(d0), .vres(vr0), .sres(sr0), .pres(pr0), .mc_sres(ms0), .mc_vres(mv0));
    tnca_vector_fpu #(.VLEN(16), .ELEN(32), .LW(4), .FP_LAT(2), .FMA_IMPL(465), .FCUTS(4'b1010), .FOREG(0), .CVTP(0), .SFUX(1), .UNITP(1), .CVT2(1), .X1R(X1RV), .CVTL(1), .CVTB(CVTBV),
                      .SFU_LAT(6), .SFU_LANES(1), .HAS_SFU(1)) u_new (
        .clk(clk), .rst_n(rst_n), .major(major), .func(func), .mod(mod), .mask(mask), .va(va), .vb(vb), .vc(vc), .fpctl(fpctl),
        .pa(pa), .pb(pb), .pc(pc), .pfpctl(r_fpctl), .pmod(r_mod), .pfunc(r_func), .pctl_en(en),
        .is_multicycle(mc1), .start(start), .busy(b1), .red_busy_o(rb1), .done(d1), .vres(vr1), .sres(sr1), .pres(pr1), .mc_sres(ms1), .mc_vres(mv1));
    assign vres_ref = vr0; assign vres_new = vr1;
    assign okv = {(mc0 == mc1), (b0 == b1), (rb0 == rb1), (d0 == d1), (!cmp_vres || vr0 == vr1), (sr0 == sr1), (pr0 == pr1), (ms0 == ms1), (mv0 == mv1)};
    assign ok = (mc0 == mc1) && (b0 == b1) && (rb0 == rb1) && (d0 == d1) && (!cmp_vres || vr0 == vr1) && (sr0 == sr1) && (pr0 == pr1) && (ms0 == ms1) && (mv0 == mv1);
endmodule
