//==============================================================================
// tnca_fmax_x1 -- stage A + B of the binary32 FMA with the operand decode moved in front of the operand register (R42 clk3v, CLKFIX2 bit 16)
//
// The function is tnca_fmax_alignp(p_d, c, sub_c, mul_only, ftz), p_d = sel_u ? tnca_fmax_unitp(a_u, ftz) : tnca_fmax_mul(a, b, ftz), with
// the operand selects of tnca_vector_fpu (UNITP 1) inside: bit for bit the same 150-bit FmaAligned word. Zero cycles: the registers added here
// load, every cycle and from the same value, exactly what the operand registers x_va_f / x_vb_f / x_vc_f load (the R stage's `of_v*`), so
// what they hold is a function of those registers' contents (checked in simulation by tnca_vector_fpu).
//
// Why: the vector FPU's first stage was the longest path of the tile screen (17 logic levels, 5.98 ns at a 5.6 ns target, the
// "multiplier stage"). Its worst paths ran operand exponent -> zero detect -> hidden bit -> the two DSP48E2 -> product select / shift ->
// unit-product select -> swap select -> staged right shifter, and operand exponent -> three carry chains -> shift amount -> shifter.
//   1. The decode of each lane operand (exponent zero, fraction zero, exponent all ones: 9 bits per lane) and the multiplier operand
//      registers {hidden bit, fraction} are registered in R (`*_pre` is the operand register's D input); the registers of the multiplier
//      operands sit in this module with the multiplier so that the DSP48E2 can take them as its A and B registers. They have a
//      synchronous reset so that synthesis cannot merge them with x_va_f / x_vb_f (which feed other logic).
//   2. The lane controls (vf.add select, vf.mul select, subtract, mul-only) are private copies of x_fpctl (same load enable).
//   3. The exponent chain is computed in parallel instead of in series: the two signed differences from one three-operand sum each, the
//      shift amount clamped on both and selected by the sign; shift select and exponent field early, from the flags.
//   4. After the DSP the product mantissa passes ONE four-way select (product << 0, << 1, << 2 or the "early" operand) instead of the zero /
//      double-shift select, the unit-product select and the swap select in series: the select code and the early operand (c, or the unit
//      product, or zero) do not depend on the product.
// A reduction level takes its operands from the accumulator (acc_a, acc_c) through the same selects as before; their flags are decoded
// combinationally here.
//==============================================================================
`default_nettype none
module tnca_fmax_x1 #(
    // X1K 1 (CLKFIX2 bit 18): the multiplier path's exponent sum e_a + e_b is also registered in R (kab_m_q) and the unit-product path takes e_a + 127 - (e_c + 127) = e_a - e_c
    // (the constants cancel), so the exponent chain starts from one operand mux and one carry chain instead of a mux, an adder and a three-operand carry chain
    parameter X1K = 0,
    // X1F 1 (CLKFIX2 bit 19): the multiplier operand registers are plain fabric flip-flops (dont_touch, no DSP48E2 A / B register), so that placement can put them between the VRF's
    // block RAMs and the DSP columns instead of at the DSP: the hidden-bit decode in R and the DSP path in X share the long wire
    parameter X1F = 0
) (
    input  wire         clk,
    input  wire         rst_n,
    // the operand registers' D inputs (R stage) and the load enable of x_fpctl
    input  wire [31:0]  a_pre,
    input  wire [31:0]  b_pre,
    input  wire [31:0]  c_pre,
    input  wire [3:0]   ctl_pre,        // r_fpctl[3:0] = {vf.mul (ignore the addend), subtract the addend, vf.mul (addend zero), vf.add / vf.sub}
    input  wire         ctl_en,         // !stall_front
    input  wire [3:0]   ctl_chk,        // x_fpctl[3:0], read by the simulation check only
    // the operand registers' contents (lane slices of x_va_f, x_vb_f, x_vc_f)
    input  wire [31:0]  a_l,
    input  wire [31:0]  b_l,
    input  wire [31:0]  c_l,
    // reduction operands (acc[2i], acc[2i+1]) and the reduction select
    input  wire [31:0]  acc_a,
    input  wire [31:0]  acc_c,
    input  wire         red,
    input  wire         mod8_pre,       // r_mod[8] (the FTZ bit of the instruction in R); the lane keeps a private copy (below)
    input  wire         red_ftz,        // red_mod[8]: the FTZ bit latched at the start of a reduction
    input  wire         ftz_chk,        // the unit's ftz (red ? red_mod[8] : x_mod[8]), read by the simulation check only
    output wire [149:0] out
);
    // ---- R-stage decode (registered every cycle, like the operand registers)
    wire [7:0]  pa_e = a_pre[30:23], pb_e = b_pre[30:23], pc_e = c_pre[30:23];
    wire [22:0] pa_f = a_pre[22:0],  pb_f = b_pre[22:0],  pc_f = c_pre[22:0];
    wire [23:0] ma_r, mb_r;                       // multiplier operands {~e0, fraction}
    generate
        if (X1F != 0) begin : g_mf
            (* dont_touch = "true" *) reg [23:0] ma_f, mb_f;
            always @(posedge clk) begin ma_f <= {(pa_e != 8'd0), pa_f}; mb_f <= {(pb_e != 8'd0), pb_f}; end
            assign ma_r = ma_f; assign mb_r = mb_f;
        end else begin : g_md
            reg [23:0] ma_d, mb_d;                // synchronous reset: no merge with x_va_f / x_vb_f, absorbed as the DSP48E2 A / B registers
            always @(posedge clk)
                if (!rst_n) begin ma_d <= 24'd0; mb_d <= 24'd0; end
                else begin ma_d <= {(pa_e != 8'd0), pa_f}; mb_d <= {(pb_e != 8'd0), pb_f}; end
            assign ma_r = ma_d; assign mb_r = mb_d;
        end
    endgenerate
    reg         a_e0_q, a_fz_q, a_ff_q, b_e0_q, b_fz_q, b_ff_q, c_e0_q, c_fz_q, c_ff_q;
    always @(posedge clk) begin
        a_e0_q <= (pa_e == 8'd0); a_fz_q <= (pa_f == 23'd0); a_ff_q <= (pa_e == 8'hff);
        b_e0_q <= (pb_e == 8'd0); b_fz_q <= (pb_f == 23'd0); b_ff_q <= (pb_e == 8'hff);
        c_e0_q <= (pc_e == 8'd0); c_fz_q <= (pc_f == 23'd0); c_ff_q <= (pc_e == 8'hff);
    end
    // private copies of the lane's operands (the operand registers feed min / max, compare, convert and the SFU as well: 10 to 47 loads, nets of 0.5 to 1.7 ns in
    // the tile screen); loaded like x_va_f / x_vb_f / x_vc_f (every cycle), dont_touch so that synthesis does not merge them back
    (* dont_touch = "true" *) reg [31:0] a_c, b_c, c_c;
    always @(posedge clk) begin a_c <= a_pre; b_c <= b_pre; c_c <= c_pre; end
    reg [8:0] kab_m_q;                            // X1K: e_a + e_b of the multiplier path
    always @(posedge clk) kab_m_q <= {1'b0, pa_e} + {1'b0, pb_e};
    // copies of x_fpctl[0], [1], [2], [3], loaded every cycle without the load enable (the enable is the stall decision: 64 more loads on its net). They equal x_fpctl in
    // every cycle an instruction enters X; in a stalled cycle x_fpctl holds and the copies follow R, which only changes what the stage computes for the bubble in X (never used)
    (* dont_touch = "true" *) reg add_q, mul_q, sub_q, monly_q, mod8_q;   // dont_touch: without the load enable the 16 lanes' copies are identical registers and would be merged
    always @(posedge clk)
        {monly_q, sub_q, mul_q, add_q} <= ctl_pre;
    always @(posedge clk)
        mod8_q <= mod8_pre;
    wire ftz = red ? red_ftz : mod8_q;            // the unit's ftz without a 128-load net (the shared x_mod[8] -> select net was 1.4 ns)

`ifndef SYNTHESIS
    // the registers above hold what the operand registers hold (same D input, same enable); not checked in the two cycles after a reset
    reg arm1, arm2, en_q;
    always @(posedge clk) begin
        arm1 <= rst_n; arm2 <= arm1; en_q <= ctl_en;
        if (arm2 && rst_n) begin
            if ({a_c, b_c, c_c} !== {a_l, b_l, c_l})
                $display("FAIL tnca_fmax_x1 assert @%0t: the private operand copies differ from the operand registers", $time);
            if ({ma_r, mb_r} !== {(a_l[30:23] != 8'd0), a_l[22:0], (b_l[30:23] != 8'd0), b_l[22:0]})
                $display("FAIL tnca_fmax_x1 assert @%0t: the multiplier operand registers differ from the operand registers (a %h b %h)", $time, a_l, b_l);
            if ({a_e0_q, a_fz_q, a_ff_q, b_e0_q, b_fz_q, b_ff_q, c_e0_q, c_fz_q, c_ff_q} !==
                {(a_l[30:23] == 8'd0), (a_l[22:0] == 23'd0), (a_l[30:23] == 8'hff), (b_l[30:23] == 8'd0), (b_l[22:0] == 23'd0), (b_l[30:23] == 8'hff),
                 (c_l[30:23] == 8'd0), (c_l[22:0] == 23'd0), (c_l[30:23] == 8'hff)})
                $display("FAIL tnca_fmax_x1 assert @%0t: the operand flag registers differ from the operand registers (a %h b %h c %h)", $time, a_l, b_l, c_l);
            if (en_q && ftz !== ftz_chk)
                $display("FAIL tnca_fmax_x1 assert @%0t: the lane's ftz %b differs from the unit's %b", $time, ftz, ftz_chk);
            if (en_q && {monly_q, sub_q, mul_q, add_q} !== ctl_chk)
                $display("FAIL tnca_fmax_x1 assert @%0t: the control copies differ from x_fpctl (%b against %b)", $time, {monly_q, sub_q, mul_q, add_q}, ctl_chk);
        end
    end
`endif

    wire f_sub  = ~red & sub_q;
    wire f_mul  = ~red & monly_q;                 // mul_only
    wire sel_u  = red | add_q;                    // the product is a * 1.0 (vf.add, vf.sub, reduction level)

    // ---- reduction operand flags
    wire acc_a_e0 = (acc_a[30:23] == 8'd0), acc_a_fz = (acc_a[22:0] == 23'd0), acc_a_ff = (acc_a[30:23] == 8'hff);
    wire acc_c_e0 = (acc_c[30:23] == 8'd0), acc_c_fz = (acc_c[22:0] == 23'd0), acc_c_ff = (acc_c[30:23] == 8'hff);

    // ---- product class: multiplier path (a_c * b_c) and unit-product path (a_u * 1.0, a_u = red ? acc_a : a_c)
    wire a_zero  = a_e0_q & (a_fz_q | ftz);
    wire b_zero  = b_e0_q & (b_fz_q | ftz);
    wire a_inf   = a_ff_q & a_fz_q,  b_inf = b_ff_q & b_fz_q;
    wire a_nan   = a_ff_q & ~a_fz_q, b_nan = b_ff_q & ~b_fz_q;
    wire m_zero  = a_zero | b_zero;
    wire itz     = (a_inf & b_zero) | (b_inf & a_zero);
    wire m_inf   = (a_inf | b_inf) & ~itz;
    wire m_nan   = a_nan | b_nan | itz;
    wire m_sp    = a_c[31] ^ b_c[31];
    wire [1:0] m_dbl = {1'b0, a_e0_q} + {1'b0, b_e0_q};

    wire        ua_e0 = red ? acc_a_e0 : a_e0_q;
    wire        ua_fz = red ? acc_a_fz : a_fz_q;
    wire        ua_ff = red ? acc_a_ff : a_ff_q;
    wire        ua_s  = red ? acc_a[31] : a_c[31];
    wire [7:0]  ua_e  = red ? acc_a[30:23] : a_c[30:23];
    wire [22:0] ua_f  = red ? acc_a[22:0] : a_c[22:0];
    wire u_zero  = ua_e0 & (ua_fz | ftz);
    wire u_inf   = ua_ff & ua_fz;
    wire u_nan   = ua_ff & ~ua_fz;

    wire p_zero = sel_u ? u_zero : m_zero;
    wire p_inf  = sel_u ? u_inf  : m_inf;
    wire p_nan  = sel_u ? u_nan  : m_nan;
    wire sp     = sel_u ? ua_s   : m_sp;
    wire [7:0] e1 = ua_e;                          // a's exponent for both paths (the multiplier path has red = 0, so ua_e = a_c's)
    wire [7:0] e2 = sel_u ? 8'd127 : b_c[30:23];

    // unit product mantissa: a_zero ? 0 : ({1'b0, {~e0, fa, 23'd0}} << e0)
    wire [46:0] pu_raw = {~ua_e0, ua_f, 23'd0};
    wire [47:0] pu     = u_zero ? 48'd0 : ({1'b0, pu_raw} << ua_e0);

    // ---- the addend: c = red ? acc_c : add ? b : mul ? 0 : c
    wire c_b   = ~red & add_q;
    wire c_0   = ~red & ~add_q & mul_q;
    wire [31:0] cc = red ? acc_c : (c_b ? b_c : (c_0 ? 32'd0 : c_c));
    wire c_e0 = red ? acc_c_e0 : (c_b ? b_e0_q : (c_0 ? 1'b1 : c_e0_q));
    wire c_fz = red ? acc_c_fz : (c_b ? b_fz_q : (c_0 ? 1'b1 : c_fz_q));
    wire c_ff = red ? acc_c_ff : (c_b ? b_ff_q : (c_0 ? 1'b0 : c_ff_q));
    wire sc   = cc[31] ^ f_sub;
    wire [7:0]  ec = cc[30:23];
    wire [22:0] fc = cc[22:0];
    wire c_zero = (c_e0 & (c_fz | ftz)) | f_mul;
    wire c_inf  = c_ff & c_fz & ~f_mul;
    wire c_nan  = c_ff & ~c_fz & ~f_mul;
    wire [23:0] mc = c_zero ? 24'd0 : (c_e0 ? {fc, 1'b0} : {1'b1, fc});

    // ---- exponent chain: kab = e1 + e2, kcb = ec + 127, dexp = kab - kcb, d_neg = (kab < kcb), shamt = min(|dexp|, 80)
    wire [11:0] d1, d2, xp;
    generate
        if (X1K != 0) begin : g_k
            // P1 = e_a + e_b (multiplier path, registered) or e_a (unit path: kab = e_a + 127 and kcb = e_c + 127 differ by e_a - e_c)
            wire [11:0] p1 = sel_u ? {4'b0, ua_e} : {3'b0, kab_m_q};
            assign d1 = p1 + {4'b1111, ~ec} + (sel_u ? 12'd1 : 12'd3970);                 // kab - kcb
            assign d2 = {4'b0, ec} + ~p1 + (sel_u ? 12'd1 : 12'd128);                      // kcb - kab
            assign xp = p1 + (sel_u ? 12'd3969 : 12'd3842);                                // kab - 254 (-127 or -254)
        end else begin : g_n
            wire [11:0] kab = {4'b0, e1} + {4'b0, e2};
            assign d1 = {4'b0, e1} + {4'b0, e2} + {4'b1111, ~ec} + 12'd3970;      // kab - (ec + 127)     (-(ec+127) = ~ec + 1 - 127)
            assign d2 = {4'b0, ec} + {4'b1111, ~e1} + {4'b1111, ~e2} + 12'd129;    // (ec + 127) - kab     (-e1 = ~e1 + 1, -e2 = ~e2 + 1)
            assign xp = kab - 12'd254;
        end
    endgenerate
    wire d_neg = d1[11];
    // |dexp| > 80 shifts everything out: the staged shifter runs on the low seven bits unclamped and the result is gated at its end (small_sh 0, sticky = any bit of
    // the small operand), which is what a shift by exactly 80 gives in the clamped form of tnca_fmax_alignp
    // The shift amount, its saturation and the select of each shifter stage would be folded into every shifter bit's LUT (the sign then had 110 loads, 1.0 ns): four private
    // copies (dont_touch), one per twenty bits of the shifter; the swap select likewise in five copies (4 x 12 data bits, one for the exponent / sign fields)
    wire sat1 = (d1[8:0] > 9'd80), sat2 = (d2[8:0] > 9'd80);
    wire [6:0] shamt_g [0:3];
    wire [3:0] sat_g;
    wire [4:0] sc_g;
    genvar hi;
    generate
        for (hi = 0; hi < 4; hi = hi + 1) begin : g_sh
            (* dont_touch = "true" *) tnca_x1_shamt u_sh (.d_neg(d_neg), .d1(d1[6:0]), .d2(d2[6:0]), .sat1(sat1), .sat2(sat2), .shamt(shamt_g[hi]), .sat(sat_g[hi]));
        end
        for (hi = 0; hi < 5; hi = hi + 1) begin : g_sc
            (* dont_touch = "true" *) tnca_x1_shc u_sc (.d_neg(d_neg), .c_zero(c_zero), .p_zero(p_zero), .sc(sc_g[hi]));
        end
    endgenerate
    wire [6:0] shamt = shamt_g[0];
    wire sat = sat_g[0];
    wire shift_c = sc_g[4];

    wire [11:0] xc = {4'b0, ec} - 12'd127;
    wire [11:0] exp_common = shift_c ? xp : xc;
    wire s_big   = shift_c ? sp : sc;
    wire s_small = shift_c ? sc : sp;
    wire inf_minus_inf = p_inf & c_inf & (sp != sc);
    wire nan_res  = p_nan | c_nan | inf_minus_inf;
    wire inf_res  = p_inf | c_inf;
    wire inf_sign = p_inf ? sp : sc;

    // ---- the multiplier (operands are the registers above) and the four-way select of the product mantissa
    wire [47:0] raw = ma_r * mb_r;
    wire [49:0] raw_x = {raw, 2'b00};              // raw_x[i + 2] = raw[i]; indexes below 0 read zero
    wire [47:0] c48 = {1'b0, mc, 23'd0};
    // small operand = shift_c ? c48 : pm,  big operand = shift_c ? pm : c48,  pm = sel_u ? pu : (p_zero ? 0 : raw << m_dbl)
    wire pm_early  = sel_u | p_zero;
    wire [47:0] pu_g  = sel_u ? pu : 48'd0;
    reg  [47:0] small48, big_hi;
    integer k;
    always @(*) begin
        for (k = 0; k < 48; k = k + 1) begin : l_k
            reg scg; reg [1:0] smc, bgc; reg sm_e, bg_e;
            scg = sc_g[k / 12];
            smc = (scg | pm_early) ? 2'd3 : m_dbl;
            bgc = (~scg | pm_early) ? 2'd3 : m_dbl;
            sm_e = scg ? c48[k] : pu_g[k];
            bg_e = scg ? pu_g[k] : c48[k];
            case (smc)
            2'd0: small48[k] = raw_x[k + 2];
            2'd1: small48[k] = raw_x[k + 1];
            2'd2: small48[k] = raw_x[k];
            default: small48[k] = sm_e;
            endcase
            case (bgc)
            2'd0: big_hi[k] = raw_x[k + 2];
            2'd1: big_hi[k] = raw_x[k + 1];
            2'd2: big_hi[k] = raw_x[k];
            default: big_hi[k] = bg_e;
            endcase
        end
    end

    // staged right shift of {small48, 32'b0} by shamt (0..80), the dropped bits OR-ed into sticky as they go (as tnca_fmax_alignp); the select of every stage comes from the
    // private copy of the twenty-bit group it drives
    wire [79:0] v0 = {small48, 32'd0};
    wire [79:0] v0s = v0 >> 64;
    wire [79:0] v1;
    wire [79:0] v1s = v1 >> 32;
    wire [79:0] v2;
    wire [79:0] v2s = v2 >> 16;
    wire [79:0] v3;
    wire [79:0] v3s = v3 >> 8;
    wire [79:0] v4;
    wire [79:0] v4s = v4 >> 4;
    wire [79:0] v5;
    wire [79:0] v5s = v5 >> 2;
    wire [79:0] v6;
    wire [79:0] v6s = v6 >> 1;
    wire [79:0] v7;
    genvar gv;
    generate
        for (gv = 0; gv < 4; gv = gv + 1) begin : g_shift
            assign v1[20*gv +: 20] = shamt_g[gv][6] ? v0s[20*gv +: 20] : v0[20*gv +: 20];
            assign v2[20*gv +: 20] = shamt_g[gv][5] ? v1s[20*gv +: 20] : v1[20*gv +: 20];
            assign v3[20*gv +: 20] = shamt_g[gv][4] ? v2s[20*gv +: 20] : v2[20*gv +: 20];
            assign v4[20*gv +: 20] = shamt_g[gv][3] ? v3s[20*gv +: 20] : v3[20*gv +: 20];
            assign v5[20*gv +: 20] = shamt_g[gv][2] ? v4s[20*gv +: 20] : v4[20*gv +: 20];
            assign v6[20*gv +: 20] = shamt_g[gv][1] ? v5s[20*gv +: 20] : v5[20*gv +: 20];
            assign v7[20*gv +: 20] = shamt_g[gv][0] ? v6s[20*gv +: 20] : v6[20*gv +: 20];
        end
    endgenerate
    wire        l6 = shamt[6] & (|v0[63:0]);
    wire        l5 = shamt[5] & (|v1[31:0]);
    wire        l4 = shamt[4] & (|v2[15:0]);
    wire        l3 = shamt[3] & (|v3[7:0]);
    wire        l2 = shamt[2] & (|v4[3:0]);
    wire        l1 = shamt[1] & (|v5[1:0]);
    wire        l0 = shamt[0] & v6[0];
    wire        sticky_al = sat ? (|small48) : (l6 | l5 | l4 | l3 | l2 | l1 | l0);
    wire [79:0] small_sh;
    generate
        for (gv = 0; gv < 4; gv = gv + 1) begin : g_out
            assign small_sh[20*gv +: 20] = sat_g[gv] ? 20'd0 : v7[20*gv +: 20];
        end
    endgenerate

    assign out = {small_sh, big_hi, sticky_al, s_big, s_small, sp, sc, exp_common,
                  nan_res, inf_res, inf_sign, f_mul, ftz};
endmodule
`default_nettype wire

//==============================================================================
// tnca_x1_shamt -- one private copy of tnca_fmax_x1's shift amount and saturation (R42 clk3v), instantiated with dont_touch
//==============================================================================
`default_nettype none
module tnca_x1_shamt (
    input  wire       d_neg,
    input  wire [6:0] d1,
    input  wire [6:0] d2,
    input  wire       sat1,
    input  wire       sat2,
    output wire [6:0] shamt,
    output wire       sat
);
    assign shamt = d_neg ? d2 : d1;
    assign sat   = d_neg ? sat2 : sat1;
endmodule
`default_nettype wire

//==============================================================================
// tnca_x1_shc -- one private copy of tnca_fmax_x1's swap select (R42 clk3v), instantiated with dont_touch
//==============================================================================
`default_nettype none
module tnca_x1_shc (
    input  wire d_neg,
    input  wire c_zero,
    input  wire p_zero,
    output wire sc
);
    assign sc = c_zero ? 1'b1 : (p_zero ? 1'b0 : ~d_neg);
endmodule
`default_nettype wire
