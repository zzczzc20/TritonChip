//==============================================================================
// tnca_vector_fpu -- VLEN-lane binary32 unit
//
// Covers ISA major 0x11 (vector FP), 0x12 (convert, including the five-format
// float-to-float conversion of sec 8.4), the FP subset of 0x15 (reduction)
// and 0x16 (SFU).
//
// Every arithmetic result goes through tnca_fp32_fma, so there is exactly one
// rounding implementation in the core:
//     vf.add a,b  ->  fma(a, 1.0, b)          (a*1.0 is exact)
//     vf.sub a,b  ->  fma(a, 1.0, -b)
//     vf.mul a,b  ->  fma(a, b, -) mul_only
//     vf.fma      ->  fma(a, b, c)
//
// LATENCY
// -------
// Every operation in this unit produces its result FP_LAT cycles after the
// operands are presented, reductions excepted. The latency is uniform on
// purpose: mixing one- and three-cycle results inside a single functional unit
// would push the difference into the core's writeback scheduler for no benefit,
// and the non-FMA paths (min/max, compare, convert) are cheap enough to delay.
//
// Reductions
// ----------
// vf.reduce.* is a LOG2(VLEN)-cycle sequential operation that folds the vector
// through lanes 0..VLEN/2-1 of the existing FMA array, one tree level per
// cycle. Building the tree out of 15 dedicated adders would be about a quarter
// more FP area for an operation that is not on the GEMM inner loop; the arch
// overview's own advice (sec 6.2) is to size the arithmetic after the register
// file, not before it.
//
// The fold is a balanced binary tree over lane index, which is what makes
// vf.reduce.add bit-reproducible as ISA sec 8.7 requires. Masked-off lanes are
// replaced by the operation's identity before the first level.
//==============================================================================
`include "tnca_defs.vh"

module tnca_vector_fpu #(
    parameter VLEN   = 16,
    parameter ELEN   = 32,
    parameter LW     = 4,            // log2(VLEN)
    parameter FP_LAT = 2,            // tnca_fp32_fma's latency: 2 or 3 (a generated instance each)
    parameter FMA_IMPL = 0,          // tnca_fp32_fma IMPL (R41 G2 FMA rebuild)
    parameter SFU_LANES      = 1,          // identical parallel SFU slices
    parameter SFU_LAT = 6,           // must match rtl/gen/tnca_sfu_*_xls.v
    // Follows the core's HAS_SFU. A build with the capability bit clear does
    // not instantiate the slice, so it does not pay ~60 k gates for logic its
    // decoder rejects.
    parameter HAS_SFU = 1,
    // R42 clk2 (tnca_core CLKFIX2 bits 3-5; the defaults give the unit exactly as before):
    //   FCUTS != 0  the FMA array is tnca_fmax_fma with these cuts (bit 0..3 = behind multiply, align, adders, select;
    //               popcount(FCUTS) = FP_LAT - FOREG, 4'b1010 is today's latency 2) instead of tnca_fp32_fma
    //   FOREG 1     the FMA array's result is registered once more (fma_yo): FP_LAT counts that register
    parameter [3:0] FCUTS = 4'b0000,
    parameter       FOREG = 0,
    //   CVTP 1      vf.cvt.fmt runs through the XLS-pipelined converter (tnca_cvt_xls: three register stages and an output flop, 16
    //               lanes) instead of the combinational one: four cycles after cvt_x, so FP_LAT cycles after the operands when
    //               FP_LAT = 5; the unit's result mux takes the converter's output flop at that cycle (needs FP_LAT = 5)
    parameter       CVTP  = 0,
    //   SFUX 1      the SFU's operand select is registered (tnca_sfu XREG): one more cycle per SFU pass
    parameter       SFUX  = 0,
    //   UNITP 1     the FMA's multiplier takes the operand registers a and b as they are; vf.add, vf.sub and the reduction levels take
    //               their product (x * 1.0) from tnca_fmax_unitp and a select behind the multiplier (tnca_fmax_fma UNITP; zero cycles;
    //               needs the area FMA stages: FCUTS 4'b1010 is used when no cut is asked for)
    //   CVT2 1      the converters run in two stages from the instruction's own operands (tnca_cvt2_xls, tnca_cvt_int_p): two cycles of
    //               logic inside FP_LAT 2 instead of one behind a register (zero cycles; FP_LAT 2 only)
    parameter       UNITP = 0,
    parameter       CVT2  = 0,
    // R42 clk3v (CLKFIX2 bit 16; 0 = as it was):
    //   X1R 1 or 2  (2 = X1K, CLKFIX2 bit 18) the first FMA stage (multiplier, product select, alignment) is tnca_fmax_x1: the operand decode (hidden bit, zero / all-ones flags, multiplier
    //               operand registers for the DSP48E2, copies of x_fpctl) is registered in front of the operand registers from their D inputs pa / pb / pc /
    //               pfpctl (R stage), and the stage's logic is restructured (parallel exponent chain, one four-way select behind the multiplier). Zero cycles,
    //               the same FmaAligned word bit for bit; needs UNITP 1 and the area FMA stages with separate multiply and align (FMA_IMPL / 16 % 16 >= 8)
    parameter       X1R   = 0,
    parameter       X1F   = 0,    // CLKFIX2 bit 19 (with X1R): multiplier operand registers as fabric flip-flops (tnca_fmax_x1 X1F)
    //   CVTL 1      the float-to-float converters (tnca_cvt2_xls, as with CVT2) take private operand and mode registers loaded from the R stage's values (pa, pmod)
    //               instead of x_va_f / x_mod (47 loads, a 1.7 ns net to the converter in the tile screen), and their output goes into a register of their own
    //               (cvt_q) instead of through the delay line's select into dly_v[1]; the result select behind the registers picks cvt_q in the cycle the
    //               delay line would have been read (cvt_fmt_p[0]). Zero cycles; needs CVT2 1, CVTP 0, FP_LAT 2
    parameter       CVTL  = 0,
    //   CVTB 1      (with CVTL) the float-to-float converters are tnca_cvt2b_xls: the same function, stages and latency as tnca_cvt2_xls with the register boundary moved
    //               (CLKFIX2 bit 21); zero cycles
    parameter       CVTB  = 0
) (
    input  wire                     clk,
    input  wire                     rst_n,

    input  wire [7:0]               major,
    input  wire [7:0]               func,
    input  wire [9:0]               mod,
    input  wire [VLEN-1:0]          mask,
    input  wire [VLEN*ELEN-1:0]     va,
    input  wire [VLEN*ELEN-1:0]     vb,
    input  wire [VLEN*ELEN-1:0]     vc,

    // The FMA array's controls, decoded from the opcode one stage early (in
    // R) and registered with it, so they are flops here rather than a decode
    // of `major`/`func` -- which, at fan-out ~1500 across sixteen lanes'
    // operand muxes, was 2.3 ns in front of the FMA's first stage. Exactly
    // what the decode below the ports would compute from the same opcode
    // (tnca_core.v, r_fpctl):
    //   [0] func is vf.add/vf.sub        (operands a, 1.0, b)
    //   [1] func is vf.mul               (operands a, b, +0)
    //   [2] vf.sub or vf.fms             (negate the addend)
    //   [3] vf.mul                       (ignore the addend)
    //   [4] an FP reduction (is_red_mc); not read since R41 (red_active)
    input  wire [4:0]               fpctl,

    // X1R: the operand registers' D inputs (the R stage's operand values), r_fpctl and its load enable (!stall_front); not read with X1R 0
    input  wire [VLEN*ELEN-1:0]     pa,
    input  wire [VLEN*ELEN-1:0]     pb,
    input  wire [VLEN*ELEN-1:0]     pc,
    input  wire [4:0]               pfpctl,
    input  wire [9:0]               pmod,           // r_mod (CVTL: bits 5:0, X1R: bit 8), copied every cycle (see cvt_ml, tnca_fmax_x1 mod8_q)
    input  wire [7:0]               pfunc,          // r_func (CVTL), copied every cycle (see cvt_fl)
    input  wire                     pctl_en,

    // multi-cycle control (reductions only)
    output wire                     is_multicycle,
    input  wire                     start,         // issue pulse, 1 cycle
    output wire                     busy,
    output wire                     red_busy_o,    // the FMA array is folding a reduction
    output wire                     done,

    output reg  [VLEN*ELEN-1:0]     vres,
    output reg  [63:0]              sres,
    output reg  [VLEN-1:0]          pres,

    // Multicycle result, valid in the cycle `done` is asserted. It is a
    // separate port on purpose: vres/sres are muxed by the *current*
    // instruction's opcode, and by the time a reduction or an SFU pass
    // finishes the opcode inputs belong to whatever else has reached the
    // execute stage.
    output wire [63:0]              mc_sres,
    output wire [VLEN*ELEN-1:0]     mc_vres
);

    // the FMA array's own latency; FP_LAT also counts the optional output register
    localparam FL = FP_LAT - FOREG;

    localparam [31:0] FP_ONE   = 32'h3f800000;
    localparam [31:0] FP_PZERO = 32'h00000000;
    localparam [31:0] FP_NINF  = 32'hff800000;
    localparam [31:0] FP_PINF  = 32'h7f800000;

    integer i;
    genvar  g;

    wire [ELEN-1:0] a [0:VLEN-1];
    wire [ELEN-1:0] b [0:VLEN-1];
    wire [ELEN-1:0] c [0:VLEN-1];
    generate
        for (g = 0; g < VLEN; g = g + 1) begin : g_slice
            assign a[g] = va[g*ELEN +: ELEN];
            assign b[g] = vb[g*ELEN +: ELEN];
            assign c[g] = vc[g*ELEN +: ELEN];
        end
    endgenerate

    // Two multicycle families share this unit's completion port: FP
    // reductions, which fold through the FMA array, and the SFU, which has a
    // datapath of its own. They can never overlap -- one instruction is in
    // the execute stage at a time, and the core will not issue a second
    // multicycle op into a busy unit -- so they share `busy`, `done` and the
    // result port and differ only in which sequencer runs.
    //
    // Only FP reductions belong here. Integer reductions share major 0x15 but
    // run on tnca_vector_alu's tree; claiming them here would start the
    // sequencer and later retire a write to a stale destination.
    wire is_red_mc = (major == `TNCA_MAJ_RED) && (func >= `TNCA_RD_FADD);
    wire is_sfu_mc = (HAS_SFU != 0) && (major == `TNCA_MAJ_SFU);
    assign is_multicycle = is_red_mc | is_sfu_mc;

    // --------------------------------------------------------------------------
    // Reduction sequencer state. Level `lvl` folds 2^(LW-lvl) values into half.
    // --------------------------------------------------------------------------
    reg [ELEN-1:0] acc [0:VLEN-1];
    reg [LW-1:0]   lvl;
    reg [7:0]      red_func;
    reg [9:0]      red_mod;
    reg            red_busy, red_done;

    // Keyed on the reduction alone: an SFU pass must not hijack the FMA
    // operands, and `is_multicycle` now covers both families.
    //
    // And on red_busy alone, a flop (R41 Stage 2, F03). The fold presents its
    // first tree level the cycle after `start` -- red_busy is set together
    // with the capture of `acc` -- and whatever the array computes in the
    // cycle the reduction itself sits in X is never used: the FMA result of
    // that slot is not retired (out_from_fma is false for major 0x15), and the
    // sequencer reads fma_y only at rwait == FP_LAT, FP_LAT cycles after
    // operands it presented itself. Selecting the tree in that cycle or not
    // therefore changes no result and no cycle. R40 keyed the select on
    // red_busy | fpctl[4] (is_red_mc, registered from R; R39 on `start`):
    // the OR and its ~900-load net stood in front of every lane's operand
    // select, the head of the census's worst path (red_busy -> FMA stage 0).
    // fpctl[4] is still driven and is no longer read here.
    wire red_active = red_busy;

    // During a fold the instruction inputs belong to a later instruction, so
    // the rounding mode has to come from the latched copy.
    wire ftz = red_active ? red_mod[8] : mod[8];

    // Identity for the masked-off lanes.
    reg [ELEN-1:0] ident;
    always @(*) begin
        case (func)
        `TNCA_RD_FADD: ident = FP_PZERO;
        `TNCA_RD_FMAX: ident = FP_NINF;
        `TNCA_RD_FMIN: ident = FP_PINF;
        default:       ident = FP_PZERO;
        endcase
    end

    // --------------------------------------------------------------------------
    // FMA operand selection: lane ops, or a reduction tree level.
    // --------------------------------------------------------------------------

    reg [ELEN-1:0] fa [0:VLEN-1];
    reg [ELEN-1:0] fb [0:VLEN-1];
    reg [ELEN-1:0] fc [0:VLEN-1];
    reg            f_sub, f_mul;

    always @(*) begin
        f_sub = fpctl[2];
        f_mul = fpctl[3];

        for (i = 0; i < VLEN; i = i + 1) begin
            // default: lane arithmetic
            if (fpctl[0]) begin                 // vf.add / vf.sub
                fa[i] = a[i]; fb[i] = FP_ONE; fc[i] = b[i];
            end else if (fpctl[1]) begin        // vf.mul
                fa[i] = a[i]; fb[i] = b[i];   fc[i] = FP_PZERO;
            end else begin                      // vf.fma / vf.fms
                fa[i] = a[i]; fb[i] = b[i];   fc[i] = c[i];
            end
        end

        // A reduction level overrides lanes 0..VLEN/2-1 with tree operands.
        if (red_active) begin
            for (i = 0; i < VLEN; i = i + 1) begin
                fa[i] = acc[2*i % VLEN];
                fb[i] = FP_ONE;
                fc[i] = acc[(2*i + 1) % VLEN];
            end
            f_sub = 1'b0;
            f_mul = 1'b0;
        end
    end

    //--------------------------------------------------------------------------
    // vf.cvt.<src>.<dst> -- float to float across the five formats.
    //
    // One generated converter per lane, unpipelined. The pipelined sibling
    // exists (rtl/gen/tnca_cvt_xls.v) and is not what belongs here: this
    // unit's clock is set by its FMA at 115 gate levels and the convert chain
    // is 54, so a pipelined instance would add 253 flops per lane to buy
    // timing the unit has no way to use. Both are generated from the same
    // DSLX and both are checked against the same exact oracle by tb_cvt_xls.
    //
    // The result is combinational, so it joins the other non-FMA results on
    // the FP_LAT delay line below -- one stage in (timing-009). The FMA's
    // stages are now ~6 ns each and the converter in front of stage 0 was
    // 6.4 ns, three-quarters of it routing; its inputs are registered beside
    // stage 0 instead and its result enters at stage 1, which every FP_LAT
    // this unit supports (2 or 3) has. Same result, same cycle.
    //--------------------------------------------------------------------------
    reg [ELEN-1:0] cvt_x [0:VLEN-1];
    reg [5:0]      cvt_mod;
    reg            cvt_fmt;       // delay stage 0 holds a vf.cvt.fmt
    reg  [3:0]     cvt_fmt_p;     // R42 clk2 CVTP: cvt_fmt, delayed with the pipelined converter's four registers
    reg            cvt_int_p1;    // R42 clk2 CVTP: cvt_int one cycle later (the two-stage int converter's result is valid)
    always @(posedge clk) begin
        cvt_fmt_p  <= {cvt_fmt_p[2:0], cvt_fmt};
        cvt_int_p1 <= cvt_int;
    end
    always @(posedge clk) begin
        for (i = 0; i < VLEN; i = i + 1)
            cvt_x[i] <= a[i];
        cvt_mod <= mod[5:0];
        cvt_fmt <= rst_n && (major == `TNCA_MAJ_CVT) && (func == `TNCA_CVT_FMT);
        cvt_fn  <= func;
        cvt_int <= rst_n && (major == `TNCA_MAJ_CVT) && (func != `TNCA_CVT_FMT);
    end
    // R41 T2 round 5: the int <-> binary32 conversions join the delay line at
    // stage 1 too, computed from the registered inputs, like vf.cvt.fmt
    // (tile-0 screen: operand -> cvt -> dly_v[0], +0.690 ns). Same result,
    // same cycle; the bench check compares it with the stage-0 value.
    reg  [7:0]     cvt_fn;
    reg            cvt_int;       // delay stage 0 holds an int <-> f32 vf.cvt
    reg  [ELEN-1:0] cvt_l [0:VLEN-1];   // computed below, after cvt_int_f
    // R42 clk3v CVTL: private operand / mode / function registers of the converters, all loaded every cycle from the R stage's values (x_mod and x_func hold in a stalled
    // cycle, the copies follow R: only the bubble's conversion differs, never used; no extra load on the stall decision's net) and the converters' own output register
    (* dont_touch = "true" *) reg [ELEN-1:0] cvt_xl [0:VLEN-1];
    (* dont_touch = "true" *) reg [5:0]      cvt_ml [0:VLEN-1];
    (* dont_touch = "true" *) reg [7:0]      cvt_fl [0:VLEN-1];
    reg  [ELEN-1:0] cvt_q  [0:VLEN-1];
    generate
        for (g = 0; g < VLEN; g = g + 1) begin : g_fcvt
            if (CVTL != 0) begin : g_l
                if (FP_LAT != 2 || CVTP != 0 || CVT2 == 0) begin : g_bad
                    tnca_cvt2_xls u_bad (.CVTL_needs_FP_LAT_2_and_CVT2_without_CVTP(1'b1));
                end else if (CVTB != 0) begin : g_ok
                    tnca_cvt2b_xls u_cvt (
                        .clk(clk), .rst(!rst_n),
                        .src(cvt_ml[g][2:0]), .dst(cvt_ml[g][5:3]), .x(cvt_xl[g]),
                        .out(fcvt[g])
                    );
                end else begin : g_ok
                    tnca_cvt2_xls u_cvt (
                        .clk(clk), .rst(!rst_n),
                        .src(cvt_ml[g][2:0]), .dst(cvt_ml[g][5:3]), .x(cvt_xl[g]),
                        .out(fcvt[g])
                    );
                end
            end else if (CVT2 != 0) begin : g_2
                if (FP_LAT != 2 || CVTP != 0) begin : g_bad
                    tnca_cvt2_xls u_bad (.CVT2_needs_FP_LAT_2(1'b1));
                end else begin : g_ok
                    tnca_cvt2_xls u_cvt (
                        .clk(clk), .rst(!rst_n),
                        .src(mod[2:0]), .dst(mod[5:3]), .x(a[g]),
                        .out(fcvt[g])
                    );
                end
            end else if (CVTP != 0) begin : g_p
                if (FP_LAT != 5) begin : g_bad
                    tnca_cvt_xls u_bad (.CVTP_needs_FP_LAT_5(1'b1));
                end else begin : g_ok
                    tnca_cvt_xls u_cvt (
                        .clk(clk), .rst(!rst_n),
                        .src(cvt_mod[2:0]), .dst(cvt_mod[5:3]), .x(cvt_x[g]),
                        .out(fcvt[g])
                    );
                end
            end else begin : g_c
                tnca_cvt_comb_xls u_cvt (
                    .src(cvt_mod[2:0]), .dst(cvt_mod[5:3]), .x(cvt_x[g]),
                    .out(fcvt[g])
                );
            end
        end
    endgenerate

    generate
        if (X1R != 0 && (FCUTS == 4'b0000 || UNITP == 0)) begin : g_x1r_bad
            tnca_fmax_x1 u_bad (.X1R_needs_FCUTS_and_UNITP(1'b1));
        end
    endgenerate

    wire [ELEN-1:0] fma_y [0:VLEN-1];
    wire [ELEN-1:0] fma_yo [0:VLEN-1];   // R42 clk2 FOREG: fma_y through one more register (FP_LAT counts it)
    generate
        for (g = 0; g < VLEN; g = g + 1) begin : g_fma
            if (FCUTS != 4'b0000) begin : g_fx
                // R42 clk2: the area stages with the cuts FCUTS asked for (needs the area back end, FMA_IMPL / 16 % 16 != 0,
                // and, for a cut behind the multiplier, its separate multiply and align stages: FMA_IMPL / 16 % 16 >= 8)
                if (((FMA_IMPL / 16) % 16) == 0 || (FCUTS[0] && (((FMA_IMPL / 16) % 16) / 8) % 2 == 0)) begin : g_bad
                    tnca_fmax_fma u_bad (.FCUTS_needs_the_area_fma_stages(1'b1));
                end else begin : g_ok
                    tnca_fmax_fma #(.CUTS(FCUTS), .SHIFT(((((FMA_IMPL / 16) % 16)) / 4) % 2),
                                    .XLS_ALIGN((((((FMA_IMPL / 16) % 16)) / 8) % 2) ? 0 : 1), .UNITP(UNITP), .X1R(X1R), .X1F(X1F)) u_fma_x (
                        .clk(clk), .rst_n(rst_n),
                        .a((UNITP != 0) ? a[g] : fa[g]), .b((UNITP != 0) ? b[g] : fb[g]), .c(fc[g]),
                        .sub_c(f_sub), .mul_only(f_mul), .ftz(ftz),
                        .a_u(fa[g]), .sel_u(red_active || fpctl[0]),
                        .a_pre(pa[g*ELEN +: ELEN]), .b_pre(pb[g*ELEN +: ELEN]), .c_pre(pc[g*ELEN +: ELEN]), .ctl_pre(pfpctl[3:0]), .ctl_en(pctl_en),
                        .ctl_chk(fpctl[3:0]), .c_l(c[g]), .acc_a(acc[(2*g) % VLEN]), .acc_c(acc[(2*g+1) % VLEN]), .red(red_active), .mod8_pre(pmod[8]), .red_ftz(red_mod[8]),
                        .y(fma_y[g]));
                end
            end else begin : g_fl
                tnca_fp32_fma #(.LAT(FL), .IMPL(FMA_IMPL)) u_fma (
                    .clk(clk), .rst_n(rst_n),
                    .a(fa[g]), .b(fb[g]), .c(fc[g]),
                    .sub_c(f_sub), .mul_only(f_mul), .ftz(ftz),
                    .y(fma_y[g])
                );
            end
        end
    endgenerate

    generate
        for (g = 0; g < VLEN; g = g + 1) begin : g_fyo
            if (FOREG != 0) begin : g_r
                reg [ELEN-1:0] q;
                always @(posedge clk) q <= fma_y[g];
                assign fma_yo[g] = q;
            end else begin : g_n
                assign fma_yo[g] = fma_y[g];
            end
        end
    endgenerate

    // --------------------------------------------------------------------------
    // min / max, compare, neg / abs, convert
    // --------------------------------------------------------------------------
    function is_nan32; input [31:0] v;
        is_nan32 = (v[30:23] == 8'hff) && (v[22:0] != 23'd0);
    endfunction
    function is_zero32; input [31:0] v;
        is_zero32 = (v[30:0] == 31'd0);
    endfunction

    // Ordered "less than" on binary32 via the monotone integer mapping.
    function lt32; input [31:0] x; input [31:0] y;
        reg [31:0] mx, my;
        begin
            mx = x[31] ? (32'h80000000 - {1'b0, x[30:0]}) : (32'h80000000 + {1'b0, x[30:0]});
            my = y[31] ? (32'h80000000 - {1'b0, y[30:0]}) : (32'h80000000 + {1'b0, y[30:0]});
            lt32 = (mx < my);
        end
    endfunction

    reg [ELEN-1:0] mm  [0:VLEN-1];
    reg            cmpr[0:VLEN-1];
    // R41 T2 round 5: the int <-> binary32 conversion as a function, so the
    // same logic runs one stage later from the registered inputs (cvt_l).
    function [31:0] cvt_int_f;
        input [31:0] x;
        input [7:0]  fn;
        input [2:0]  rm;
        reg [7:0]  cexp;
        reg [23:0] cman;
        reg [63:0] cmag;
        reg [7:0]  csh;
        reg        cneg, cuns, rnd_inc;
        reg [63:0] cfrac_mask, cfrac, chalf;
        reg [31:0] iv, imag, inorm;
        reg [7:0]  ish, ie;
        reg [24:0] iman;
        reg        ig, ir, isk;
        integer    kk;
        begin
            cvt_int_f = 32'd0;
            if (fn == `TNCA_CVT_S32_F32 || fn == `TNCA_CVT_U32_F32) begin
                // integer -> binary32
                iv   = x;
                cneg = (fn == `TNCA_CVT_S32_F32) && iv[31];
                imag = cneg ? (~iv + 32'd1) : iv;
                if (imag == 32'd0) begin
                    cvt_int_f = 32'd0;
                end else begin
                    ish = 0;
                    for (kk = 0; kk < 32; kk = kk + 1)
                        if (imag[kk]) ish = kk[7:0];       // index of the MSB
                    ie = 127 + ish;
                    // left-align the magnitude so bit 31 is the MSB
                    inorm = imag << (31 - ish);
                    iman  = {1'b0, inorm[31:8]};           // 24 significant bits
                    ig    = inorm[7];
                    isk   = |inorm[6:0];
                    ir    = ig & (isk | iman[0]);
                    iman  = iman + {24'd0, ir};
                    if (iman[24]) begin
                        iman = iman >> 1;
                        ie   = ie + 1;
                    end
                    cvt_int_f = {cneg, ie, iman[22:0]};
                end
            end else begin
                // binary32 -> integer (ISA sec 8.4): round by rm,
                // saturate out-of-range values to the integer extremes,
                // NaN -> 0. An unsigned result below zero saturates to 0.
                cexp = x[30:23];
                cman = {1'b1, x[22:0]};
                cneg = x[31];
                cuns = (fn == `TNCA_CVT_F32_U32);
                cfrac = 64'd0;
                if (is_nan32(x)) begin
                    cvt_int_f = 32'd0;
                end else if (cexp < 8'd127) begin
                    // |x| < 1: only the rounding mode can make it +-1
                    case (rm)
                    `TNCA_RND_RNE: rnd_inc = (cexp == 8'd126) && (x[22:0] != 23'd0); // |x| > 0.5
                    `TNCA_RND_RMI: rnd_inc = cneg  && (x[30:0] != 31'd0);
                    `TNCA_RND_RPI: rnd_inc = !cneg && (x[30:0] != 31'd0);
                    default:       rnd_inc = 1'b0;                          // toward zero
                    endcase
                    cvt_int_f = !rnd_inc ? 32'd0 :
                             (cneg ? (cuns ? 32'd0 : 32'hffffffff) : 32'd1);
                end else if (cexp >= (cuns ? 8'd159 : 8'd158)) begin
                    // |x| >= 2^31 (signed) or 2^32 (unsigned), and infinities
                    cvt_int_f = cuns ? (cneg ? 32'd0 : 32'hffffffff)
                                  : (cneg ? 32'h80000000 : 32'h7fffffff);
                end else begin
                    // 1 <= |x| < 2^32: |x| = {cman, 8'b0} / 2^csh with
                    // csh = 158 - cexp in [0, 31], never negative or wrapped.
                    csh   = 8'd158 - cexp;
                    cmag  = {32'd0, cman, 8'd0} >> csh[4:0];
                    cfrac_mask = (64'd1 << csh[4:0]) - 64'd1;
                    cfrac = {32'd0, cman, 8'd0} & cfrac_mask;
                    chalf = (csh[4:0] == 5'd0) ? 64'd0 : (64'd1 << (csh[4:0] - 5'd1));
                    case (rm)
                    `TNCA_RND_RNE: rnd_inc = (csh[4:0] != 5'd0) &&
                                             ((cfrac > chalf) || ((cfrac == chalf) && cmag[0]));
                    `TNCA_RND_RMI: rnd_inc = cneg  && (cfrac != 64'd0);
                    `TNCA_RND_RPI: rnd_inc = !cneg && (cfrac != 64'd0);
                    default:       rnd_inc = 1'b0;
                    endcase
                    cmag = cmag + {63'd0, rnd_inc};
                    if (!cuns) begin
                        // cmag <= 2^31: -2^31 is exact, +2^31 saturates
                        cvt_int_f = cneg ? (~cmag[31:0] + 32'd1) :
                                 (cmag > 64'd2147483647) ? 32'h7fffffff : cmag[31:0];
                    end else begin
                        cvt_int_f = cneg ? 32'd0 :
                                 (cmag > 64'd4294967295) ? 32'hffffffff : cmag[31:0];
                    end
                end
            end
        end
    endfunction

    // R42 area: FMA_IMPL / 256 odd selects tnca_cvt_int (the same function, guard and sticky bit instead of 64-bit fraction
    // compares; compared with cvt_int_f over every input word, function and rounding mode: tb/area/fast/cvt_int_miter)
    localparam CVT_AREA = (FMA_IMPL / 256) % 2;
    generate
        if (CVTP != 0 && CVT_AREA == 0) begin : g_cvtp_bad
            tnca_cvt_int_p u_bad (.CVTP_needs_the_area_converter(1'b1));
        end
    endgenerate
    wire [ELEN-1:0] cvt_n [0:VLEN-1];
    generate
        if (CVT_AREA != 0) begin : g_cvt_area
            for (g = 0; g < VLEN; g = g + 1) begin : g_c
                if (CVT2 != 0 && CVTL != 0) begin : g_2l
                    // R42 clk3v CVTL: the same from the private operand / function / mode registers
                    tnca_cvt_int_p #(.REG(1)) u_cvt_int (.clk(clk), .x(cvt_xl[g]), .fn(cvt_fl[g]), .rm(cvt_ml[g][2:0]), .y(cvt_n[g]));
                end else if (CVT2 != 0) begin : g_2
                    // R42 clk2 CVT2: the same two stages from the operands of the instruction itself, y valid one cycle after them
                    tnca_cvt_int_p #(.REG(1)) u_cvt_int (.clk(clk), .x(a[g]), .fn(func), .rm(mod[2:0]), .y(cvt_n[g]));
                end else if (CVTP != 0) begin : g_p
                    // R42 clk2 CVTP: the two-stage conversion (tnca_cvt_int_p): y is valid one cycle after cvt_x
                    tnca_cvt_int_p #(.REG(1)) u_cvt_int (.clk(clk), .x(cvt_x[g]), .fn(cvt_fn), .rm(cvt_mod[2:0]), .y(cvt_n[g]));
                end else begin : g_n
                    tnca_cvt_int u_cvt_int (.x(cvt_x[g]), .fn(cvt_fn), .rm(cvt_mod[2:0]), .y(cvt_n[g]));
                end
            end
        end else begin : g_cvt_gen
            for (g = 0; g < VLEN; g = g + 1) begin : g_c
                assign cvt_n[g] = {ELEN{1'b0}};
            end
        end
    endgenerate

    integer cl;
    always @(*)
        for (cl = 0; cl < VLEN; cl = cl + 1)
            cvt_l[cl] = (CVT_AREA != 0) ? cvt_n[cl] : cvt_int_f(cvt_x[cl], cvt_fn, cvt_mod[2:0]);

    reg [ELEN-1:0] cvt [0:VLEN-1];
    wire [ELEN-1:0] fcvt[0:VLEN-1];
    integer cq;
    always @(posedge clk) begin
        for (cq = 0; cq < VLEN; cq = cq + 1) begin
            cvt_xl[cq] <= pa[cq*ELEN +: ELEN];
            cvt_ml[cq] <= pmod[5:0]; cvt_fl[cq] <= pfunc;
            cvt_q[cq]  <= fcvt[cq];
        end
    end
`ifndef SYNTHESIS
    // CVTL: the private registers hold what x_va_f, x_mod and x_func hold in every cycle an instruction entered X (not checked in the two cycles after a reset)
    reg cvt_arm1, cvt_arm2, cvt_en_q;
    integer cc;
    always @(posedge clk) begin
        cvt_arm1 <= rst_n; cvt_arm2 <= cvt_arm1; cvt_en_q <= pctl_en;
        if (CVTL != 0 && cvt_arm2 && rst_n && cvt_en_q)
            for (cc = 0; cc < VLEN; cc = cc + 1) begin
                if (cvt_xl[cc] !== a[cc]) $display("FAIL tnca_vector_fpu assert @%0t: converter operand copy lane %0d %h differs from the operand register %h", $time, cc, cvt_xl[cc], a[cc]);
                if (cvt_ml[cc] !== mod[5:0]) $display("FAIL tnca_vector_fpu assert @%0t: converter mode copy lane %0d %h differs from x_mod %h", $time, cc, cvt_ml[cc], mod[5:0]);
                if (cvt_fl[cc] !== func) $display("FAIL tnca_vector_fpu assert @%0t: converter function copy lane %0d %h differs from x_func %h", $time, cc, cvt_fl[cc], func);
            end
    end
`endif
    reg [ELEN-1:0] na  [0:VLEN-1];

    reg x_nan, y_nan, both_zero, alt, is_max;
    reg unord, eqv, ltv;

    // FP -> int, with the rounding mode in mod[2:0]
    reg [7:0]  cexp;
    reg [23:0] cman;
    reg [63:0] cmag;
    reg [7:0]  csh;
    reg        cneg, cuns, rnd_inc;
    reg [63:0] cfrac_mask;
    reg [63:0] cfrac;
    reg [63:0] chalf;

    // int -> FP, round to nearest even: fold through the FMA is overkill, so
    // normalise directly.
    reg [31:0] iv;
    reg [31:0] imag;
    reg [7:0]  ish;
    reg [7:0]  ie;
    reg [31:0] inorm;
    reg [24:0] iman;
    reg        ig, ir, isk;
    integer    kk;

    always @(*) begin
        is_max = (func == `TNCA_VF_MAX);
        for (i = 0; i < VLEN; i = i + 1) begin
            // ---- min / max (ISA sec 8.3) ----------------------------------
            x_nan = is_nan32(a[i]);
            y_nan = is_nan32(b[i]);
            both_zero = is_zero32(a[i]) && is_zero32(b[i]);
            ltv = lt32(a[i], b[i]);
            alt = is_max ? ~ltv : ltv;     // pick a[i] ?

            if (mod[1:0] == `TNCA_FMM_PROP && (x_nan || y_nan))
                mm[i] = 32'h7fc00000;
            else if (x_nan && y_nan)
                mm[i] = 32'h7fc00000;
            else if (x_nan)
                mm[i] = b[i];
            else if (y_nan)
                mm[i] = a[i];
            else if (both_zero && (mod[1:0] != `TNCA_FMM_FAST))
                // min(+0,-0) = -0 ; max(+0,-0) = +0
                mm[i] = is_max ? ((a[i][31] == 1'b0) ? a[i] : b[i])
                               : ((a[i][31] == 1'b1) ? a[i] : b[i]);
            else
                mm[i] = alt ? a[i] : b[i];

            // ---- compare (ISA sec 4, FP column) ---------------------------
            unord = x_nan | y_nan;
            eqv   = (!unord) && ((a[i] == b[i]) || (is_zero32(a[i]) && is_zero32(b[i])));
            case (mod[3:0])
            `TNCA_CC_EQ: cmpr[i] = eqv;
            `TNCA_CC_NE: cmpr[i] = unord | ~eqv;
            `TNCA_CC_LT: cmpr[i] = (!unord) && ltv && !eqv;
            `TNCA_CC_LE: cmpr[i] = (!unord) && (ltv || eqv);
            `TNCA_CC_GT: cmpr[i] = (!unord) && !ltv && !eqv;
            `TNCA_CC_GE: cmpr[i] = (!unord) && (!ltv || eqv);
            `TNCA_CC_O:  cmpr[i] = ~unord;
            `TNCA_CC_UO: cmpr[i] =  unord;
            default:     cmpr[i] = 1'b0;
            endcase

            // ---- neg / abs -------------------------------------------------
            case (func)
            `TNCA_VF_NEG: na[i] = {~a[i][31], a[i][30:0]};
            `TNCA_VF_ABS: na[i] = { 1'b0,     a[i][30:0]};
            default:      na[i] = a[i];
            endcase

            // ---- convert ---------------------------------------------------
            cvt[i] = cvt_int_f(a[i], func, mod[2:0]);
        end
    end

    // --------------------------------------------------------------------------
    // Reduction sequencer
    // --------------------------------------------------------------------------
    reg [ELEN-1:0] red_step [0:VLEN-1];
    always @(*) begin
        for (i = 0; i < VLEN; i = i + 1) begin
            case (red_func)
            `TNCA_RD_FADD: red_step[i] = fma_yo[i];
            `TNCA_RD_FMAX: red_step[i] = (is_nan32(acc[2*i % VLEN]))   ? acc[(2*i+1) % VLEN] :
                                         (is_nan32(acc[(2*i+1)%VLEN])) ? acc[2*i % VLEN]     :
                                         lt32(acc[2*i % VLEN], acc[(2*i+1) % VLEN])
                                            ? acc[(2*i+1) % VLEN] : acc[2*i % VLEN];
            `TNCA_RD_FMIN: red_step[i] = (is_nan32(acc[2*i % VLEN]))   ? acc[(2*i+1) % VLEN] :
                                         (is_nan32(acc[(2*i+1)%VLEN])) ? acc[2*i % VLEN]     :
                                         lt32(acc[2*i % VLEN], acc[(2*i+1) % VLEN])
                                            ? acc[2*i % VLEN] : acc[(2*i+1) % VLEN];
            default:       red_step[i] = acc[2*i % VLEN];
            endcase
        end
    end

    // The FMA array now has FP_LAT cycles of latency, so a tree level cannot be
    // captured in the cycle it is presented. Each level takes FP_LAT+1 cycles:
    // present the operand pairs, wait for them to fall out, capture. The
    // operands are stable throughout because `acc` only changes at the capture.
    reg [2:0] rwait;

    always @(posedge clk) begin
        if (!rst_n) begin
            red_busy <= 1'b0;
            red_done <= 1'b0;
            lvl      <= {LW{1'b0}};
            rwait    <= 3'd0;
        end else begin
            red_done <= 1'b0;
            if (!red_busy) begin
                if (start && is_red_mc) begin
                    for (i = 0; i < VLEN; i = i + 1)
                        acc[i] <= mask[i] ? a[i] : ident;
                    red_func <= func;
                    red_mod  <= mod;
                    lvl      <= {LW{1'b0}};
                    rwait    <= 3'd0;
                    red_busy <= 1'b1;
                end
            end else if (rwait != FP_LAT[2:0]) begin
                rwait <= rwait + 3'd1;
            end else begin
                for (i = 0; i < VLEN/2; i = i + 1)
                    acc[i] <= red_step[i];
                rwait <= 3'd0;
                if (lvl == LW-1) begin
                    red_busy <= 1'b0;
                    red_done <= 1'b1;
                end
                lvl <= lvl + 1'b1;
            end
        end
    end

    // --------------------------------------------------------------------------
    // The SFU. One slice shared by all lanes; see rtl/core/tnca_sfu.v.
    // --------------------------------------------------------------------------
    wire                 sfu_busy, sfu_done;
    wire [VLEN*ELEN-1:0] sfu_vres;

    generate
        if (HAS_SFU != 0) begin : g_sfu
            tnca_sfu #(.VLEN(VLEN), .ELEN(ELEN), .LAT(SFU_LAT), .LANES(SFU_LANES), .XREG(SFUX)) u_sfu (
                .clk(clk), .rst_n(rst_n),
                .start(start & is_sfu_mc), .func(func), .va(va),
                .busy(sfu_busy), .done(sfu_done), .vres(sfu_vres)
            );
        end else begin : g_no_sfu
            assign sfu_busy = 1'b0;
            assign sfu_done = 1'b0;
            assign sfu_vres = {(VLEN*ELEN){1'b0}};
        end
    endgenerate

    assign busy = red_busy | sfu_busy;
    assign red_busy_o = red_busy;
    assign done = red_done | sfu_done;

    // --------------------------------------------------------------------------
    // Output selection
    //
    // The FMA array's results already arrive FP_LAT cycles late. Everything
    // else is combinational, so the *selected* non-FMA result is delayed by the
    // same amount -- delaying one chosen 512-bit value rather than all three
    // candidates, or the three 512-bit inputs.
    //
    // The opcode is delayed alongside it: by the time a result emerges, the
    // opcode inputs belong to whatever else has since reached the execute stage.
    // --------------------------------------------------------------------------
    reg [VLEN*ELEN-1:0] nf_v;
    reg [VLEN-1:0]      nf_p;

    always @(*) begin
        nf_v = {(VLEN*ELEN){1'b0}};
        nf_p = {VLEN{1'b0}};
        case (major)
        `TNCA_MAJ_VFP: begin
            for (i = 0; i < VLEN; i = i + 1) begin
                case (func)
                `TNCA_VF_MIN, `TNCA_VF_MAX: nf_v[i*ELEN +: ELEN] = mm[i];
                `TNCA_VF_NEG, `TNCA_VF_ABS: nf_v[i*ELEN +: ELEN] = na[i];
                default:                    nf_v[i*ELEN +: ELEN] = {ELEN{1'b0}};
                endcase
                nf_p[i] = mask[i] & cmpr[i];
            end
        end
        `TNCA_MAJ_CVT: begin
            // vf.cvt.fmt's result joins at stage 1 (cvt_fmt, below).
            for (i = 0; i < VLEN; i = i + 1)
                nf_v[i*ELEN +: ELEN] = {ELEN{1'b0}};   // joins at stage 1
        end
        default: ;
        endcase
    end

    reg [VLEN*ELEN-1:0] dly_v   [0:FP_LAT-1];
    reg [VLEN-1:0]      dly_p   [0:FP_LAT-1];
    reg [7:0]           dly_maj [0:FP_LAT-1];
    reg [7:0]           dly_fn  [0:FP_LAT-1];

    integer d;
    always @(posedge clk) begin
        if (!rst_n) begin
            for (d = 0; d < FP_LAT; d = d + 1) begin
                dly_v[d]   <= {(VLEN*ELEN){1'b0}};
                dly_p[d]   <= {VLEN{1'b0}};
                dly_maj[d] <= 8'd0;
                dly_fn[d]  <= 8'd0;
            end
        end else begin
            dly_v[0]   <= nf_v;
            dly_p[0]   <= nf_p;
            dly_maj[0] <= major;
            dly_fn[0]  <= func;
            for (d = 1; d < FP_LAT; d = d + 1) begin
                dly_v[d]   <= dly_v[d-1];
                dly_p[d]   <= dly_p[d-1];
                dly_maj[d] <= dly_maj[d-1];
                dly_fn[d]  <= dly_fn[d-1];
            end
            if (CVTP == 0 && CVTL == 0 && cvt_fmt)
                for (i = 0; i < VLEN; i = i + 1)
                    dly_v[1][i*ELEN +: ELEN] <= fcvt[i];
            if (CVTP == 0 && cvt_int)
                for (i = 0; i < VLEN; i = i + 1)
                    dly_v[1][i*ELEN +: ELEN] <= cvt_l[i];
            // R42 clk2 CVTP: the two-stage int <-> binary32 conversion joins at stage 2 (cvt_x valid at t+1, result at t+2)
            if (CVTP != 0 && cvt_int_p1)
                for (i = 0; i < VLEN; i = i + 1)
                    dly_v[2][i*ELEN +: ELEN] <= cvt_n[i];
        end
    end

`ifndef SYNTHESIS
    // R41 T2 round 5: the stage-1 conversion equals the one stage 0 had.
    reg [VLEN*ELEN-1:0] cvt_ref_q;
    integer ci;
    always @(posedge clk) begin
        for (ci = 0; ci < VLEN; ci = ci + 1)
            cvt_ref_q[ci*ELEN +: ELEN] <= cvt[ci];
        for (ci = 0; ci < VLEN; ci = ci + 1)
            if (rst_n && CVTP == 0 && CVTL == 0 && cvt_int && (cvt_l[ci] !== cvt_ref_q[ci*ELEN +: ELEN]))   // CVTL: the private mode copies follow R in a stalled cycle, so the bubble's conversion differs
                $display("FAIL tnca_vector_fpu assert @%0t: stage-1 conversion lane %0d %h, stage 0 had %h",
                         $time, ci, cvt_l[ci], cvt_ref_q[ci*ELEN +: ELEN]);
    end
`endif
    wire [7:0] out_maj = dly_maj[FP_LAT-1];
    wire [7:0] out_fn  = dly_fn[FP_LAT-1];

    // Which of the two sources carries this result: the FMA array for the
    // arithmetic opcodes, the delayed combinational path for everything else.
    wire out_from_fma = (out_maj == `TNCA_MAJ_VFP) &&
                        ((out_fn == `TNCA_VF_ADD) || (out_fn == `TNCA_VF_SUB) ||
                         (out_fn == `TNCA_VF_MUL) || (out_fn == `TNCA_VF_FMA) ||
                         (out_fn == `TNCA_VF_FMS));

    always @(*) begin
        vres = {(VLEN*ELEN){1'b0}};
        sres = 64'd0;
        pres = dly_p[FP_LAT-1];
        if (out_from_fma) begin
            for (i = 0; i < VLEN; i = i + 1)
                vres[i*ELEN +: ELEN] = fma_yo[i];
        end else if (CVTP != 0 && cvt_fmt_p[3]) begin
            // R42 clk2 CVTP: the pipelined converter's output flop, FP_LAT (5) cycles after the operands
            for (i = 0; i < VLEN; i = i + 1)
                vres[i*ELEN +: ELEN] = fcvt[i];
        end else if (CVTL != 0 && cvt_fmt_p[0]) begin
            // R42 clk3v CVTL: the converters' own output register, in the cycle dly_v[FP_LAT-1] would have been read (X + 2)
            for (i = 0; i < VLEN; i = i + 1)
                vres[i*ELEN +: ELEN] = cvt_q[i];
        end else begin
            vres = dly_v[FP_LAT-1];
        end
    end

    // A reduction broadcasts lane 0; an SFU pass returns its own vector. The
    // two are never done in the same cycle.
    assign mc_sres = {{(64-ELEN){1'b0}}, acc[0]};
    generate
        for (g = 0; g < VLEN; g = g + 1) begin : g_redbc
            assign mc_vres[g*ELEN +: ELEN] =
                sfu_done ? sfu_vres[g*ELEN +: ELEN] : acc[0];
        end
    endgenerate

endmodule
