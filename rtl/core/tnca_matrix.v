//==============================================================================
// tnca_matrix -- matrix engine and accumulator file
//
//     C[16x16] <- C[16x16] + A[16xK] . B[Kx16]
//
// THE ACCUMULATION CONTRACT (ISA sec 9C.1, arch overview sec 6.3)
//
// The product is formed at full width and never rounded on its own, and there
// is exactly ONE rounding per accumulation step, applied to the sum, in
// increasing k order. So a MAC here is literally one tnca_fpu_multi: the
// operands widen to binary32 exactly, and the binary32 FMA does the rest. The
// result is bit-reproducible across implementations, and an implementation
// that wants a faster reduction order has to expose it as a different opcode;
// it may not make this one quietly cheaper.
//
// FOUR INPUT FORMATS, ONE MULTIPLIER
//
// FP16, BF16 and both OCP FP8 encodings (E5M2, E4M3) all widen to binary32
// exactly, so all four are the same datapath with a different format code on
// the widening step -- ISA sec 9C's mod[3:2]. tnca_fpu_multi is that
// composition, and it is the same module tb_fpu_multi verifies against an
// exact oracle, so the matrix unit has no arithmetic of its own to get wrong.
//
// What does change with the format is the *fragment layout*: an 8-bit element
// packs four to a lane and 64 to a vector register, where a 16-bit element
// packs two and 32. That is one bit of addressing, below.
//
// WHY THE LOOP IS k-OUTER, m-INNER
//
// Sec 6.2 warns against assuming an arithmetic-resource ceiling is achievable
// throughput, and the FP32 accumulate has multi-cycle feedback. Iterating m in
// the inner loop makes 16 consecutive cycles touch 16 different accumulator
// rows, so the FMA pipeline never stalls on its own result: the same row
// returns 16 cycles later against a 2-cycle latency. Sec 6.2's suggested
// remedies were "interleave independent C fragments" or "interleave partial
// sums inside the PE"; this is the first one, and it costs nothing.
//
// It is also cheap on register-file ports. For a fixed k, B[k][.] is one vector
// register, read once and held; A[m][k] moves to the next register only every
// second m. The engine averages well under one vector read per cycle, which is
// the constraint sec 5.3 says to respect before sizing the arithmetic.
//
// THE STATE MACHINE sec 6.2 ASKS FOR
//
//   IDLE -> LOAD_B -> MAC_RUN -> (next k) -> DRAIN -> COMPLETE
//
// ARRAY SIZE. 16 MACs: one output column each, one k per 16 cycles. That is
// 1/16 of the reference configuration's 256 MAC/cycle (sec 3.1). Widening means
// replicating the m dimension, and what limits how far is the vector-file read
// rate, not the multipliers -- which is exactly the point sec 5.3 makes.
//==============================================================================
`include "tnca_defs.vh"

module tnca_matrix #(
    parameter VLEN    = 16,
    parameter ELEN    = 32,
    parameter ACC_N   = 16,
    parameter ACC_W   = 4,
    parameter ROWS    = 16,
    parameter ROW_W   = 4,
    parameter BAR_W   = 5,
    parameter FMA_LAT = 2,
    parameter FMA_IMPL = 0,      // tnca_fp32_fma IMPL (R41 G2 FMA rebuild)
    // R41 G2: 1 = each MAC is tnca_mac_lane (FP32 1x, FP16/BF16/FP8 pairs 2x,
    // E4M3 x E4M3 4x) and the engine executes m.mma.dp.async (ISA sec 9C.4).
    // 0 = tnca_fpu_multi, exactly as before; cmd_dp is then never asserted.
    // MAC_CUTS places the lane's registers (tnca_mac_lane CUTS); the result
    // latency becomes OPND_REG + popcount(MAC_CUTS) and every user of it here
    // (the tag pipeline, the drain) follows from PIPE.
    parameter MAC_DP   = 0,
    parameter [6:0] MAC_CUTS = 7'b0011101,
    // Register the MAC operands before the FMA (tnca_fpu_multi IN_REG): one
    // more cycle of latency per command, and the A operand's block-RAM read
    // and element select no longer share a cycle with the multiply.
    parameter OPND_REG = 1,
    // R39-12: read the A fragment into a buffer of its own before the MAC
    // sweep, when it is at most eight registers (FP16/BF16 K16, FP8 K16 and
    // K32), so the sweep issues one row a cycle. Without it every MAC waits
    // for a vector-file read of the register holding its one A element:
    // measured, 551 cycles for an FP16 K16 command, of which the 256 MACs
    // are under half.
    // R42 lineelig: 2 = a buffer of sixteen registers, which also takes the FP16/BF16
    // K32 fragment (16 registers) and the FP8 K64 fragment: every format and K but
    // FP16/BF16 K64. 1 is as it was.
    parameter ABUF     = 0,
    // R42: the overlapped sequencer (tnca_core MTX_PIPE). 0 = the sequencer
    // above, cycle for cycle. 1 = no structural bubbles between MAC rows:
    //   * every command sweeps out of the A buffer (32 registers deep, so
    //     FP16/BF16 K32 and K64 and E4M3 K64 too), and the buffer is filled
    //     WHILE the first k step sweeps -- row m needs only the registers up
    //     to its own, so there is no S_LOADA in front of the command;
    //   * B[k+1] is read during the sweep of step k, timed to arrive in the
    //     cycle row 15 issues, so there is no S_LOADB between k steps;
    //   * `done` fires the cycle after the last row's result is written,
    //     with no S_DRAIN/S_DONE turn-around;
    //   * one m.mma may be accepted while another runs (pend_ok): its B[0]
    //     and its A registers are read during the last k step of the running
    //     command, into the buffer entries that step no longer reads, and
    //     its row 0 issues the cycle after the running command's last row.
    // The MAC operations, their order within a command and between
    // commands, and the events are those of the sequencer above.
    // VRF_LAT: cycles from vrf_req to vrf_valid when nothing contends (0 the
    // behavioural file, 1 the banked file, 2 with the registered response);
    // it only phases the B read ahead, a wrong value costs bubbles.
    // TAG_W: an opaque tag per command (the core's RCTX), returned with each
    // vector read so the read is made in its own command's context.
    parameter OVL      = 0,
    parameter VRF_LAT  = 1,
    parameter TAG_W    = 1,
    // R42: 1 = the engine executes m.mma.f32.async (ISA sec 9C.5): both
    // fragments binary32, one row per register (A[m][.] at va+m, B[k][.] at
    // vb+k), one K16 step. The MACs and the accumulation are m.mma.async's
    // (the widening of a binary32 operand is the identity); what changes is
    // the element select, the B latch and the A buffer's depth (16).
    // 0 = exactly as before; cmd_f32 is then never honoured.
    parameter MAC_F32  = 0,
    // R42 clk2 (tnca_core CLKFIX2 bits 0 and 2; both 0 = exactly as before, cycle for cycle):
    //   OPREG 1 = the operands of every MAC (a, b, c and the format controls) are registered once more before the
    //             lane's own input register: the A-buffer read, element select and row-op mux no longer share a cycle
    //             with the widening and the lane's S1 (+1 cycle of MAC latency per command).
    //   WREG  1 = the lane results are registered once more before the accumulator file's write port, and a.vwrite's
    //             direct write is delayed with them: the lane's last stage and the file's write decode and RAM write no
    //             longer share a cycle (+1 cycle per command, done is delayed with the write).
    //   CAPFREE 1 = the command payload registers that only a.vwrite and the row ops read (r_vdata, r_scale, r_mask: 512 + 32 + 16
    //             flops) copy the command inputs in every cycle the engine is idle, not only in the cycle a command arrives: their
    //             enable is the state register, not the core's issue decision (cmd_valid is the end of a 19-level cone from the
    //             scalar register file's valid bits). Nothing reads them before a command has set st; no cycle changes.
    parameter OPREG    = 0,
    parameter WREG     = 0,
    parameter CAPFREE  = 0,
    // m.mmv.dp.async: C[16x16] += x[K] . W[16][K][16], one activation row
    // against sixteen weight rows. A matrix-vector product has one real row,
    // so m.mma.dp spends fifteen of its sixteen row cycles on padding and
    // takes at most four weight bytes a cycle; here every row cycle reads a
    // fresh register of weights (64 bytes) and the activation group is the
    // operand that is held. Row m still returns sixteen cycles later, so the
    // accumulate feedback is as before. Each element is the same sequence of
    // group sums and roundings as m.mma.dp's (sec 9C.4).
    //   x: register Va, K = S*G elements flat from byte 0
    //   W: register Vb + m*S + s holds group s of row m, 16 lanes x G elements
    //      in the layout of an m.mma.dp B register (element (j, n) at (j*16+n))
    //   mod[1:0]: S = 1, 2, 4 groups
    //   {mod[4], mod[9:7]}: x starts at chunk c of register Va, a chunk
    //             being the K elements of one command, so one loaded register
    //             of activations serves up to sixteen consecutive commands.
    //             There is no source-free event (mod[4] is the chunk's top bit).
    //
    // GEMV >= 2 adds the STREAM FORM, mod[1:0] = 3: the weights are not
    // registers but the next lines of the transfer engine's matrix stream
    // (a t.ld.async with layout 1), one line a row cycle as they arrive, in
    // the same order (group s outer, row m inner: line s*16 + m). The Vb field
    // is then a count: x is registers Va .. Va+Vb-1 (1..8, sixteen groups
    // each), read into the buffer first; the chunk field is not used.
    parameter GEMV     = 0,
    // m.mmv.dp reads a different register every row cycle. With the
    // request/response handshake of the other commands that is three cycles
    // a row on a registered file (request, bank read, capture). STREAM issues
    // the reads ahead, one a cycle as the file accepts them (`vrf_accept`),
    // and consumes the responses in order as they arrive, so the sweep runs
    // at one row a cycle. Only for a file that answers a cycle or more after
    // it accepts (the banked one); 0 keeps the handshake.
    parameter GEMV_STREAM = 0
) (
    input  wire                     clk,
    input  wire                     rst_n,
    input  wire                     flush,

    // ---- command ------------------------------------------------------------
    input  wire                     cmd_valid,       // one-cycle pulse
    input  wire [1:0]               cmd_op,          // 0 zero, 1 mma, 2 row op
    input  wire [ACC_W-1:0]         cmd_slot,
    input  wire [7:0]               cmd_va,
    input  wire [7:0]               cmd_vb,
    input  wire [1:0]               cmd_k,           // 0 K16, 1 K32, 2 K64
    input  wire [1:0]               cmd_dt,          // ISA sec 9C mod[3:2]
    input  wire                     cmd_dp,          // m.mma.dp.async (sec 9C.4)
    input  wire [1:0]               cmd_bdt,         // its B format, mod[6:5]
    input  wire                     cmd_f32,         // m.mma.f32.async (sec 9C.5)
    input  wire                     cmd_gv,          // m.mmv.dp.async (GEMV)
    input  wire [3:0]               cmd_xoff,        // its x chunk, {mod[4], mod[9:7]}
    input  wire                     cmd_bar_en,
    input  wire [BAR_W-1:0]         cmd_bar,
    // ISA sec 9C: the SECOND event. `free` fires when the fragments have been
    // read for the last time, which is earlier than `done` and is what a
    // double-buffered producer actually needs -- arch overview sec 13.1 names
    // confusing the two as a hazard, and waiting for `done` is the
    // conservative proxy this replaces.
    input  wire                     cmd_sf_en,
    input  wire [BAR_W-1:0]         cmd_sf_bar,
    // row-op detail
    input  wire [1:0]               cmd_rowop,       // 0 vwrite, 1 mulrow, 2 fmarow
    input  wire [ROW_W-1:0]         cmd_row,
    input  wire [VLEN*ELEN-1:0]     cmd_vdata,
    input  wire [31:0]              cmd_scale,
    input  wire [VLEN-1:0]          cmd_mask,
    input  wire [TAG_W-1:0]         cmd_tag,

    output wire                     busy,
    // ---- R42 OVL (all zero with OVL = 0) -------------------------------------
    // pend_ok: an m.mma presented next cycle is accepted although busy.
    // cmd_slot_live: a running or pending m.mma writes accumulator cmd_slot.
    // done_keep (with done): another accepted m.mma still writes done_slot.
    // pend_freed: pulse, the pending command became the running one.
    output wire                     pend_ok,
    output wire                     cmd_slot_live,
    output reg                      done_keep,
    output reg                      pend_freed,
    output wire [TAG_W-1:0]         vrf_tag,
    output wire [TAG_W-1:0]         cur_tag,
    output wire                     pend_v,
    output wire [TAG_W-1:0]         pend_tag,
    output wire                     ret_v,
    output wire [TAG_W-1:0]         ret_tag,

    // ---- vector register read port (asynchronous) ---------------------------
    output wire [7:0]               vrf_addr,
    input  wire [VLEN*ELEN-1:0]     vrf_data,
    // A synchronous register file answers a cycle later, so the two states
    // that consume vrf_data have to be able to wait. `vrf_req` says a read
    // is wanted this cycle; `vrf_valid` says the data on vrf_data belongs
    // to the address on vrf_addr. With the behavioural file the core ties
    // vrf_valid high and neither state ever waits, which is what keeps the
    // reference implementation bit-identical.
    output wire                     vrf_req,
    input  wire                     vrf_valid,
    // GEMV_STREAM: `vrf_stream` says requests are issued ahead of their
    // responses (the core must not hold them back while one is pending);
    // `vrf_accept` says this cycle's request was taken.
    output wire                     vrf_stream,
    input  wire                     vrf_accept,

    // ---- matrix stream (GEMV >= 2): weight lines from the transfer engine ----
    input  wire                     ms_valid,
    input  wire [VLEN*ELEN-1:0]     ms_data,
    output wire                     ms_take,

    // ---- accumulator read, for a.vread --------------------------------------
    input  wire [ACC_W-1:0]         ard_slot,
    input  wire [ROW_W-1:0]         ard_row,
    output wire [VLEN*ELEN-1:0]     ard_data,

    // ---- completion ---------------------------------------------------------
    output reg                      done,            // pulse
    output reg  [ACC_W-1:0]         done_slot,
    output reg                      done_bar_en,
    output reg  [BAR_W-1:0]         done_bar,
    output reg                      src_free,        // pulse
    output reg  [BAR_W-1:0]         src_free_bar
);

    localparam S_IDLE  = 3'd0,
               S_ZERO  = 3'd1,
               S_LOADB = 3'd2,
               S_MAC   = 3'd3,
               S_ROW   = 3'd4,
               S_DRAIN = 3'd5,
               S_DONE  = 3'd6,
               S_LOADA = 3'd7;
    // OVL: the m.mma states are S_MAC and S_TAIL (the last rows' results on
    // their way to the file, nothing left to issue); S_LOADA/S_LOADB unused.
    localparam S_TAIL  = S_LOADB;

    integer i;
    genvar  g;

    reg [2:0]        st;
    reg [ACC_W-1:0]  r_slot;
    reg [7:0]        r_va, r_vb;
    reg [1:0]        r_k;
    reg [1:0]        r_dt;
    reg              r_dp;
    reg              r_gv;       // GEMV: this command is m.mmv.dp.async
    reg [3:0]        r_xoff;
    reg              r_sx;       // the stream form
    reg [3:0]        r_nx;       // its x registers, 1..8
    reg [1:0]        r_bdt;
    reg              r_f32;     // MAC_F32: this command's fragments are binary32
    wire             f32v = (MAC_F32 != 0) && r_f32;
    reg              r_bar_en;
    reg [BAR_W-1:0]  r_bar;
    reg              r_sf_en;
    reg [BAR_W-1:0]  r_sf_bar;
    reg [1:0]        r_rowop;
    reg [ROW_W-1:0]  r_row;
    reg [VLEN*ELEN-1:0] r_vdata;
    reg [31:0]       r_scale;
    reg [VLEN-1:0]   r_mask;

    // The stream form of m.mmv.dp (GEMV >= 2) counts up to 512 elements; every other command 64.
    localparam KW = (GEMV >= 2) ? 10 : 7;
    reg [KW-1:0]     kk;        // current k, 0..63 (0..511 in the stream form)
    reg [ROW_W:0]    mm;        // current m, 0..16
    // GEMV_STREAM: the row and group of the next read to request.
    reg [KW-1:0]     q_kk;
    reg [ROW_W:0]    q_mm;
    reg              q_done;
    reg [3:0]        drain;

    wire [6:0] k_limit = (r_k == `TNCA_MMA_K16) ? 7'd16 :
                         (r_k == `TNCA_MMA_K32) ? 7'd32 : 7'd64;

    // ABUF: the A fragment, 16 x k_limit elements, in at most 8 registers.
    // OVL: 32 registers (every format and K). Otherwise 8; 16 with ABUF 2 (R42 lineelig) or
    // MAC_F32 (a 16x16 binary32 fragment is one row a register, R42 fp32).
    localparam ABUF_N = (OVL != 0) ? 32 : ((ABUF == 2 || MAC_F32 != 0) ? 16 : 8);      // registers in the buffer
    localparam ABUF_IW = (ABUF == 2 || MAC_F32 != 0) ? 4 : 3;      // index bits of the OVL = 0 buffer
    reg  [VLEN*ELEN-1:0] abuf [0:ABUF_N-1];
    reg  [3:0]           la;          // the A register being read
    reg                  use_abuf;    // this command sweeps out of abuf

    // The fragment dtype, as the converter's format code. The two vocabularies
    // are deliberately different -- a fragment cannot be binary32, so sec 9C
    // needs only two bits -- and this is the one place they meet.
    reg [2:0] r_fmt;
    always @(*) begin
        case (r_dt)
        `TNCA_MMA_F16:  r_fmt = `TNCA_FMT_F16;
        `TNCA_MMA_BF16: r_fmt = `TNCA_FMT_BF16;
        `TNCA_MMA_E5M2: r_fmt = `TNCA_FMT_E5M2;
        default:        r_fmt = `TNCA_FMT_E4M3;
        endcase
        if (f32v) r_fmt = `TNCA_FMT_F32;     // sec 9C.5: no widening
    end

    // Both FP8 encodings are one byte per element; FP16 and BF16 are two.
    // elem8 is A's; B's format is its own under m.mma.dp (sec 9C.4).
    wire elem8  = r_dt[1];
    wire dpv    = (MAC_DP != 0) && r_dp;
    wire elemB8 = dpv ? r_bdt[1] : r_dt[1];
    // The group: four E4M3 x E4M3 products, else two (sec 9C.4); 1 = m.mma.
    wire g4     = dpv && (r_dt == `TNCA_MMA_E4M3) && (r_bdt == `TNCA_MMA_E4M3);
    wire [2:0] kstep = !dpv ? 3'd1 : g4 ? 3'd4 : 3'd2;
    // How many registers A takes (ABUF reads them all, when they fit).
    // m.mmv.dp: S = 1 << r_k groups of kstep elements; x is one register.
    wire       gv     = (GEMV != 0) && r_gv && dpv;
    wire [9:0] gv_k   = g4 ? (10'd4 << r_k) : (10'd2 << r_k);
    // The stream form: every element of r_nx registers of x.
    wire       gsx    = (GEMV >= 2) && gv && r_sx;
    wire [9:0] sx_k   = elem8 ? {r_nx, 6'd0} : {1'b0, r_nx, 5'd0};
    // The k a command sweeps to: k_limit for m.mma*, the above for m.mmv.dp.
    wire [9:0] k_lim  = gsx ? sx_k : gv ? gv_k : {3'd0, k_limit};
    wire [6:0] a_regs   = gsx ? {3'd0, r_nx} : gv ? 7'd1
                        : f32v  ? 7'd16
                        : elem8 ? {2'd0, k_limit[6:2]} : {1'b0, k_limit[6:1]};

    assign busy = (st != S_IDLE);

    //==========================================================================
    // R42 OVL state (unused, and removed by synthesis, with OVL = 0)
    //==========================================================================
    reg [TAG_W-1:0]  r_tag;
    // the pending m.mma
    reg              p_v;
    reg [ACC_W-1:0]  p_slot;
    reg [7:0]        p_va, p_vb;
    reg [1:0]        p_k, p_dt, p_bdt;
    reg              p_dp;
    reg              p_f32;       // MAC_F32: the pending command is m.mma.f32.async
    reg              p_bar_en, p_sf_en;
    reg [BAR_W-1:0]  p_bar, p_sf_bar;
    reg [TAG_W-1:0]  p_tag;
    // the command whose last row has issued and whose `done` has not fired
    reg              q_live;
    reg              q_bar_en;
    reg [BAR_W-1:0]  q_bar;
    reg [TAG_W-1:0]  q_tag;
    reg              b_ok;        // b_row holds B[kk] of the running command
    reg [5:0]        la_n;        // its A registers in abuf, 0..32
    reg [5:0]        la_p;        // the pending command's
    // the vector read in flight: registered address, so the file's request
    // comes from flops
    reg              f_req;
    reg [7:0]        f_addr;
    reg [TAG_W-1:0]  f_tag;
    reg              f_isb;       // a B row (else an A register)
    reg              f_nx;        // B: of the NEXT step (or the pending command)
    reg              f_pd;        // A or B: the pending command's
    reg [1:0]        f_part;      // B: how to cut the register (b_part, formats)
    reg              f_e8, f_dp, f_bdt1, f_g4;
    reg              f_f32;       // MAC_F32: the B row in flight is a binary32 register

    //==========================================================================
    // Fragment addressing
    //
    // A fragment is a window's registers read as a flat row-major *byte*
    // array, which is exactly the layout the transfer engine writes, so
    // nothing repacks between a t.ld.async and the m.mma that consumes it.
    // For a 2-byte element, element `flat` lives at vector register `flat/32`,
    // bit `(flat%32)*16`; for a 1-byte element, at `flat/64`, bit `(flat%64)*8`.
    //==========================================================================
    wire [10:0] a_flat = gsx ? {1'b0, kk}
                       : (gv ? r_xoff : mm[ROW_W-1:0]) * k_lim[6:0] + kk[6:0];
    // sec 9C.5 (f32v): a 4-byte element, `flat/16` and lane `flat%16`. a_elem
    // then names the lane as the 16-bit pair {lane, 0}, so the aligned 32-bit
    // word select m.mma.dp already has (a_dp_v) is the element.
    wire [7:0]  a_vreg = r_va + (f32v  ? {1'b0, a_flat[10:4]}
                               : elem8 ? {3'd0, a_flat[10:6]}
                                       : {2'd0, a_flat[10:5]});
    wire [5:0]  a_elem = f32v  ? {1'b0, a_flat[3:0], 1'b0}
                       : elem8 ? a_flat[5:0] : {1'b0, a_flat[4:0]};

    // B[k][.] is 16 consecutive elements starting at k*16: half a vector
    // register at 16 bits per element, a quarter of one at 8.
    // sec 9C.5 (f32v): B[k][.] is the whole of register vb + k.
    wire [7:0]  b_vreg = r_vb + (f32v   ? {1'b0, kk[6:0]}
                               : elemB8 ? {3'd0, kk[6:2]} : {2'd0, kk[6:1]});
    wire [1:0]  b_part = gv ? 2'd0 : elemB8 ? kk[1:0] : {kk[0], 1'b0};
    // m.mmv.dp: the weight register of row m, group s.
    wire [7:0]  gv_vreg = r_vb + ({4'd0, mm[ROW_W-1:0]} << r_k)
                               + (g4 ? {3'd0, kk[6:2]} : {2'd0, kk[6:1]});

    wire        gvs     = gv && !gsx && (GEMV_STREAM != 0);
    wire [7:0]  gq_vreg = r_vb + ({4'd0, q_mm[ROW_W-1:0]} << r_k)
                               + (g4 ? {3'd0, q_kk[6:2]} : {2'd0, q_kk[6:1]});
    assign vrf_stream = gvs && (st == S_MAC);

    generate
        if (OVL == 0) begin : g_va0
            assign vrf_addr = (st == S_LOADB) ? b_vreg
                            : (st == S_LOADA) ? (r_va + {4'd0, la})
                            : gvs             ? gq_vreg
                            : gv              ? gv_vreg
                            : a_vreg;
        end else begin : g_va1
            assign vrf_addr = f_addr;
        end
    endgenerate

    // The two states that read the vector file. Held while the data has
    // not come back: the address is driven from the state, so holding the
    // state holds the request.
    generate
        if (OVL == 0) begin : g_vr0
            assign vrf_req = (st == S_LOADB) || (st == S_LOADA)
                           || (st == S_MAC && !gsx && (gvs ? !q_done : (!use_abuf || gv)));
        end else begin : g_vr1
            assign vrf_req = f_req;
        end
    endgenerate
    wire vrf_wait = vrf_req && !vrf_valid;
    // A MAC row of the OVL = 0 sequencer goes this cycle: its operands are here.
    wire mac_go   = gsx ? ms_valid : gvs ? vrf_valid : !vrf_wait;
    assign ms_take = (st == S_MAC) && gsx && ms_valid;
    // The weights of a row cycle: a register, or the stream's line.
    wire [VLEN*ELEN-1:0] w_line = gsx ? ms_data : vrf_data;
    // How the B register on vrf_data is cut into the row latch: the running
    // command's format and step, or (OVL) those registered with the read,
    // which may be the next step's or the pending command's.
    wire       s_e8   = (OVL != 0) ? f_e8   : elem8;
    wire [1:0] s_part = (OVL != 0) ? f_part : b_part;
    wire       s_bdt1 = (OVL != 0) ? f_bdt1 : r_bdt[1];
    wire       s_g4   = (OVL != 0) ? f_g4   : g4;
    wire       s_dp   = (OVL != 0) ? f_dp   : ((MAC_DP != 0) && r_dp);
    wire       s_f32  = (OVL != 0) ? f_f32  : f32v;

    // B row latch. One 16-bit slot per element whatever the format: an 8-bit
    // element sits right-aligned in its slot, which is where the converter
    // expects a narrow value to be.
    // Under m.mma.dp a lane's word holds its G elements, one from each of G
    // consecutive B rows: 32 bits per lane.
    localparam BW = (MAC_DP != 0 || MAC_F32 != 0) ? 32 : 16;
    reg [VLEN*BW-1:0] b_row;

    // The row's lane words, from the vector read: m.mma's (one element, right
    // aligned) and m.mma.dp's (G elements, one from each of G consecutive B
    // rows, sec 9C.4).
    wire [BW-1:0] b_nd [0:VLEN-1];
    wire [31:0]   b_dp [0:VLEN-1];
    wire [31:0]   b_f32 [0:VLEN-1];   // sec 9C.5: lane bi of the register is B[k][bi]
    genvar bi;
    generate
        for (bi = 0; bi < VLEN; bi = bi + 1) begin : g_bw
            assign b_nd[bi] = s_e8 ? {8'd0, vrf_data[(s_part*VLEN + bi)*8 +: 8]}
                                   : vrf_data[(s_part[1]*VLEN + bi)*16 +: 16];
            assign b_f32[bi] = vrf_data[bi*32 +: 32];
            assign b_dp[bi] =
                !s_bdt1   ? {w_line[(VLEN + bi)*16 +: 16], w_line[bi*16 +: 16]}
              : s_g4      ? {w_line[(3*VLEN + bi)*8 +: 8], w_line[(2*VLEN + bi)*8 +: 8],
                             w_line[(1*VLEN + bi)*8 +: 8], w_line[bi*8 +: 8]}
              :             {8'd0, w_line[((s_part + 2'd1)*VLEN + bi)*8 +: 8],
                             8'd0, w_line[(s_part*VLEN + bi)*8 +: 8]};
        end
    endgenerate

    // A element for this cycle, right-aligned in 32 bits.
    wire [ABUF_IW-1:0]   a_bi   = f32v  ? a_flat[4 +: ABUF_IW]
                                : elem8 ? a_flat[6 +: ABUF_IW] : a_flat[5 +: ABUF_IW];
    // OVL: any fragment, at most 32 registers (16-bit K64); a binary32 fragment is 16.
    wire [4:0]           a_bi5  = f32v  ? {1'b0, a_flat[7:4]}
                                : elem8 ? {1'b0, a_flat[9:6]} : a_flat[9:5];
    wire [VLEN*ELEN-1:0] a_word;
    generate
        if (OVL == 0) begin : g_aw0
            assign a_word = use_abuf ? abuf[a_bi] : vrf_data;
        end else begin : g_aw1
            assign a_word = abuf[a_bi5];
        end
    endgenerate
    // m.mma.dp: the G consecutive elements A[m][k..k+G-1] as one lane word --
    // 16-bit elements are one aligned 32-bit word; four E4M3 bytes likewise;
    // two bytes go to the low bytes of two 16-bit slots.
    wire [31:0] a_dp_v = !elem8 ? a_word[a_elem[4:1]*32 +: 32]
                       : g4     ? a_word[a_elem[5:2]*32 +: 32]
                       : {8'd0, a_word[(a_elem + 6'd1)*8 +: 8], 8'd0, a_word[a_elem*8 +: 8]};
    wire [31:0] a_elem_v = (dpv || f32v) ? a_dp_v
                         : elem8 ? {24'd0, a_word[a_elem*8 +: 8]}
                                 : {16'd0, a_word[a_elem[4:0]*16 +: 16]};

    //==========================================================================
    // The MAC array
    //==========================================================================
    wire [ELEN-1:0] acc_rd [0:VLEN-1];
    wire [VLEN*ELEN-1:0] acc_rd_bus;

    wire [ELEN-1:0] mac_y [0:VLEN-1];
    wire [VLEN*ELEN-1:0] mac_bus;

    // FMA operand selection: a MAC during MAC_RUN, an accumulator row op
    // otherwise. One array serves both, because they contend for the same
    // accumulator port anyway.
    // R41 T2 round 5: S_ROW and its row op as registered flags, set with the
    // command that enters S_ROW (from S_IDLE, for one cycle) -- not decoded
    // from st and r_rowop in front of every MAC's format and operand selects
    // (st -> fmt -> MAC input registers, +0.81 ns tile-0 screen). A bench
    // check compares them with the decode every cycle.
    reg  row_q, row_mul_q, row_fma_q;
    wire row_mul = row_mul_q;
    wire row_fma = row_fma_q;

    // An accumulator row op is binary32 on both inputs, and widen(f32, x) is
    // x, so the same multi-precision MAC serves it with no bypass. The whole
    // S_ROW state takes this path, a.vwrite included: its FMA result is
    // discarded, and presenting a fragment format for an operand that is not
    // a fragment would only be confusing.
    wire        row_any = row_q;
    wire [2:0]  mac_fmt = row_any ? `TNCA_FMT_F32 : r_fmt;
    wire [1:0]  mac_mode = (row_any || !r_dp) ? 2'd0 : g4 ? 2'd2 : 2'd1;

    // R42 clk2 OPREG: the lane controls shared by all sixteen MACs, registered with their operands
    reg [1:0] o_mode;
    reg [2:0] o_fmt;
    reg [1:0] o_dt, o_bdt;
    reg       o_mul;
    generate
        if (OPREG != 0) begin : g_oreg_ctl
            always @(posedge clk) begin
                o_mode <= mac_mode; o_fmt <= mac_fmt; o_dt <= r_dt; o_bdt <= r_bdt; o_mul <= row_mul;
            end
        end else begin : g_nooreg_ctl
            always @(*) begin
                o_mode = mac_mode; o_fmt = mac_fmt; o_dt = r_dt; o_bdt = r_bdt; o_mul = row_mul;
            end
        end
    endgenerate

    generate
        for (g = 0; g < VLEN; g = g + 1) begin : g_mac
            wire [31:0] fa = row_any ? acc_rd[g] : a_elem_v;
            wire [31:0] b_dpw;
            if (BW == 32) begin : g_bdp
                assign b_dpw = gv ? b_dp[g] : b_row[g*BW +: 32];
            end else begin : g_nbdp
                assign b_dpw = 32'd0;
            end
            wire [31:0] fb = row_any ? r_scale
                                     : ((MAC_DP != 0 && r_dp) || f32v) ? b_dpw
                                     : {16'd0, b_row[g*BW +: 16]};
            wire [31:0] fc = row_fma ? r_vdata[g*ELEN +: ELEN]
                           : row_mul ? 32'd0
                           : acc_rd[g];

            // R42 clk2 OPREG: the operands, one register before the lane
            reg  [31:0] o_a, o_b, o_c;
            wire [31:0] la_a, la_b, la_c;
            if (OPREG != 0) begin : g_oreg
                always @(posedge clk) begin
                    o_a <= fa; o_b <= fb; o_c <= fc;
                end
                assign la_a = o_a; assign la_b = o_b; assign la_c = o_c;
            end else begin : g_nooreg
                assign la_a = fa; assign la_b = fb; assign la_c = fc;
            end

            if (MAC_DP != 0) begin : g_lane
                tnca_mac_lane #(.CUTS(MAC_CUTS), .IN_REG(OPND_REG), .BE((FMA_IMPL / 16) % 16)) u_mac (
                    .clk(clk), .rst_n(rst_n),
                    .mode(o_mode),
                    .fmt(o_fmt), .fa(o_dt), .fb(o_bdt),
                    .a(la_a), .b(la_b), .c(la_c),
                    .sub_c(1'b0), .mul_only(o_mul), .ftz(1'b0),
                    .y(mac_y[g])
                );
            end else begin : g_fpu
                tnca_fpu_multi #(.LAT(FMA_LAT), .IN_REG(OPND_REG), .IMPL(FMA_IMPL)) u_mac (
                    .clk(clk), .rst_n(rst_n),
                    .fmt(o_fmt),
                    .a(la_a), .b(la_b), .c(la_c),
                    .sub_c(1'b0), .mul_only(o_mul), .ftz(1'b0),
                    .y(mac_y[g])
                );
            end
            assign mac_bus[g*ELEN +: ELEN] = mac_y[g];
            assign acc_rd[g] = acc_rd_bus[g*ELEN +: ELEN];
        end
    endgenerate

    //==========================================================================
    // Result tag pipeline, alongside the FMA's own registers
    //==========================================================================
    // A result lands PIPE cycles after its operands are presented.
    // Vivado evaluates an untyped sum of bit-selects at one-bit width, while
    // simulators may widen it. The explicit integer context is essential:
    // CUTS=11101 must give 4, not 0, for the result-tag pipeline and drain.
    localparam integer MAC_LAT = MAC_CUTS[0] + MAC_CUTS[1] + MAC_CUTS[2] + MAC_CUTS[3] + MAC_CUTS[4] + MAC_CUTS[5] + MAC_CUTS[6];
    localparam PIPE = ((MAC_DP != 0) ? (OPND_REG + MAC_LAT) : (FMA_LAT + OPND_REG)) + ((OPREG != 0) ? 1 : 0) + ((WREG != 0) ? 1 : 0);
    reg              tg_v   [0:PIPE-1];
    reg [ACC_W-1:0]  tg_slot[0:PIPE-1];
    reg [ROW_W-1:0]  tg_row [0:PIPE-1];
    reg [VLEN-1:0]   tg_mask[0:PIPE-1];

    wire wb_v = tg_v[PIPE-1];

    //==========================================================================
    // Accumulator file
    //==========================================================================
    reg              z_en;
    reg [ROW_W-1:0]  z_row;
    reg              direct_w;          // a.vwrite bypasses the FMA
    reg [ACC_W-1:0]  direct_slot;
    reg [ROW_W-1:0]  direct_row;
    reg [VLEN-1:0]   direct_mask;
    reg [VLEN*ELEN-1:0] direct_data;

    // R42 clk2 WREG: the lane results are registered once more (the tag pipeline is one stage longer, PIPE), and a.vwrite's
    // direct write is delayed by the same cycle (its payload registers hold the command's values until done)
    reg                  direct_w2;
    reg [VLEN*ELEN-1:0]  mac_bus_q;
    wire                 direct_we = (WREG != 0) ? direct_w2 : direct_w;
    wire [VLEN*ELEN-1:0] mac_bus_w = (WREG != 0) ? mac_bus_q : mac_bus;
    generate
        if (WREG != 0) begin : g_wreg
            always @(posedge clk) begin
                mac_bus_q <= mac_bus;
                direct_w2 <= rst_n && !flush && direct_w;
            end
        end else begin : g_nowreg
            always @(*) begin
                mac_bus_q = {(VLEN*ELEN){1'b0}};
                direct_w2 = 1'b0;
            end
        end
    endgenerate

    wire acc_w_en          = wb_v | direct_we;
    wire [ACC_W-1:0] acc_w_slot = direct_we ? direct_slot : tg_slot[PIPE-1];
    wire [ROW_W-1:0] acc_w_row  = direct_we ? direct_row  : tg_row[PIPE-1];
    wire [VLEN-1:0]  acc_w_lane = direct_we ? direct_mask : tg_mask[PIPE-1];
    wire [VLEN*ELEN-1:0] acc_w_data = direct_we ? direct_data : mac_bus_w;

    // The read port serves the engine while it is running and a.vread when it
    // is not; a.vread cannot issue while the engine is busy, so there is no
    // contention to arbitrate.
    wire [ACC_W-1:0] acc_r_slot = busy ? r_slot : ard_slot;
    wire [ROW_W-1:0] acc_r_row  = busy ? ((st == S_ROW) ? r_row : mm[ROW_W-1:0])
                                       : ard_row;

    // R42 clk2 WREG: the write port's next-cycle values, for the valid bits' pre-decoded enable (tnca_acc_rf WPRE): the tag
    // pipeline's last-but-one stage, or a.vwrite's direct write one cycle before direct_w2, dropped by flush as the tags are
    wire                 acc_wp_en   = (WREG != 0) && !flush && (tg_v[PIPE-2] || direct_w);
    wire [ACC_W-1:0]     acc_wp_slot = direct_w ? direct_slot : tg_slot[PIPE-2];
    wire [ROW_W-1:0]     acc_wp_row  = direct_w ? direct_row  : tg_row[PIPE-2];
    wire [VLEN-1:0]      acc_wp_lane = direct_w ? direct_mask : tg_mask[PIPE-2];

    tnca_acc_rf #(
        .ACC_N(ACC_N), .ACC_W(ACC_W), .ROWS(ROWS), .ROW_W(ROW_W),
        .VLEN(VLEN), .ELEN(ELEN), .WPRE(WREG)
    ) u_acc (
        .clk(clk), .rst_n(rst_n),
        .r_slot(acc_r_slot), .r_row(acc_r_row), .r_data(acc_rd_bus),
        .w_en(acc_w_en), .w_slot(acc_w_slot), .w_row(acc_w_row),
        .w_lane_en(acc_w_lane), .w_data(acc_w_data),
        .wp_en(acc_wp_en), .wp_slot(acc_wp_slot), .wp_row(acc_wp_row), .wp_lane(acc_wp_lane),
        .z_en(z_en), .z_slot(r_slot), .z_row(z_row)
    );

    assign ard_data = acc_rd_bus;

`ifndef SYNTHESIS
    // tnca_acc_rf has no write-to-read bypass (see there). That is only right
    // while nothing reads a row in the cycle it is written and uses what it
    // read: the MAC sweep and a row op are the users, so check both.
    wire acc_rd_used = ((OVL != 0) ? (st == S_MAC && b_ok && (la_n > {1'b0, a_bi5}))
                                   : (st == S_MAC && mac_go))
                       || (st == S_ROW && r_rowop != 2'd0);
    wire acc_collide = acc_rd_used && acc_w_en &&
                       ({acc_r_slot, acc_r_row} == {acc_w_slot, acc_w_row});
    // R41 T2 round 5: the registered row flags are the decode they replace.
    always @(posedge clk)
        if (rst_n && ((row_q !== (st == S_ROW)) ||
                      (row_q && ((row_mul_q !== (r_rowop == 2'd1)) || (row_fma_q !== (r_rowop == 2'd2))))))
            $display("FAIL tnca_matrix assert @%0t: registered row flags %b%b%b, st %0d rowop %0d",
                     $time, row_q, row_mul_q, row_fma_q, st, r_rowop);
    always @(posedge clk)
        if (rst_n && acc_collide) begin
            $display("FATAL: tnca_matrix read accumulator %0d row %0d in the cycle it was written",
                     acc_r_slot, acc_r_row);
            $finish;
        end
`endif

    //==========================================================================
    // Sequencer
    //==========================================================================
    //==========================================================================
    // R42 OVL: the overlapped sequencer's combinational view
    //==========================================================================
    localparam [ROW_W:0] PH_B  = 14 - VRF_LAT;        // read B ahead from this row on
    localparam [ROW_W:0] PA_MX = 13 - 2*VRF_LAT;      // last row a pending A read may start at

    wire [6:0] kk_nx    = kk + {4'd0, kstep};
    wire [7:0] bnx_vreg = r_vb + (f32v ? {1'b0, kk_nx} : elemB8 ? {3'd0, kk_nx[6:2]} : {2'd0, kk_nx[6:1]});
    wire [1:0] bnx_part = elemB8 ? kk_nx[1:0] : {kk_nx[0], 1'b0};
    wire       lastk    = (kk == k_limit - {4'd0, kstep});

    // the pending command's format
    wire       p_dpv   = (MAC_DP != 0) && p_dp;
    wire [6:0] p_klim  = (p_k == `TNCA_MMA_K16) ? 7'd16 :
                         (p_k == `TNCA_MMA_K32) ? 7'd32 : 7'd64;
    wire       p_f32v  = (MAC_F32 != 0) && p_f32;
    wire [6:0] p_aregs = p_f32v ? 7'd16
                       : p_dt[1] ? {2'd0, p_klim[6:2]} : {1'b0, p_klim[6:1]};
    wire       p_g4    = p_dpv && (p_dt == `TNCA_MMA_E4M3) && (p_bdt == `TNCA_MMA_E4M3);

    // A row issues when its B row is latched and its A register has arrived.
    wire a_ok    = (la_n > {1'b0, a_bi5});
    wire iss     = (OVL != 0) && (st == S_MAC) && b_ok && a_ok;
    wire r15     = iss && (mm == ROWS-1);
    wire endcmd  = r15 && lastk;

    wire f_fire   = f_req && vrf_valid;
    wire f_a_take = f_fire && !f_isb;
    // A B row of the running step is taken when it comes (b_row is idle
    // then); one read ahead only in the cycle row 15 issues, which is when
    // b_row is released. Earlier it is left to be answered again.
    wire f_b_take = f_fire && f_isb && (!f_nx || r15);
    wire f_take   = f_a_take || f_b_take;
    wire [5:0] la_c  = la_n + {5'd0, f_a_take && !f_pd};
    wire [5:0] lap_c = la_p + {5'd0, f_a_take &&  f_pd};
    wire b_have = b_ok || (f_fire && f_isb && !f_nx);

    // What to read next. Chosen only in a cycle that does not end a k step,
    // so every term below is the running command's and step's.
    wire pick_en = (st == S_MAC) && !r15 && (!f_req || f_take);
    wire pk_bcur = !b_have;
    wire pk_acur = b_have &&  ({1'b0, la_c} < a_regs);
    wire pk_all  = b_have && !({1'b0, la_c} < a_regs);
    wire pk_bnx  = pk_all && !lastk && (mm >= PH_B);
    wire pk_pb   = pk_all &&  lastk && p_v && (mm >= PH_B);
    // A pending A register goes into an entry the running command's last
    // step has finished with: the rows from mm on read entries >= a_bi5.
    wire pk_pa   = pk_all &&  lastk && p_v && !(mm >= PH_B) && (mm <= PA_MX)
                   && ({1'b0, lap_c} < p_aregs) && (lap_c < {1'b0, a_bi5});
    wire pk_v    = pk_bcur || pk_acur || pk_bnx || pk_pb || pk_pa;

    wire mma_st = (st == S_MAC) || (st == S_TAIL);
    assign pend_ok       = (OVL != 0) && mma_st && !p_v;
    assign cmd_slot_live = (OVL != 0) && ((mma_st && (r_slot == cmd_slot))
                                          || (p_v && (p_slot == cmd_slot)));
    assign vrf_tag  = f_tag;
    assign cur_tag  = r_tag;
    assign pend_v   = (OVL != 0) && p_v;
    assign pend_tag = p_tag;
    assign ret_v    = (OVL != 0) && q_live;
    assign ret_tag  = q_tag;

    reg  tg_last [0:PIPE-1];
    wire last_out = tg_last[PIPE-1];

    // The pending command becomes the running one.
    task promote_cmd;
        begin
            r_slot   <= p_slot;
            r_va     <= p_va;
            r_vb     <= p_vb;
            r_k      <= p_k;
            r_dt     <= p_dt;
            r_dp     <= p_dpv;
            r_f32    <= p_f32v;
            r_bdt    <= p_bdt;
            r_bar_en <= p_bar_en;
            r_bar    <= p_bar;
            r_sf_en  <= p_sf_en;
            r_sf_bar <= p_sf_bar;
            r_tag    <= p_tag;
            p_v      <= 1'b0;
            kk       <= 7'd0;
            mm       <= {(ROW_W+1){1'b0}};
            la_n     <= lap_c;
            la_p     <= 6'd0;
            f_nx     <= 1'b0;
            f_pd     <= 1'b0;
            pend_freed <= 1'b1;
            st       <= S_MAC;
        end
    endtask

`ifndef SYNTHESIS
    generate if (OVL != 0) begin : g_ovl_chk
        always @(posedge clk)
            if (rst_n && !flush && cmd_valid && (st != S_IDLE) &&
                (p_v || !mma_st || (cmd_op != 2'd1)))
                $display("FAIL tnca_matrix assert @%0t: command op %0d while st %0d pend %b",
                         $time, cmd_op, st, p_v);
    end endgenerate
`endif

    generate if (OVL == 0) begin : g_seq0
    always @(posedge clk) begin
        done_keep  <= 1'b0;
        pend_freed <= 1'b0;
    end
        always @(posedge clk) begin
            if (!rst_n || flush) begin
                st          <= S_IDLE;
                done        <= 1'b0;
                src_free    <= 1'b0;
                done_bar_en <= 1'b0;
                z_en        <= 1'b0;
                direct_w    <= 1'b0;
                row_q       <= 1'b0;
                row_mul_q   <= 1'b0;
                row_fma_q   <= 1'b0;
                for (i = 0; i < PIPE; i = i + 1) tg_v[i] <= 1'b0;
            end else begin
                done        <= 1'b0;
                src_free    <= 1'b0;
                done_bar_en <= 1'b0;
                z_en        <= 1'b0;
                direct_w    <= 1'b0;
                row_q       <= 1'b0;
                row_mul_q   <= 1'b0;
                row_fma_q   <= 1'b0;
                // R41 T2 round 5: the a.vwrite payload is copied every cycle --
                // it is read only under direct_w, the cycle after S_ROW, and r_*
                // change only in S_IDLE -- so its enable is not r_rowop's decode
                // routed to every bit (r_rowop -> direct_* CE, +1.054 ns tile 1).
                direct_slot <= r_slot;
                direct_row  <= r_row;
                direct_mask <= r_mask;
                direct_data <= r_vdata;

                // advance the result tag pipeline
                for (i = PIPE-1; i > 0; i = i - 1) begin
                    tg_v[i]    <= tg_v[i-1];
                    tg_slot[i] <= tg_slot[i-1];
                    tg_row[i]  <= tg_row[i-1];
                    tg_mask[i] <= tg_mask[i-1];
                end
                tg_v[0] <= 1'b0;

                // R42 clk2 CAPFREE: the row-op payload follows the inputs while idle (enable = the state register)
                if (CAPFREE != 0 && st == S_IDLE) begin
                    r_vdata <= cmd_vdata;
                    r_scale <= cmd_scale;
                    r_mask  <= cmd_mask;
                end

                case (st)

                //---------------------------------------------------------------
                S_IDLE: begin
                    if (cmd_valid) begin
                        r_slot   <= cmd_slot;
                        r_va     <= cmd_va;
                        r_vb     <= cmd_vb;
                        r_k      <= cmd_k;
                        r_dt     <= cmd_dt;
                        r_dp     <= (MAC_DP != 0) && cmd_dp;
                        r_gv     <= (GEMV != 0) && cmd_gv;
                        r_xoff   <= cmd_xoff;
                        r_sx     <= (GEMV >= 2) && cmd_gv && (cmd_k == 2'd3);
                        r_nx     <= cmd_vb[3:0];
                        r_bdt    <= cmd_bdt;
                        r_f32    <= (MAC_F32 != 0) && cmd_f32;
                        r_bar_en <= cmd_bar_en;
                        r_bar    <= cmd_bar;
                        r_sf_en  <= cmd_sf_en;
                        r_sf_bar <= cmd_sf_bar;
                        r_rowop  <= cmd_rowop;
                        r_row    <= cmd_row;
                        if (CAPFREE == 0) begin
                            r_vdata  <= cmd_vdata;
                            r_scale  <= cmd_scale;
                            r_mask   <= cmd_mask;
                        end
                        kk       <= {KW{1'b0}};
                        mm       <= {(ROW_W+1){1'b0}};
                        q_kk     <= {KW{1'b0}};
                        q_mm     <= {(ROW_W+1){1'b0}};
                        q_done   <= 1'b0;
                        drain    <= 4'd0;
                        la       <= 4'd0;
                        use_abuf <= 1'b0;
                        case (cmd_op)
                        2'd0: st <= S_ZERO;
                        2'd1: st <= S_LOADB;
                        default: begin
                            st        <= S_ROW;
                            row_q     <= 1'b1;
                            row_mul_q <= (cmd_rowop == 2'd1);
                            row_fma_q <= (cmd_rowop == 2'd2);
                        end
                        endcase
                        // r_k and r_dt are not latched yet: decide from the command.
                        if (cmd_op == 2'd1 && ABUF != 0 &&
                            (((MAC_F32 != 0) && cmd_f32) ||
                             (cmd_dt[1] ? ((cmd_k != `TNCA_MMA_K64) || (ABUF == 2))
                                        : ((cmd_k == `TNCA_MMA_K16) || (ABUF == 2 && cmd_k == `TNCA_MMA_K32))))) begin
                            use_abuf <= 1'b1;
                            st       <= S_LOADA;
                        end
                        // m.mmv.dp: x always goes through the buffer.
                        if (cmd_op == 2'd1 && GEMV != 0 && cmd_gv) begin
                            use_abuf <= 1'b1;
                            st       <= S_LOADA;
                        end
                    end
                end

                //---------------------------------------------------------------
                // m.zero: one row per cycle through the file's zero port
                S_ZERO: begin
                    z_en  <= 1'b1;
                    z_row <= mm[ROW_W-1:0];
                    if (mm == ROWS-1) begin
                        mm <= {(ROW_W+1){1'b0}};
                        st <= S_DONE;
                    end else begin
                        mm <= mm + 1'b1;
                    end
                end

                //---------------------------------------------------------------
                // ABUF: the A fragment's registers, one read each, before any MAC.
                S_LOADA: if (!vrf_wait) begin
                    abuf[la[ABUF_IW-1:0]] <= vrf_data;
                    if ({3'd0, la} == a_regs - 7'd1) st <= gv ? S_MAC : S_LOADB;
                    else                             la <= la + 1'b1;
                end

                //---------------------------------------------------------------
                // One vector read holds B[k][.] for the whole m sweep.
                S_LOADB: if (!vrf_wait) begin
                    for (i = 0; i < VLEN; i = i + 1)
                        b_row[i*BW +: BW] <= f32v ? b_f32[i][BW-1:0]
                                           : (MAC_DP != 0 && r_dp) ? b_dp[i][BW-1:0] : b_nd[i];
                    mm <= {(ROW_W+1){1'b0}};
                    st <= S_MAC;
                end

                //---------------------------------------------------------------
                // Nothing is issued into the MAC pipeline while the A element
                // has not arrived: tg_v[0] staying low is what stops the array
                // multiplying whatever happened to be on the bus.
                S_MAC: begin
                  // GEMV_STREAM: the next read, as soon as the file takes this one.
                  if (gvs && vrf_req && vrf_accept) begin
                    if (q_mm == ROWS-1) begin
                        q_mm <= {(ROW_W+1){1'b0}};
                        if (q_kk == k_lim - kstep) q_done <= 1'b1;
                        else                       q_kk   <= q_kk + kstep;
                    end else begin
                        q_mm <= q_mm + 1'b1;
                    end
                  end
                  if (mac_go) begin
                    tg_v[0]    <= 1'b1;
                    tg_slot[0] <= r_slot;
                    tg_row[0]  <= mm[ROW_W-1:0];
                    tg_mask[0] <= {VLEN{1'b1}};

                    if (mm == ROWS-1) begin
                        mm <= {(ROW_W+1){1'b0}};
                        if (kk == k_lim - kstep) begin
                            // The last A element and the last B row have now been
                            // read. Nothing in this command will touch the vector
                            // file again, so the fragments are free from here --
                            // PIPE cycles before the result lands.
                            src_free     <= r_sf_en;
                            src_free_bar <= r_sf_bar;
                            drain <= PIPE[3:0] + 4'd1;
                            st    <= S_DRAIN;
                        end else begin
                            kk <= kk + kstep;
                            st <= gv ? S_MAC : S_LOADB;
                        end
                    end else begin
                        mm <= mm + 1'b1;
                    end
                  end
                end

                //---------------------------------------------------------------
                // a.vwrite writes directly; a.mul.row and a.fma.row go through the
                // MAC array so they get the single rounding the ISA specifies.
                S_ROW: begin
                    if (r_rowop == 2'd0) begin
                        direct_w    <= 1'b1;
                        st <= (WREG != 0) ? S_DRAIN : S_DONE;   // R42 clk2 WREG: the direct write lands a cycle later
                    end else begin
                        tg_v[0]    <= 1'b1;
                        tg_slot[0] <= r_slot;
                        tg_row[0]  <= r_row;
                        tg_mask[0] <= r_mask;
                        drain      <= PIPE[3:0] + 4'd1;
                        st         <= S_DRAIN;
                    end
                end

                //---------------------------------------------------------------
                S_DRAIN: begin
                    if (drain == 4'd0) st <= S_DONE;
                    else               drain <= drain - 1'b1;
                end

                //---------------------------------------------------------------
                S_DONE: begin
                    done        <= 1'b1;
                    done_slot   <= r_slot;
                    done_bar_en <= r_bar_en;
                    done_bar    <= r_bar;
                    st          <= S_IDLE;
                end

                default: st <= S_IDLE;
                endcase
            end
        end
    end else begin : g_seq1
    always @(posedge clk) begin
        if (!rst_n || flush) begin
            st          <= S_IDLE;
            done        <= 1'b0;
            src_free    <= 1'b0;
            done_bar_en <= 1'b0;
            done_keep   <= 1'b0;
            pend_freed  <= 1'b0;
            z_en        <= 1'b0;
            direct_w    <= 1'b0;
            row_q       <= 1'b0;
            row_mul_q   <= 1'b0;
            row_fma_q   <= 1'b0;
            p_v         <= 1'b0;
            q_live      <= 1'b0;
            f_req       <= 1'b0;
            b_ok        <= 1'b0;
            use_abuf    <= 1'b0;
            for (i = 0; i < PIPE; i = i + 1) begin
                tg_v[i]    <= 1'b0;
                tg_last[i] <= 1'b0;
            end
        end else begin
            done        <= 1'b0;
            src_free    <= 1'b0;
            done_bar_en <= 1'b0;
            done_keep   <= 1'b0;
            pend_freed  <= 1'b0;
            z_en        <= 1'b0;
            direct_w    <= 1'b0;
            row_q       <= 1'b0;
            row_mul_q   <= 1'b0;
            row_fma_q   <= 1'b0;
            direct_slot <= r_slot;
            direct_row  <= r_row;
            direct_mask <= r_mask;
            direct_data <= r_vdata;

            // advance the result tag pipeline
            for (i = PIPE-1; i > 0; i = i - 1) begin
                tg_v[i]    <= tg_v[i-1];
                tg_slot[i] <= tg_slot[i-1];
                tg_row[i]  <= tg_row[i-1];
                tg_mask[i] <= tg_mask[i-1];
                tg_last[i] <= tg_last[i-1];
            end
            tg_v[0]    <= 1'b0;
            tg_last[0] <= 1'b0;

            //---------------------------------------------------------------
            // The vector read: what came back, and what to ask for next.
            if (f_a_take) begin
                abuf[f_pd ? la_p[4:0] : la_n[4:0]] <= vrf_data;
                if (f_pd) la_p <= la_p + 6'd1;
                else      la_n <= la_n + 6'd1;
            end
            if (f_b_take) begin
                for (i = 0; i < VLEN; i = i + 1)
                    b_row[i*BW +: BW] <= s_f32 ? b_f32[i][BW-1:0] : s_dp ? b_dp[i][BW-1:0] : b_nd[i];
                b_ok <= 1'b1;
            end
            if (f_take) f_req <= 1'b0;
            if (pick_en) begin
                f_req  <= pk_v;
                f_isb  <= pk_bcur || pk_bnx || pk_pb;
                f_nx   <= pk_bnx || pk_pb;
                f_pd   <= pk_pb || pk_pa;
                f_addr <= pk_bcur ? b_vreg
                        : pk_acur ? (r_va + {2'd0, la_c})
                        : pk_bnx  ? bnx_vreg
                        : pk_pb   ? p_vb
                        :           (p_va + {2'd0, lap_c});
                f_tag  <= (pk_bcur || pk_acur || pk_bnx) ? r_tag : p_tag;
                f_part <= pk_bcur ? b_part : pk_bnx ? bnx_part : 2'd0;
                f_e8   <= pk_pb ? p_dt[1]  : elem8;
                f_dp   <= pk_pb ? p_dpv    : dpv;
                f_bdt1 <= pk_pb ? p_bdt[1] : r_bdt[1];
                f_g4   <= pk_pb ? p_g4     : g4;
                f_f32  <= pk_pb ? p_f32v   : f32v;
            end

            // An m.mma is done when its last row's result has been written.
            if (last_out) begin
                done        <= 1'b1;
                done_slot   <= tg_slot[PIPE-1];
                done_bar_en <= q_bar_en;
                done_bar    <= q_bar;
                q_live      <= 1'b0;
                done_keep   <= ((st == S_MAC) && (r_slot == tg_slot[PIPE-1]))
                            || (p_v && (p_slot == tg_slot[PIPE-1]))
                            || (cmd_valid && (cmd_op == 2'd1) && (cmd_slot == tg_slot[PIPE-1]));
            end

            // An m.mma accepted while one runs waits here.
            if (cmd_valid && (st != S_IDLE)) begin
                p_v      <= 1'b1;
                p_slot   <= cmd_slot;
                p_va     <= cmd_va;
                p_vb     <= cmd_vb;
                p_k      <= cmd_k;
                p_dt     <= cmd_dt;
                p_dp     <= cmd_dp;
                p_f32    <= (MAC_F32 != 0) && cmd_f32;
                p_bdt    <= cmd_bdt;
                p_bar_en <= cmd_bar_en;
                p_bar    <= cmd_bar;
                p_sf_en  <= cmd_sf_en;
                p_sf_bar <= cmd_sf_bar;
                p_tag    <= cmd_tag;
                la_p     <= 6'd0;
            end

            // R42 clk2 CAPFREE: the row-op payload follows the inputs while idle (enable = the state register)
            if (CAPFREE != 0 && st == S_IDLE) begin
                r_vdata <= cmd_vdata;
                r_scale <= cmd_scale;
                r_mask  <= cmd_mask;
            end

            case (st)

            //---------------------------------------------------------------
            S_IDLE: begin
                if (cmd_valid) begin
                    r_slot   <= cmd_slot;
                    r_va     <= cmd_va;
                    r_vb     <= cmd_vb;
                    r_k      <= cmd_k;
                    r_dt     <= cmd_dt;
                    r_dp     <= (MAC_DP != 0) && cmd_dp;
                    r_bdt    <= cmd_bdt;
                    r_f32    <= (MAC_F32 != 0) && cmd_f32;
                    r_bar_en <= cmd_bar_en;
                    r_bar    <= cmd_bar;
                    r_sf_en  <= cmd_sf_en;
                    r_sf_bar <= cmd_sf_bar;
                    r_rowop  <= cmd_rowop;
                    r_row    <= cmd_row;
                    if (CAPFREE == 0) begin
                        r_vdata  <= cmd_vdata;
                        r_scale  <= cmd_scale;
                        r_mask   <= cmd_mask;
                    end
                    r_tag    <= cmd_tag;
                    kk       <= 7'd0;
                    mm       <= {(ROW_W+1){1'b0}};
                    drain    <= 4'd0;
                    la       <= 4'd0;
                    use_abuf <= 1'b0;
                    case (cmd_op)
                    2'd0: st <= S_ZERO;
                    2'd1: begin
                        // B[0] is asked for at once; A follows it (pick).
                        st       <= S_MAC;
                        use_abuf <= 1'b1;
                        b_ok     <= 1'b0;
                        la_n     <= 6'd0;
                        la_p     <= 6'd0;
                        f_req    <= 1'b1;
                        f_addr   <= cmd_vb;
                        f_tag    <= cmd_tag;
                        f_isb    <= 1'b1;
                        f_nx     <= 1'b0;
                        f_pd     <= 1'b0;
                        f_part   <= 2'd0;
                        f_e8     <= cmd_dt[1];
                        f_dp     <= (MAC_DP != 0) && cmd_dp;
                        f_bdt1   <= cmd_bdt[1];
                        f_g4     <= (MAC_DP != 0) && cmd_dp && (cmd_dt == `TNCA_MMA_E4M3)
                                                            && (cmd_bdt == `TNCA_MMA_E4M3);
                        f_f32    <= (MAC_F32 != 0) && cmd_f32;
                    end
                    default: begin
                        st        <= S_ROW;
                        row_q     <= 1'b1;
                        row_mul_q <= (cmd_rowop == 2'd1);
                        row_fma_q <= (cmd_rowop == 2'd2);
                    end
                    endcase
                end
            end

            //---------------------------------------------------------------
            S_ZERO: begin
                z_en  <= 1'b1;
                z_row <= mm[ROW_W-1:0];
                if (mm == ROWS-1) begin
                    mm <= {(ROW_W+1){1'b0}};
                    st <= S_DONE;
                end else begin
                    mm <= mm + 1'b1;
                end
            end

            //---------------------------------------------------------------
            // One row a cycle, k outer and m inner as before; a row waits
            // only for a B row or an A register that has not arrived.
            S_MAC: if (iss) begin
                tg_v[0]    <= 1'b1;
                tg_slot[0] <= r_slot;
                tg_row[0]  <= mm[ROW_W-1:0];
                tg_mask[0] <= {VLEN{1'b1}};

                if (mm == ROWS-1) begin
                    mm <= {(ROW_W+1){1'b0}};
                    // b_row is the next step's from here, if it came in
                    // this cycle; a read ahead still out is now the step's.
                    if (!f_b_take) b_ok <= 1'b0;
                    f_nx <= 1'b0;
                    if (lastk) begin
                        // The fragments have been read for the last time.
                        src_free     <= r_sf_en;
                        src_free_bar <= r_sf_bar;
                        tg_last[0]   <= 1'b1;
                        q_live       <= 1'b1;
                        q_bar_en     <= r_bar_en;
                        q_bar        <= r_bar;
                        q_tag        <= r_tag;
                        if (p_v) promote_cmd;
                        else     st <= S_TAIL;
                    end else begin
                        kk <= kk_nx;
                    end
                end else begin
                    mm <= mm + 1'b1;
                end
            end

            //---------------------------------------------------------------
            // Nothing left to issue: the last results are on their way.
            S_TAIL: begin
                if (p_v) begin
                    b_ok <= 1'b0;
                    promote_cmd;
                end else if (last_out && !cmd_valid) begin
                    st <= S_IDLE;
                end
            end

            //---------------------------------------------------------------
            S_ROW: begin
                if (r_rowop == 2'd0) begin
                    direct_w    <= 1'b1;
                    st <= (WREG != 0) ? S_DRAIN : S_DONE;   // R42 clk2 WREG: the direct write lands a cycle later
                end else begin
                    tg_v[0]    <= 1'b1;
                    tg_slot[0] <= r_slot;
                    tg_row[0]  <= r_row;
                    tg_mask[0] <= r_mask;
                    drain      <= PIPE[3:0] + 4'd1;
                    st         <= S_DRAIN;
                end
            end

            //---------------------------------------------------------------
            S_DRAIN: begin
                if (drain == 4'd0) st <= S_DONE;
                else               drain <= drain - 1'b1;
            end

            //---------------------------------------------------------------
            S_DONE: begin
                done        <= 1'b1;
                done_slot   <= r_slot;
                done_bar_en <= r_bar_en;
                done_bar    <= r_bar;
                st          <= S_IDLE;
            end

            default: st <= S_IDLE;
            endcase
        end
    end
    end endgenerate

endmodule
