//==============================================================================
// tnca_tensor -- TensorMap descriptors, RF windows, and the transfer engine
//
// THE THREE OBJECTS, KEPT APART (arch overview sec 7.1)
//
//   descriptor    what the data IS      base, extents, strides, dtype, padding
//   window        where it may LAND     a range of vector registers
//   hint          how it will be USED   ignorable, and ignored here
//
// They are separate because their lifetimes are: a descriptor outlives many
// transfers, a window is reused every pipeline stage, and a hint may be wrong
// without anything breaking. Sec 1.4 is the load-bearing one -- the second half
// of a TensorMap cannot change an address, a value, an access or an order. This
// engine does not read it at all, which is the strongest form that can take.
//
// A WINDOW IS REGISTER ALIASING, NOT A SCRATCHPAD (sec 5.2)
//
// It names vector registers and nothing else: no byte pointer, no general
// indexed load, no residency for software objects, no storage of its own.
// Without those restrictions it would be a scratchpad under a new name, and
// removing the scratchpad is the whole design. The window is also the bounds
// check: a transfer that would run past `len` registers faults instead of
// corrupting a neighbouring allocation.
//
// SNAPSHOTS (sec 7.4)
//
// td.load copies the descriptor into a slot. A transfer reads that copy, so a
// later td.load cannot change a command already issued and no command ever sees
// a half-updated descriptor. Sec 7.4 puts this above replacement policy in
// importance, and it is why the engine copies rather than re-reading per line.
//
// ORDER OF OPERATIONS (sec 12.11): snapshot, coordinates, addresses, bounds,
// expand into transactions, place into the window, pad, signal ONE completion.
// Step eight happens once per command whatever step five expanded into, which
// is what makes the operation counts in mb.arm a static property.
//
// GEOMETRY (ISA sec 9D.3, 9E; R38 tensor descriptors, aligned with the TMA
// contract Triton exposes on NVIDIA GPUs)
//
// Rank 1 to 5. Dimension 0 is the outermost, dimension rank-1 the contiguous
// one. A box of block_shape[0..r-1] elements is moved between memory and a
// window in which it is flat row-major: a "row" is one run of the contiguous
// dimension, and the rows are the outer dimensions in odometer order.
// Internally every rank is normalised to five positions with the contiguous
// dimension last; the positions a lower rank does not use have extent 1,
// block 1, stride 0 and coordinate 0, so they are always in bounds and the
// walk below never needs to know the rank.
//
// Coordinates are SIGNED and may point anywhere: before the tensor, past it,
// or straddling an edge, and the contiguous coordinate need not be aligned to
// anything. An element is in bounds when 0 <= coord + index < extent in every
// dimension. Out-of-bounds elements of a load are filled -- zero, or the
// dtype's quiet NaN under padding mode 3 -- and are never read; out-of-bounds
// elements of a store are not written. Padding mode 2 turns any
// out-of-bounds element into DESCRIPTOR_FAULT instead.
//
// What the engine still requires (each checked, each a DESCRIPTOR_FAULT):
// an innermost stride of one element, a box row that is a whole number of
// 8-byte units, every block dimension in 1..256, and a box that fits its
// window. TENSOR_MAX_RANK reports 5. The base and the outer strides may have
// any alignment -- a strict superset of the TMA contract, which wants 16.
//
// A box row that does not start on an 8-byte boundary -- a misaligned base,
// stride or contiguous coordinate, which can differ row to row -- is the one
// case that is not a straight copy: each 8-byte unit of the row is then
// assembled from two memory words. Loads fetch both words of such a unit and
// shift; stores shift the window's units the other way and write each memory
// word through its byte enables, so a store touches exactly the in-bounds
// bytes of its box.
//==============================================================================
`include "tnca_defs.vh"

module tnca_tensor #(
    parameter VLEN      = 16,
    parameter ELEN      = 32,
    parameter RCTX_W    = 1,
    parameter DESC_N    = 16,
    parameter DESC_W    = 4,
    parameter WIN_N     = 32,
    parameter WIN_W     = 5,
    parameter BAR_W     = 5,
    parameter MEM_DW    = 64,
    parameter MEM_BYTES = 8,
    parameter TAG_W     = 4,        // engine-local tag
    parameter NTAG      = 16,
    // The timed FPGA path registers the coordinate product; legacy core-sim
    // keeps the original single-cycle product-and-accumulate timing.
    parameter MUL_PIPE  = 1,
    // The transposed window write (ISA sec 9E mod[5]). 0: not built (the
    // corner-turn buffer and its states are removed); 1: 16-bit elements
    // (capability `tensor_transpose`); 2: 16-bit and 1-byte elements
    // (adds `tensor_transpose_8bit`, R41 Stage 2 X8).
    parameter HAS_XPOSE = 0,
    // R41 G4: the line-wide, multi-command path (default 0: the engine that
    // existed before, port and all). 1 needs the core's 64-byte line port:
    // the port becomes one line wide (PORT_DW 512) with PTAG_W-bit tags, a
    // transfer whose every row is whole 64-byte lines inside the tensor moves
    // as line requests through LSLOT_N line buffers, and up to CMD_N such
    // commands are in flight at once. Every other transfer (and every
    // descriptor load) runs the original word walk, placed into a line.
    parameter LINE_ENGINE = 0,
    // R42 lineelig: half-line rows (default 0: the engine as it was). With
    // LINE_ENGINE and 1, a transfer whose every row is a whole number of
    // 32-byte pieces, in the tensor, with 32-byte-aligned row starts and
    // outer strides -- and that the whole-line rule above does not take --
    // also moves as line requests, one per 32-byte piece: the piece's line
    // is read (or its 32 bytes written through byte enables) and the piece
    // goes to, or comes from, 8 lanes of its window register through the
    // lane enables. A 16 x 16 fp16 tile (rows of 32 bytes) is such a box.
    parameter LINE_HALF = 0,
    parameter LSLOT_N   = 32,
    parameter LSLOT_W   = 5,
    parameter CMD_N     = 8,
    parameter CMD_W     = 3,
    parameter PTAG_W    = TAG_W,
    parameter PORT_DW   = MEM_DW,
    parameter PORT_BYTES= MEM_BYTES,
    // R42 clk2 (tnca_core CLKFIX2 bit 6; 0 = the engine as it was, cycle for cycle): the whole-box-inside-the-tensor test
    // (g_inside: five 64-bit adds and compares of the normalised coordinates) is registered, and the padding-mode-2 fault that
    // used it in S_TCHK is raised from S_TMUL's last cycle instead (one cycle later, before the walk has touched memory);
    // the line-engine eligibility (le_elig, le_half) reads the register. S_TMUL always runs a cycle after S_TCHK, and the
    // coordinates do not change between S_TSETUP and the walk, so the register is current when it is read.
    parameter TCHK_REG  = 0,
    // R42 clk2 (CLKFIX2 bit 12): a register stage at the memory request port. Without it the request is a combinational
    // function of t_unit / t_ps (address adders, in-bounds compares, byte-lane shifts) and the tile's network interface continues the
    // same path into the mesh's input FIFO (run-3 image: 1,648 endpoints, 14-19 levels, worst slack +0.71 ns at 10 ns). One cycle of
    // request latency, no loss of throughput (the stage accepts when empty or when its content leaves).
    parameter TREQ_REG  = 0,
    // R42 clk2 (CLKFIX2 bit 14): the request stage with a skid entry (two entries; the walk's ready is a register, not the port's ready). Needs TREQ_REG. Same latency
    // and throughput as the one-entry stage; the port's ready no longer reaches the walk's enables (l_in_ready -> sr_data / sr_next: 348 endpoints at -0.54 ns in cand_Z).
    parameter TREQ2     = 0,
    // R42 clk3t (CLKFIX2 bit 24, TXF_MULOP): the starting-address multiplier takes its operands from registers (c[p], s[p] for the position about to be
    // multiplied, loaded a cycle ahead from the next value of t_mp), not through the position mux. The 64 x 64 product maps to a cascade of DSP
    // blocks without internal registers; the mux (two LUT levels, 65 loads on t_mp) and the cascade (A -> M -> ALU x 3-4) were one path (link 1c:
    // `t_mp_reg -> mul_q_reg`, DSP cell delay 3.82 ns). The registers are the DSP's A/B input registers. Cycle-exact: the operand register holds
    // the same pair the mux would have shown in every S_TMUL cycle (S_TCHK loads the first position's pair).
    parameter TXF_MULOP = 0,
    // R42 clk3t (CLKFIX2 bit 25, TXF_BOXEL): the box element count's fold (S_DWAIT words 14-18, S_LDFOLD) multiplies by a registered factor (box_factor of the
    // next step, computed a cycle ahead; the first step of a fold still reads dl_buf directly) and the product is a 21 x 9 multiply (a factor is 1..256 or the
    // saturation value 2^20, so the wide product reduces to one DSP and a flag): link 1c `dl_word_reg -> dl_boxel_reg / box_mul_return2` 17-18 levels.
    // Same dl_boxel value in every step (checked by tools/r42/clk3t/box_mul_check.py over the whole domain); no cycles.
    parameter TXF_BOXEL = 0,
    // R42 clk3t (CLKFIX2 bit 26, TXF_XLANE): the transposed write's destination row (register index and lane enables) from shifts and a masked compare, not
    // a 32 x 32 multiply and 32-bit compares: a destination row is 4, 8 or 16 bytes (1-byte elements) or 8, 16, 32 bytes (16-bit), the geometry S_TCHK enforces
    // (xrow_ok), so the row offset is the row index shifted by a per-transfer constant and the lane enables are a block compare. link 1c `x_q_reg / x_held_reg ->
    // vw_lane_en_reg` 19 levels with a DSP multiply. Same values in every reachable state; no cycles.
    parameter TXF_XLANE = 0,
    // R42 clk3t (CLKFIX2 bit 27, TXF_MULSPLIT; needs TXF_MULOP and MUL_PIPE): the product register of the starting-address multiplier holds the three partial products of the low 64 bits
    // (a_l * b_l, and the low 32 bits of a_l * b_h and a_h * b_l) instead of the 64-bit result, each a 32 x 32 multiply that maps to a two-block DSP cascade (the 64 x 64 product was a cascade of
    // four blocks); the S_TMUL add takes them in one three-operand add (t_acc + pp_ll + ((pp_lh + pp_hl) << 32)). Same stage, same cycle count; the low 64 bits are equal by algebra.
    parameter TXF_MULSPLIT = 0,
    // The matrix stream (needs LINE_ENGINE). A load with layout 1 (mod[4:3])
    // has no window: its lines leave on ms_*, one at a time in the order they
    // were issued, for the matrix unit's m.mmv.dp.async stream form. A line in
    // flight then holds a line buffer and no vector register, which is what
    // bounds a windowed weight load (a context names 64 registers and a line
    // takes 50-90 cycles). The command completes when its last line has left.
    parameter MTX_STREAM = 0
) (
    input  wire                     clk,
    input  wire                     rst_n,
    input  wire                     flush,

    // ---- descriptor / window management (single cycle, from X) ----
    input  wire                     cfg_valid,
    input  wire [1:0]               cfg_op,      // 0 td.load 1 td.release
                                                 // 2 w.def   3 w.release
    input  wire [DESC_W-1:0]        cfg_desc,
    input  wire [WIN_W-1:0]         cfg_win,
    input  wire [63:0]              cfg_addr,    // TensorMap address
    input  wire [7:0]               cfg_wbase,
    input  wire [7:0]               cfg_wlen,

    // ---- transfer command ----
    input  wire                     cmd_valid,
    input  wire                     cmd_store,
    input  wire [DESC_W-1:0]        cmd_desc,
    input  wire [WIN_W-1:0]         cmd_win,
    // The coordinates: Sb, Sb+1, ... Sb+4 (ISA sec 9E), one per descriptor
    // dimension in descriptor order. Only the first `rank` are used.
    input  wire [63:0]              cmd_c0,
    input  wire [63:0]              cmd_c1,
    input  wire [63:0]              cmd_c2,
    input  wire [63:0]              cmd_c3,
    input  wire [63:0]              cmd_c4,
    input  wire [5:0]               cmd_sb,      // which register Sb is
    input  wire [2:0]               cmd_esz,     // log2 element bytes
    input  wire                     cmd_xpose,   // mod[5]
    input  wire [1:0]               cmd_layout,  // mod[4:3]; 0, and 1 with MTX_STREAM
    input  wire                     cmd_bar_en,
    input  wire [BAR_W-1:0]         cmd_bar,
    input  wire [RCTX_W-1:0]        cmd_rctx,
    // The PC of the instruction that issued this transfer. A geometry fault
    // is detected cycles later, after the core has moved on, and TRAP_PC must
    // name the instruction that caused it -- not whichever one the core
    // happens to be executing when the fault surfaces.
    input  wire [63:0]              cmd_pc,
    // The issuing instruction's predicate (sec 2.2). All-or-nothing: see
    // the ISA's sec 9E note. An inactive command performs no access and
    // still signals its completion once.
    input  wire                     cmd_active,

    output wire                     busy,

    output reg                      done,
    output reg                      done_bar_en,
    output reg  [BAR_W-1:0]         done_bar,
    output reg                      fault,
    output reg  [7:0]               fault_code,
    // A fault is asynchronous: by the time the geometry is checked the core
    // may be issuing from another RCTX. These say which RCTX and which PC.
    output reg  [RCTX_W-1:0]        fault_rctx,
    output reg  [63:0]              fault_pc,
    // Set together with `done` when the transfer faulted. The barrier
    // releases its waiter rather than leaving it to block forever (ISA sec
    // 10), and this is how it knows the operation it is counting failed.
    output reg                      done_err,

    // ---- window write port (into the vector register file) ----
    output reg                      vw_en,
    output reg  [RCTX_W-1:0]        vw_rctx,
    output reg  [7:0]               vw_idx,
    output reg  [VLEN-1:0]          vw_lane_en,
    output reg  [VLEN*ELEN-1:0]     vw_data,
    // The register file took the write presented this cycle. Low while
    // vw_en is high, the file gave the bank to the writeback stage (which
    // has it first: R39-00 B4); the write is held and presented again.
    input  wire                     vw_ready,

    // ---- window read port (a store's source), held until vr_valid ----
    output wire                     vr_req,
    output wire [RCTX_W-1:0]        vr_rctx,
    output wire [7:0]               vr_idx,
    input  wire                     vr_valid,
    input  wire [VLEN*ELEN-1:0]     vr_data,

    // ---- memory port (one word request per cycle; one line with LINE_ENGINE) ----
    output wire                     mem_req_valid,
    input  wire                     mem_req_ready,
    output wire [63:0]              mem_req_addr,
    output wire                     mem_req_we,
    output wire [PORT_BYTES-1:0]    mem_req_be,
    output wire [PORT_DW-1:0]       mem_req_wdata,
    output wire [PTAG_W-1:0]        mem_req_tag,
    input  wire                     mem_rsp_valid,
    input  wire [PTAG_W-1:0]        mem_rsp_tag,
    input  wire [PORT_DW-1:0]       mem_rsp_rdata,

    // ---- R41 G4 (LINE_ENGINE): anything in flight, and per issuing context ----
    output wire                     busy_any,
    output wire [(1<<RCTX_W)-1:0]   inflight_rctx,

    // ---- matrix stream (MTX_STREAM): the next line, held until taken ----
    output wire                     ms_valid,
    output wire [VLEN*ELEN-1:0]     ms_data,
    input  wire                     ms_take
);

    integer i;

    // The word walk's own port (the original engine's mem_req_*/mem_rsp_*).
    wire                     lg_req_valid, lg_req_ready, lg_req_we;
    wire [63:0]              lg_req_addr;
    wire [MEM_BYTES-1:0]     lg_req_be;
    wire [MEM_DW-1:0]        lg_req_wdata;
    wire [TAG_W-1:0]         lg_req_tag;
    wire                     lg_rsp_valid;
    wire [TAG_W-1:0]         lg_rsp_tag;
    wire [MEM_DW-1:0]        lg_rsp_rdata;

    //==========================================================================
    // Window table
    //==========================================================================
    reg [WIN_N-1:0] win_v;
    reg [7:0]       win_base [0:WIN_N-1];
    reg [7:0]       win_len  [0:WIN_N-1];

    //==========================================================================
    // Descriptor table -- the snapshot, parsed. Dimension j of the
    // descriptor is d_*j, in descriptor order (0 outermost).
    //==========================================================================
    reg [DESC_N-1:0] desc_v;
    reg [63:0] d_base   [0:DESC_N-1];
    reg [63:0] d_e0 [0:DESC_N-1], d_e1 [0:DESC_N-1], d_e2 [0:DESC_N-1],
               d_e3 [0:DESC_N-1], d_e4 [0:DESC_N-1];
    reg [63:0] d_s0 [0:DESC_N-1], d_s1 [0:DESC_N-1], d_s2 [0:DESC_N-1],
               d_s3 [0:DESC_N-1], d_s4 [0:DESC_N-1];
    // The box's element count, saturated at 2^20, worked out while the
    // TensorMap's tail is still arriving (S_DWAIT, words 14-18: one multiply a
    // word), so the per-transfer window check is a shift and a compare rather
    // than five multiplies in series -- which, in S_TCHK, was the device's
    // worst path once the matrix loop was gone (10.1 ns post-synthesis).
    reg [20:0] d_boxel [0:DESC_N-1];
    reg [20:0] dl_boxel, t_boxel;
    reg [31:0] d_b0 [0:DESC_N-1], d_b1 [0:DESC_N-1], d_b2 [0:DESC_N-1],
               d_b3 [0:DESC_N-1], d_b4 [0:DESC_N-1];
    reg [7:0]  d_rank   [0:DESC_N-1];
    reg [7:0]  d_dtype  [0:DESC_N-1];
    reg [7:0]  d_pad    [0:DESC_N-1];

    //==========================================================================
    // Engine states
    //==========================================================================
    localparam S_IDLE   = 5'd0,
               S_DLOAD  = 5'd1,   // fetching a 256-byte TensorMap
               S_DWAIT  = 5'd2,
               S_DPARSE = 5'd3,
               S_TSETUP = 5'd4,   // copy and normalise the snapshot
               S_TCHK   = 5'd5,   // geometry
               S_TMUL   = 5'd6,   // starting address, one multiply a cycle
               S_TRUN   = 5'd7,   // load: one box unit at a time
               S_TDRAIN = 5'd8,
               S_SRUN   = 5'd9,   // store: one memory word at a time
               S_SREAD  = 5'd10,  // store: reading a window register
               S_SDRAIN = 5'd11,
               S_DONE   = 5'd12,
               S_FAULT  = 5'd13,
               S_XRUN   = 5'd14,  // transposed: one column block, down the rows
               S_XDRAIN = 5'd15,
               S_XWRITE = 5'd16;

    reg [4:0] st;

    // --- descriptor load state ---
    reg [DESC_W-1:0] dl_slot;
    reg [63:0]       dl_addr;
    reg [4:0]        dl_word;        // 0..31
    reg [63:0]       dl_buf [0:31];

    // --- command, as issued ---
    reg               t_store;
    // Which trap a fault raises: DESCRIPTOR_FAULT for geometry, and
    // ILLEGAL_INSTRUCTION for an encoding this engine does not execute.
    reg  [7:0]        t_fcode;
    reg [DESC_W-1:0]  t_desc;
    reg [WIN_W-1:0]   t_win;
    reg [63:0]        cc0, cc1, cc2, cc3, cc4;   // coordinates, descriptor order
    reg [5:0]         t_sb;
    reg [2:0]         t_esz;
    reg               t_xpose;
    reg               t_bar_en;
    reg [BAR_W-1:0]   t_bar;
    reg [RCTX_W-1:0]  t_rctx;
    reg [63:0]        t_pc;

    // --- the transfer, normalised: position 4 is the contiguous dimension,
    //     positions below 5-rank are unused (extent 1, block 1, stride 0,
    //     coordinate 0) ---
    reg [63:0]        t_base;
    reg [63:0]        t_e0, t_e1, t_e2, t_e3, t_e4;
    reg [63:0]        t_s0, t_s1, t_s2, t_s3, t_s4;
    reg [31:0]        t_b0, t_b1, t_b2, t_b3, t_b4;
    reg [63:0]        t_c0, t_c1, t_c2, t_c3, t_c4;
    reg [7:0]         t_rank;
    reg [7:0]         t_dtype;
    reg [7:0]         t_pad;
    reg [7:0]         t_wbase;
    reg [7:0]         t_wlen;

    // --- derived per transfer ---
    reg [63:0]        t_E;           // contiguous extent in bytes
    reg [63:0]        t_CB;          // contiguous coordinate in bytes (signed)
    reg [31:0]        t_row_bytes;   // block[4] * element size
    reg [31:0]        t_row_units;   // t_row_bytes / 8
    reg [63:0]        t_fill;        // what an out-of-bounds load byte becomes

    // --- the starting-address accumulation (S_TMUL) ---
    reg [2:0]         t_mp;          // position being multiplied
    reg [63:0]        t_acc;

    // --- the walk: an odometer over positions 0..3, with the address of
    //     each level's current index kept so a carry is one add ---
    reg [31:0]        t_i0, t_i1, t_i2, t_i3;
    reg [63:0]        t_P0, t_P1, t_P2, t_P3;  // t_P3: this row's element-0 address
    reg [31:0]        t_unit;        // load: box unit; store: memory word
    reg [31:0]        t_flat;        // this row's byte offset in the window
    reg               t_half;        // load: second word of a split unit
    reg [TAG_W-2:0]   t_slot;

    assign busy = (st != S_IDLE);

    //==========================================================================
    // R41 G4 LINE_ENGINE: line slots (the line buffers) and command records
    //==========================================================================
    localparam LE = (LINE_ENGINE != 0);
    localparam LH = LE && (LINE_HALF != 0);   // R42: half-line rows
    localparam [4:0] S_LRUN = 5'd17,    // load: one 64-byte line request a step
                     S_LSREAD = 5'd18,  // store: reading the line's window register
                     S_LSRUN = 5'd19,   // store: one 64-byte line request
                     S_LEND = 5'd20,    // the command is issued; the engine is free
                     S_LDLOAD = 5'd21,  // td.load: the TensorMap's four lines, all in flight
                     S_LDWAIT = 5'd22,
                     S_LDFOLD = 5'd23;  // the box element count, one dimension a step
    reg [2:0] dlq, dlr;                    // lines requested / back
    // Store: the next line's register is read while this line waits for
    // the port (a window's lines are consecutive registers), so a store
    // issues a line a cycle when the register file answers in one.
    reg                  pf_v;
    reg [VLEN*ELEN-1:0]  sr_next;
    reg  [LSLOT_N-1:0]   ls_v, ls_rdy, ls_st;
    // Matrix stream: which slots hold stream lines (they are not written to a
    // window), the slots in issue order, and the registered line on offer.
    localparam MS = (MTX_STREAM != 0) && (LINE_ENGINE != 0);
    reg                  t_ms;               // the command being walked is a stream load
    reg  [LSLOT_N-1:0]   ls_ms;
    reg  [LSLOT_W-1:0]   mq [0:LSLOT_N-1];
    reg  [LSLOT_W-1:0]   mq_rd, mq_wr;
    reg  [LSLOT_W:0]     mq_cnt;
    reg                  mo_v;
    reg  [VLEN*ELEN-1:0] mo_data;
    wire [LSLOT_W-1:0]   mq_head  = mq[mq_rd];
    wire                 mq_ready = MS && (mq_cnt != {(LSLOT_W+1){1'b0}}) && ls_v[mq_head] && ls_rdy[mq_head];
    wire                 mo_load  = mq_ready && (!mo_v || ms_take);
    assign ms_valid = MS && mo_v;
    assign ms_data  = mo_data;
    reg  [CMD_W-1:0]     ls_cid  [0:LSLOT_N-1];
    reg  [7:0]           ls_vreg [0:LSLOT_N-1];
    reg  [RCTX_W-1:0]    ls_rctx [0:LSLOT_N-1];
    reg  [VLEN*ELEN-1:0] ls_data [0:LSLOT_N-1];
    // R42 half-line rows. A load's slot holds a whole line of which one 32-byte
    // half is wanted: ls_h the slot is a piece, ls_hs the half of the line that
    // holds it, ls_hd the half of the window register it goes to. t_lh: the
    // command being issued moves pieces; t_pn: the piece of the current row.
    reg  [LSLOT_N-1:0]   ls_h, ls_hs, ls_hd;
    reg                  t_lh;
    reg  [7:0]           t_pn;
    reg  [CMD_N-1:0]     cm_v, cm_open;
    reg  [9:0]           cm_cnt  [0:CMD_N-1];
    reg                  cm_ben  [0:CMD_N-1];
    reg  [BAR_W-1:0]     cm_bar  [0:CMD_N-1];
    reg  [RCTX_W-1:0]    cm_rctx [0:CMD_N-1];
    reg  [CMD_W-1:0]     t_cid;              // the line command being issued
    reg  [31:0]          t_line;             // line of the current row
    wire [31:0]          t_row_lines = t_row_bytes >> 6;
    wire [7:0]           l_vreg = t_wbase + t_flat[13:6] + t_line[7:0];
    // R42 half-line rows (hm): t_line stays 0, t_flat is the window byte offset of the
    // current piece (it advances by 32 a request), t_ps the piece's address, t_pn counts
    // the row's pieces. The next register of a store is wanted only after a register's
    // second piece (t_flat[5]), when a piece after this one exists.
    wire                 hm = LH && t_lh;
    wire [31:0]          t_row_pcs = t_row_bytes >> 5;
    wire                 l_more = hm ? !(last_row && ({24'd0, t_pn} + 32'd1 == t_row_pcs))
                                     : !(last_row && (t_line + 32'd1 == t_row_lines));   // a line after this one
    wire                 pf_req = (st == S_LSRUN) && !pf_v && l_more && (!hm || t_flat[5]);
    // R42 clk2 TCHK_REG: the vector-file request of the store's register prefetch no longer waits for l_more (the odometer's
    // last-row compares and the line count: a 16-20 level cone into the vector file's bank arbitration). On the last line of
    // the last row the request is one read of a register nobody uses; its answer is not taken (every user of pf_req below
    // still has l_more in it), and pf_v, set only by a taken answer or cleared by S_LSREAD, is not touched by it.
    wire                 pf_req_vr = (TCHK_REG != 0) ? ((st == S_LSRUN) && !pf_v && (!hm || t_flat[5])) : pf_req;
    wire [63:0]          l_addr = t_ps + {26'd0, t_line, 6'd0};

    reg [LSLOT_W-1:0] lfree, lrdy_slot;
    reg               lfree_have, lrdy_have;
    reg [CMD_W-1:0]   cfree, cdone;
    reg               cfree_have, cdone_have;
    always @(*) begin
        lfree = {LSLOT_W{1'b0}}; lfree_have = 1'b0;
        lrdy_slot = {LSLOT_W{1'b0}}; lrdy_have = 1'b0;
        for (i = LSLOT_N-1; i >= 0; i = i - 1) begin
            if (!ls_v[i]) begin lfree = i[LSLOT_W-1:0]; lfree_have = 1'b1; end
            if (ls_v[i] && ls_rdy[i] && !ls_ms[i]) begin lrdy_slot = i[LSLOT_W-1:0]; lrdy_have = 1'b1; end
        end
        cfree = {CMD_W{1'b0}}; cfree_have = 1'b0;
        cdone = {CMD_W{1'b0}}; cdone_have = 1'b0;
        for (i = CMD_N-1; i >= 0; i = i - 1) begin
            if (!cm_v[i]) begin cfree = i[CMD_W-1:0]; cfree_have = 1'b1; end
            if (cm_v[i] && !cm_open[i] && (cm_cnt[i] == 10'd0)) begin cdone = i[CMD_W-1:0]; cdone_have = 1'b1; end
        end
    end
    wire line_busy = LE && ((|ls_v) || (|cm_v));
    assign busy_any = busy || line_busy;
    genvar gr, gc;
    generate if (LINE_ENGINE != 0) begin : g_infl
        for (gr = 0; gr < (1 << RCTX_W); gr = gr + 1) begin : g_r
            wire [CMD_N-1:0] hit;
            for (gc = 0; gc < CMD_N; gc = gc + 1) begin : g_c
                assign hit[gc] = cm_v[gc] && (cm_rctx[gc] == gr);
            end
            assign inflight_rctx[gr] = |hit;
        end
    end else begin : g_no_infl
        assign inflight_rctx = {(1<<RCTX_W){1'b0}};
    end endgenerate

    //==========================================================================
    // The fill value: zero, or the dtype's quiet NaN repeated across the
    // 8-byte unit. Elements are aligned inside a unit, so a byte of the unit
    // takes the fill byte in the same position. ISA sec 9D.3 dtype codes.
    //==========================================================================
    reg [63:0] fill_nan;
    reg        dtype_float;
    reg [2:0]  dtype_lg;             // log2 bytes of the dtype
    always @(*) begin
        fill_nan = 64'd0; dtype_float = 1'b0; dtype_lg = 3'd0;
        case (t_dtype)
        8'd0: begin fill_nan = {4{16'h7E00}};     dtype_float = 1'b1; dtype_lg = 3'd1; end // FP16
        8'd1: begin fill_nan = {4{16'h7FC0}};     dtype_float = 1'b1; dtype_lg = 3'd1; end // BF16
        8'd2: begin fill_nan = {2{32'h7FC00000}}; dtype_float = 1'b1; dtype_lg = 3'd2; end // FP32
        8'd3: begin dtype_lg = 3'd0; end                                                  // INT8
        8'd4: begin dtype_lg = 3'd1; end                                                  // INT16
        8'd5: begin dtype_lg = 3'd2; end                                                  // INT32
        8'd6: begin dtype_lg = 3'd3; end                                                  // INT64
        8'd7: begin fill_nan = {8{8'h7F}};        dtype_float = 1'b1; dtype_lg = 3'd0; end // FP8 E4M3
        8'd8: begin fill_nan = {8{8'h7F}};        dtype_float = 1'b1; dtype_lg = 3'd0; end // FP8 E5M2
        8'd9: begin fill_nan = 64'h7FF8000000000000; dtype_float = 1'b1; dtype_lg = 3'd3; end // FP64
        default: ;
        endcase
    end

    //==========================================================================
    // Row bounds. A row is in bounds when every outer position's coordinate
    // plus index lies in [0, extent). Signed: a negative coordinate is an
    // ordinary out-of-bounds position, not a huge one.
    //==========================================================================
    function in_dim;
        input [63:0] c;
        input [31:0] i;
        input [63:0] e;
        reg   [32:0] lo;
        reg   [31:0] hi0, hi1;
        reg          valid0, valid1;
        begin
            // Evaluate both upper halves before the low-half carry arrives.
            // Preserve the original 64-bit wrapping sum, including a negative
            // coordinate crossing zero and a positive sum crossing bit 63.
            // This avoids serial 64-bit addition and comparison carry chains
            // on the descriptor issue path; it adds no state or latency.
            lo = {1'b0, c[31:0]} + {1'b0, i};
            hi0 = c[63:32];
            hi1 = hi0 + 32'd1;
            valid0 = !hi0[31] && ((hi0 < e[63:32]) ||
                     ((hi0 == e[63:32]) && (lo[31:0] < e[31:0])));
            valid1 = !hi1[31] && ((hi1 < e[63:32]) ||
                     ((hi1 == e[63:32]) && (lo[31:0] < e[31:0])));
            in_dim = lo[32] ? valid1 : valid0;
        end
    endfunction

    // R41 T2: each position's in-bounds bit is a register, written with its
    // index wherever the index is written (t_v*), so the row's validity is
    // an AND of four flops rather than four 64-bit compares in front of the
    // load/store requests, the odometer and the slot writes. t_rowv_c is
    // the comparison it replaces; a bench assertion compares the two.
    reg  [3:0] t_v;
    wire t_rowv   = &t_v;
    wire t_rowv_c = in_dim(t_c0, t_i0, t_e0) && in_dim(t_c1, t_i1, t_e1) &&
                    in_dim(t_c2, t_i2, t_e2) && in_dim(t_c3, t_i3, t_e3);

    // The odometer's next step. Position 3 moves fastest.
    wire inc3 = (t_i3 + 32'd1 < t_b3);
    wire inc2 = !inc3 && (t_i2 + 32'd1 < t_b2);
    wire inc1 = !inc3 && !inc2 && (t_i1 + 32'd1 < t_b1);
    wire inc0 = !inc3 && !inc2 && !inc1 && (t_i0 + 32'd1 < t_b0);
    wire last_row = !inc3 && !inc2 && !inc1 && !inc0;

    //==========================================================================
    // Contiguous-dimension byte ranges. Offsets are relative to the address of
    // the row's element 0 (t_P3), in bytes, signed. The valid bytes are
    // [0, t_E); the box row is [t_CB, t_CB + t_row_bytes).
    //==========================================================================
    // Where this row's box starts within an 8-byte word: (row address +
    // contiguous offset) mod 8. Constant along a row, and possibly different
    // from row to row (an outer stride need not be a multiple of 8).
    // R41 T2: t_ps = t_P3 + t_CB, written with t_P3. r_m is its low three
    // bits ((t_P3 + t_CB) mod 8, as before), and the box row's first word,
    // t_P3 + t_CBa, is t_ps with them cleared -- so the request addresses
    // are one add from registers, not four.
    reg  [63:0] t_ps;
    wire [2:0]  r_m   = t_ps[2:0];
    // (The box's first byte rounded down to its word, relative to t_P3, was
    // t_CBa = t_CB - r_m; t_P3 + t_CBa = t_ps & ~7.)

    // A byte j (0..7) of an 8-byte group starting at byte offset `g` is
    // valid when lo <= j < hi, with lo/hi computed once per group.
    function [7:0] byte_range;
        input [63:0] lo;   // signed
        input [63:0] hi;   // signed
        integer      j;
        begin
            for (j = 0; j < 8; j = j + 1)
                byte_range[j] = ($signed({61'd0, j[2:0]}) >= $signed(lo)) &&
                                ($signed({61'd0, j[2:0]}) <  $signed(hi));
        end
    endfunction

    // ---- loads: unit t_unit of the box row ----
    // The unit's 8 bytes are box-row bytes [8k, 8k+8): memory bytes
    // [t_CB + 8k, t_CB + 8k + 8), taken from the words at t_CBa + 8k and,
    // when misaligned, the next one.
    //
    // Every in-bounds test below is on w0 = 8*t_unit - r_m, the offset of the
    // unit's low word from the box row's first byte, against bounds that are
    // constant for the whole transfer (timing-008): the tests were 64-bit
    // adds, subtracts, a max/min and eight range compares rebuilt from t_CB
    // and t_E in every cycle, in front of the request's valid and from there
    // the memory's write enables -- the device's worst path once the core's
    // had been cut (7.0 ns post-synthesis). The bounds depend only on t_CB,
    // t_E and t_row_bytes, which S_TCHK sets and nothing changes until the
    // next transfer, and S_TMUL always runs at least one cycle between S_TCHK
    // and the walk, so a copy registered every cycle is current by then.
    //   load, low word in the tensor:  ld_wlo in (-8, t_E)   <=> w0 in (K1, K2)
    //   load, high word:               ld_whi in (-8, t_E)   <=> w0 in (K1-8, K2-8)
    //   store, byte j of the word:     in [0, t_E) and in the box row
    //                                  <=> w0 + j in [max(0,-t_CB), min(t_row_bytes, t_E-t_CB))
    wire signed [63:0] bnd_k1 = -64'sd8 - $signed(t_CB);
    wire signed [63:0] bnd_k2 = $signed(t_E) - $signed(t_CB);
    wire signed [63:0] bnd_lo = $signed(t_CB) < 0 ? -$signed(t_CB) : 64'sd0;
    wire signed [63:0] bnd_hi = (bnd_k2 < $signed({32'd0, t_row_bytes})) ? bnd_k2
                                                                       : $signed({32'd0, t_row_bytes});
    reg  signed [63:0] q_k1, q_k2, q_k1h, q_k2h;
    reg  signed [63:0] q_lo [0:7];
    reg  signed [63:0] q_hi [0:7];
    integer bj;
    always @(posedge clk) begin
        q_k1  <= bnd_k1;
        q_k2  <= bnd_k2;
        q_k1h <= bnd_k1 - 64'sd8;
        q_k2h <= bnd_k2 - 64'sd8;
        for (bj = 0; bj < 8; bj = bj + 1) begin
            q_lo[bj] <= bnd_lo - bj;
            q_hi[bj] <= bnd_hi - bj;
        end
    end
    wire signed [63:0] w0 = $signed({29'd0, t_unit, 3'd0}) - $signed({61'd0, r_m});

    wire [63:0] ld_g    = t_CB  + {29'd0, t_unit, 3'd0};  // first byte of the unit
    wire        ld_nlo  = t_rowv && (w0 > q_k1) && (w0 < q_k2);
    wire        ld_nhi  = t_rowv && (r_m != 3'd0) && (w0 > q_k1h) && (w0 < q_k2h);
    wire [7:0]  ld_keep = t_rowv ? byte_range(64'd0 - ld_g, t_E - ld_g) : 8'd0;
    wire [31:0] ld_off  = t_flat + {t_unit[28:0], 3'd0};  // byte offset in the window
    wire [7:0]  ld_vreg = t_wbase + ld_off[13:6];
    wire [3:0]  ld_lane = ld_off[5:2];

    // ---- stores: memory word t_unit of the box row ----
    // Word k is memory bytes [t_CBa + 8k, +8). Its bytes are written when
    // they are both inside the tensor and inside the box row.
    wire [31:0] st_nwords = t_row_units + ((r_m != 3'd0) ? 32'd1 : 32'd0);
    // R42 clk2 TCHK_REG: "this is the row's last unit" (t_unit + 1 == t_row_units for the load walk, == st_nwords for the store walk) is a
    // flag, not a 32-bit add and compare in front of the odometer's 64-bit enables. t_unit is 0 at a row's start, where the test is a compare of
    // registers with the constant 1; a step to t_unit + 1 registers the test for the next unit, from t_unit + 2 (row_units and r_m do not change
    // inside a row). tu0_q says t_unit is 0.
    reg  tu0_q, lastp_ld_q, lastp_st_q;
    wire last_ld = (TCHK_REG != 0) ? (tu0_q ? (t_row_units == 32'd1) : lastp_ld_q) : (t_unit + 32'd1 == t_row_units);
    wire last_st = (TCHK_REG != 0) ? (tu0_q ? (st_nwords == 32'd1)   : lastp_st_q) : (t_unit + 32'd1 == st_nwords);
    reg  [7:0]  st_be;
    integer bk;
    always @(*)
        for (bk = 0; bk < 8; bk = bk + 1)
            st_be[bk] = t_rowv && (w0 >= q_lo[bk]) && (w0 < q_hi[bk]);
    // The window unit that word k's high bytes come from is unit k; its low
    // bytes come from unit k-1 (st_prev) when misaligned.
    wire        st_has_cur = (t_unit < t_row_units);
    wire [31:0] st_off  = t_flat + {t_unit[28:0], 3'd0};
    wire [7:0]  st_vreg = t_wbase + st_off[13:6];
    wire [2:0]  st_u    = st_off[5:3];

    //==========================================================================
    // Load slots. A box unit that needs memory takes one slot until both of
    // its words (or its one) are back; the tag is {slot, which word}.
    //==========================================================================
    localparam NSLOT  = NTAG / 2;
    localparam SLOT_W = TAG_W - 1;

    reg [NSLOT-1:0] sl_v, sl_nlo, sl_nhi, sl_glo, sl_ghi;
    reg [63:0]      sl_dlo  [0:NSLOT-1];
    reg [63:0]      sl_dhi  [0:NSLOT-1];
    reg [7:0]       sl_vreg [0:NSLOT-1];
    reg [3:0]       sl_lane [0:NSLOT-1];
    reg [7:0]       sl_keep [0:NSLOT-1];
    reg [2:0]       sl_m    [0:NSLOT-1];   // the row's misalignment

    wire [NSLOT-1:0] sl_done = sl_v & (sl_glo | ~sl_nlo) & (sl_ghi | ~sl_nhi);

    reg [SLOT_W-1:0] free_slot, done_slot;
    reg              have_slot, have_done;
    always @(*) begin
        free_slot = {SLOT_W{1'b0}}; have_slot = 1'b0;
        done_slot = {SLOT_W{1'b0}}; have_done = 1'b0;
        for (i = NSLOT-1; i >= 0; i = i - 1) begin
            if (!sl_v[i])   begin free_slot = i[SLOT_W-1:0]; have_slot = 1'b1; end
            if (sl_done[i]) begin done_slot = i[SLOT_W-1:0]; have_done = 1'b1; end
        end
    end

    // The finished unit: shift the word pair into place, then put the fill
    // wherever a byte is outside the tensor.
    wire [63:0]  dn_lo   = sl_dlo[done_slot];
    wire [63:0]  dn_hi   = sl_dhi[done_slot];
    wire [2:0]   dn_m    = sl_m[done_slot];
    wire [127:0] dn_pair = {dn_hi, dn_lo} >> {dn_m, 3'b000};
    wire [7:0]   dn_keep = sl_keep[done_slot];
    reg  [63:0]  dn_data;
    integer      dk;
    always @(*)
        for (dk = 0; dk < 8; dk = dk + 1)
            dn_data[dk*8 +: 8] = dn_keep[dk] ? dn_pair[dk*8 +: 8] : t_fill[dk*8 +: 8];

    //==========================================================================
    // Store state: the window register being read, and the previous unit
    //==========================================================================
    reg               sr_v;          // sr_data holds window register sr_idx
    reg [7:0]         sr_idx;
    reg [VLEN*ELEN-1:0] sr_data;
    reg [63:0]        st_prev;
    reg [NTAG-1:0]    tg_v;          // store: outstanding write responses

    wire [63:0] st_cur  = st_has_cur ? sr_data[st_u*64 +: 64] : 64'd0;
    wire [63:0] st_word = (r_m == 3'd0) ? st_cur
                        : ((st_cur << {r_m, 3'b000}) |
                           (st_prev >> {(4'd8 - {1'b0, r_m}), 3'b000}));
    wire        st_need_reg = st_has_cur && !(sr_v && (sr_idx == st_vreg));

    reg [TAG_W-1:0] free_tag;
    reg             have_tag;
    always @(*) begin
        free_tag = {TAG_W{1'b0}}; have_tag = 1'b0;
        for (i = NTAG-1; i >= 0; i = i - 1)
            if (!tg_v[i]) begin free_tag = i[TAG_W-1:0]; have_tag = 1'b1; end
    end

    assign vr_req  = (st == S_SREAD) || (LE && ((st == S_LSREAD) || pf_req_vr));
    assign vr_rctx = t_rctx;
    assign vr_idx  = (LE && (st == S_LSREAD)) ? l_vreg : (LE && (st == S_LSRUN)) ? l_vreg + 8'd1 : st_vreg;

    //==========================================================================
    // TRANSPOSED WRITE (ISA sec 9E mod[5]) -- rank 2, 16-bit elements, and
    // 1-byte elements when HAS_XPOSE >= 2 (R41 X8: e4m3, e5m2, int8 -- the
    // engine moves bytes and never interprets them).
    //
    // A source tile of R rows x C columns lands as C rows x R columns, flat
    // row-major: window element (c, r) = source element (r, c). Memory
    // returns 8-byte units of one source ROW, which are slices of 8/esz
    // different destination rows, and the window is written through
    // 32-bit lane enables -- so writing each element where it belongs
    // would clobber its neighbour in a 16-bit lane. Instead the engine
    // corner-turns: it reads one column block down every row into xbuf,
    // then writes the 8/esz completed destination rows, each as whole
    // lanes. xbuf is XR_MAX units, the hardware cost of the feature.
    // It uses normalised positions 3 (rows) and 4 (columns).
    //==========================================================================
    localparam [31:0] XR_MAX = 32'd16;
    reg  [31:0] x_row;                 // current source row
    reg  [63:0] r_row_base;
    wire [63:0] x_unit_addr = r_row_base + {29'd0, t_unit, 3'd0};
    wire        x_row_oob   = !in_dim(t_c3, x_row, t_e3);
    wire [63:0] x_cols_left = (t_e4 > t_c4) ? (t_e4 - t_c4) : 64'd0;
    wire [31:0] x_cols_ok   = (x_cols_left >= {32'd0, t_b4}) ? t_b4 : x_cols_left[31:0];
    wire [31:0] x_valid_bytes = x_row_oob ? 32'd0 : (x_cols_ok << t_esz);
    wire [31:0] x_unit_off  = {t_unit[28:0], 3'd0};
    wire        x_unit_oob_c = x_row_oob || (x_unit_off >= x_valid_bytes);
    // R41 T2: x_unit_oob is a register, written with x_row and t_unit by
    // the transposed walk from the same test on their new values (x_oob_f).
    // It was t_c3/t_e3 -> in_dim -> compare -> the zero write's reset pins
    // on all of xbuf (x8 tile-1 screen, 1,726 endpoints at +0.668 ns).
    reg         x_oob_q;
    wire        x_unit_oob = x_oob_q;
    function x_oob_f;
        input [31:0] row;
        input [31:0] unit;
        reg [32:0] lo;
        reg [31:0] hi0, hi1;
        reg valid0, valid1;
        begin
            // Same wrapped signed-coordinate test as in_dim, expressed
            // locally for synthesis tools that cannot nest Verilog functions.
            lo = {1'b0, t_c3[31:0]} + {1'b0, row};
            hi0 = t_c3[63:32];
            hi1 = hi0 + 32'd1;
            valid0 = !hi0[31] && ((hi0 < t_e3[63:32]) ||
                     ((hi0 == t_e3[63:32]) && (lo[31:0] < t_e3[31:0])));
            valid1 = !hi1[31] && ((hi1 < t_e3[63:32]) ||
                     ((hi1 == t_e3[63:32]) && (lo[31:0] < t_e3[31:0])));
            x_oob_f = !(lo[32] ? valid1 : valid0) ||
                      ({unit[28:0], 3'd0} >= (x_cols_ok << t_esz));
        end
    endfunction
    wire [31:0] x_rem       = x_valid_bytes - x_unit_off;
    wire [3:0]  x_nkeep     = (x_rem >= 32'd8) ? 4'd8 : x_rem[3:0];
    reg  [7:0]  x_keep_mask;
    integer km_i;
    always @(*) begin
        x_keep_mask = 8'd0;
        for (km_i = 0; km_i < 8; km_i = km_i + 1)
            if (km_i < x_nkeep) x_keep_mask[km_i] = 1'b1;
    end

    reg  [16*64-1:0] xbuf;             // unit r at [r*64 +: 64]
    reg  [3:0]  xt_row  [0:NTAG-1];    // which buffered row a tag fills
    reg  [7:0]  xt_keep [0:NTAG-1];
    wire [3:0]  x_rsp_row    = xt_row[lg_rsp_tag];
    wire [7:0]  x_rsp_kbits  = xt_keep[lg_rsp_tag];
    reg  [63:0] x_rsp_keep;
    integer xk;
    always @(*)
        for (xk = 0; xk < 8; xk = xk + 1)
            x_rsp_keep[xk*8 +: 8] = {8{x_rsp_kbits[xk]}};
    reg  [63:0] r_base0;
    reg  [3:0]  x_q;
    // R41 T2: S_XWRITE advances x_q every cycle, whether or not the register
    // file takes the write, and x_held says it did not -- so x_q ran one
    // ahead and x_qe, the row being written, is one less. x_q's enable no
    // longer waits for vw_ready, which came from the bank write arbitration
    // across the core (w_en -> wr_ok -> vw_hold -> x_q, x8 screens).
    reg         x_held;
    wire [3:0]  x_qe = x_q - {3'd0, x_held};
    always @(posedge clk)
        x_held <= rst_n && !flush && (st == S_XWRITE) && vw_hold;
    // 16-bit elements: a unit is four elements, so one column block is four
    // destination rows, and a destination row of R elements is 2R bytes
    // with R in {4, 8, 16}. 1-byte elements (HAS_XPOSE >= 2, x_b): a unit
    // is eight elements -- eight destination rows a block -- and a row is R
    // bytes, still whole 32-bit lanes inside one register. x_b is a
    // constant 0 on an engine built without it, so the 16-bit engine's
    // logic is what it was.
    localparam  X8 = (HAS_XPOSE >= 2);
    wire        x_b = X8 && (t_esz == 3'd0);
    wire [3:0]  x_per_unit   = x_b ? 4'd8 : 4'd4;
    wire [31:0] x_drow_bytes = x_b ? t_b3 : (t_b3 << 1);
    wire [31:0] x_ddst_m  = ((x_b ? (t_unit << 3) : (t_unit << 2)) + {28'd0, x_qe}) * x_drow_bytes;
    // R42 clk3t TXF_XLANE: S_TCHK has refused every transposed transfer whose destination row is not 4, 8 or 16 bytes (1-byte elements) or 8, 16, 32 bytes
    // (16-bit elements), so x_drow_bytes is 2^x_lgd_q (x_lgd_q = 2..5, registered from t_b3 and the element size, constant from S_TMUL on) and x_qe is below
    // x_per_unit (8 or 4) in every cycle that presents a write: the destination row's byte offset is the row index {unit, qe} shifted by x_lgd_q, and the
    // lane enables are the lanes of its row: lane0 is a multiple of the lane count, so a lane is enabled when its index agrees with lane0 above the count.
    reg  [2:0] x_lgd_q;
    reg  [3:0] x_lmask_q;
    always @(posedge clk) begin
        x_lgd_q   <= (x_b ? 3'd0 : 3'd1) + (t_b3[4] ? 3'd4 : t_b3[3] ? 3'd3 : 3'd2);
        x_lmask_q <= (x_b ? (t_b3[4] ? 4'b1100 : t_b3[3] ? 4'b1110 : 4'b1111)
                          : (t_b3[4] ? 4'b1000 : t_b3[3] ? 4'b1100 : 4'b1110));
    end
    wire [11:0] x_idx   = x_b ? {t_unit[8:0], x_qe[2:0]} : {t_unit[9:0], x_qe[1:0]};
    wire [11:0] x_dd    = x_idx << (x_lgd_q - 3'd2);     // bits 13:2 of the destination row's byte offset
    wire [7:0]  x_vreg  = (TXF_XLANE != 0) ? (t_wbase + x_dd[11:4]) : (t_wbase + x_ddst_m[13:6]);
    wire [3:0]  x_lane0 = (TXF_XLANE != 0) ? x_dd[3:0] : x_ddst_m[5:2];
    wire        xrow_ok = ((t_esz == 3'd1) || x_b) &&
                          ((t_b3 == 32'd4) || (t_b3 == 32'd8) || (t_b3 == 32'd16));
    reg  [VLEN-1:0]      x_lanes;
    reg  [VLEN*ELEN-1:0] x_data;
    integer xh, xl;
    always @(*) begin
        x_lanes = {VLEN{1'b0}};
        for (xl = 0; xl < VLEN; xl = xl + 1)
            if (TXF_XLANE != 0) begin
                if (((xl ^ {28'd0, x_lane0}) & {28'd0, x_lmask_q}) == 32'd0) x_lanes[xl] = 1'b1;
            end else if ((xl >= x_lane0) && (xl < x_lane0 + (x_drow_bytes >> 2)))
                x_lanes[xl] = 1'b1;
        x_data = {(VLEN*ELEN){1'b0}};
        if (HAS_XPOSE != 0) begin
            if (x_b)
                // Byte (c, r) of the destination row: byte x_q of unit r.
                for (xh = 0; xh < 4*VLEN; xh = xh + 1)
                    case (t_b3[4:0])
                    5'd4:  x_data[xh*8 +: 8] = xbuf[((xh & 3)  * 64 + x_qe * 8) +: 8];
                    5'd8:  x_data[xh*8 +: 8] = xbuf[((xh & 7)  * 64 + x_qe * 8) +: 8];
                    default: x_data[xh*8 +: 8] = xbuf[((xh & 15) * 64 + x_qe * 8) +: 8];
                    endcase
            else
                for (xh = 0; xh < 2*VLEN; xh = xh + 1)
                    case (t_b3[4:0])
                    5'd4:  x_data[xh*16 +: 16] = xbuf[((xh & 3)  * 64 + x_qe * 16) +: 16];
                    5'd8:  x_data[xh*16 +: 16] = xbuf[((xh & 7)  * 64 + x_qe * 16) +: 16];
                    default: x_data[xh*16 +: 16] = xbuf[((xh & 15) * 64 + x_qe * 16) +: 16];
                    endcase
        end
    end

    //==========================================================================
    // Memory requests
    //==========================================================================
    // Load: unit t_unit, its low word unless t_half (or only the high word
    // is needed).
    wire        ld_issue_hi = t_half || !ld_nlo;
    wire        ld_req = (st == S_TRUN) && (ld_nlo || ld_nhi) &&
                         (t_half || have_slot);
    // t_P3 + ld_wlo = (t_ps & ~7) + 8*t_unit, and + 8 for the high word.
    wire [60:0] ld_alo  = t_ps[63:3] + {29'd0, t_unit};
    wire [60:0] ld_ahi  = ld_alo + 61'd1;
    wire [63:0] ld_addr = {(ld_issue_hi ? ld_ahi : ld_alo), 3'b000};
    wire [SLOT_W-1:0] ld_slot = t_half ? t_slot : free_slot;

    wire        st_req = (st == S_SRUN) && t_rowv && !st_need_reg &&
                         (st_be != 8'd0) && have_tag;

    wire        x_req  = (st == S_XRUN) && !x_unit_oob && have_tag;
    wire        dl_issue = (st == S_DLOAD);

    // The fields are steered by the state, not by which request is valid:
    // each request is only ever valid in its own state, so the two agree
    // whenever a field is looked at, and the late valids stay out of the
    // address and enables (timing-008).
    wire st_is_store = (st == S_SRUN);
    assign lg_req_valid = dl_issue || ld_req || st_req || x_req;
    assign lg_req_addr  = dl_issue      ? (dl_addr + {56'd0, dl_word, 3'd0})
                         : (st == S_TRUN) ? ld_addr
                         : st_is_store    ? {ld_alo, 3'b000}   // t_P3 + st_g
                         :                  x_unit_addr;
    assign lg_req_we    = st_is_store;
    assign lg_req_be    = st_is_store ? st_be : {MEM_BYTES{1'b0}};
    assign lg_req_wdata = st_is_store ? st_word : {MEM_DW{1'b0}};
    // The descriptor load is serial -- one word outstanding at a time -- so it
    // needs exactly one tag.
    assign lg_req_tag   = dl_issue       ? {TAG_W{1'b0}}
                         : (st == S_TRUN) ? {ld_slot, ld_issue_hi}
                         :                  free_tag;

    // R41 T2: one handshake per state. Each request is valid only in its own
    // state (dl_issue S_DLOAD, ld_req S_TRUN, st_req S_SRUN, x_req S_XRUN),
    // so in each state its own fire equals lg_req_valid && lg_req_ready --
    // without the other states' request logic (the load/store row bounds,
    // t_rowv and st_be) in front of the transposed walk and its xbuf writes.
    // lg_req_ready does not depend on lg_req_valid (tnca_mem_mux).
    wire dl_fire = dl_issue && lg_req_ready;
    wire ld_fire = ld_req   && lg_req_ready;
    wire st_fire = st_req   && lg_req_ready;
    wire x_fire  = x_req    && lg_req_ready;

    //==========================================================================
    // R41 G4: the port. Without LINE_ENGINE it is the word walk's, unchanged.
    // With it: one 64-byte line wide; a line request (S_LRUN, S_LSRUN) carries
    // tag {1, line slot}; a word request is placed in its line (address kept,
    // enables and data shifted to the word) with tag {0, word tag}, and its
    // response word is taken back out of the line. Only the walk issues, one
    // request in one state at a time, so the two never compete.
    //==========================================================================
    // The request as the walk produces it (rq_*_i) and the port ready it sees (rq_ready): the port's own, or with TREQ_REG the stage's.
    wire                     rq_valid_i, rq_we_i, rq_ready;
    wire [63:0]              rq_addr_i;
    wire [PORT_BYTES-1:0]    rq_be_i;
    wire [PORT_DW-1:0]       rq_wdata_i;
    // The same byte enables / data before the word's lane shift, and whether a lane shift (by the request address' bits [5:3]) applies: with
    // TREQ_REG the stage holds these and the shift sits behind it, so the stage's inputs do not wait for the shifter (t_unit -> address[5:3] -> 512 lanes).
    wire [PORT_BYTES-1:0]    rq_be_pre;
    wire [PORT_DW-1:0]       rq_wd_pre;
    wire                     rq_sh_i;
    wire [PTAG_W-1:0]        rq_tag_i;
    wire l_req = LE && ((st == S_LRUN) || (st == S_LSRUN)) && lfree_have;
    // A TensorMap at a line-aligned address is read as four line requests,
    // tagged {0, 1, line}; any other address takes the word sequence.
    wire d_req = LE && (st == S_LDLOAD) && (dlq < 3'd4);
    wire d_fire = d_req && rq_ready;
    wire d_rsp = LE && mem_rsp_valid && !mem_rsp_tag[PTAG_W-1] && mem_rsp_tag[PTAG_W-2];
    wire l_fire = l_req && rq_ready;
    wire l_rsp  = LE && mem_rsp_valid && mem_rsp_tag[PTAG_W-1];
    // (zero-extended: without the line engine PTAG_W may be narrower than LSLOT_W)
    wire [PTAG_W+LSLOT_W-1:0] l_rsp_tag_z = {{LSLOT_W{1'b0}}, mem_rsp_tag};
    wire [LSLOT_W-1:0] l_rsp_slot = l_rsp_tag_z[LSLOT_W-1:0];
    wire [PORT_DW+511:0] l_rsp_data_z = {512'd0, mem_rsp_rdata};   // likewise for PORT_DW
    generate if (LINE_ENGINE != 0) begin : g_line_port
        reg [2:0] lo_off [0:NTAG-1];
        always @(posedge clk)
            if (lg_req_valid && lg_req_ready) lo_off[lg_req_tag] <= lg_req_addr[5:3];
        //----------------------------------------------------------------------
        // R41 G4 transposed-load line buffer. The transposed walk reads one
        // 8-byte unit down every source row for each column block, so the
        // same source line is requested once per block. The first request of
        // a line goes to memory as before; the whole line that comes back is
        // kept (XB lines, one per source row of a tile), and the walk's later
        // units of that line are answered from it, one a cycle, without a
        // memory request. The buffer lives for one command: it is emptied
        // when a command starts and by any write, so it never returns data
        // older than the command's own reads.
        //----------------------------------------------------------------------
        localparam XB = 16;
        reg  [XB-1:0]  xb_v, xb_f;                 // allocated, filled
        (* ram_style = "distributed" *) reg [511:0] xb_d [0:XB-1];
        reg  [3:0]     xf_e [0:NTAG-1];            // the entry a memory read fills
        reg  [NTAG-1:0] xf_v;
        integer xi;
        // The entry of a line is its source row (x_row, at most 16 rows a
        // tile), so the lookup is that row's entry: filled, and holding the
        // line this unit falls in -- the line index within the row, from the
        // row base's offset in its line, compared in a few bits instead of a
        // 16-way address compare in front of the port's valid.
        wire [9:0]     x_ls  = {4'd0, r_row_base[5:0]} + {1'b0, t_unit[5:0], 3'b000};
        wire [7:0]     x_li  = {4'd0, x_ls[9:6]};
        reg  [7:0]     xb_li [0:XB-1];
        reg  [7:0]     xf_li [0:NTAG-1];
        wire [3:0]     xh_e  = x_row[3:0];
        wire           xh    = xb_v[xh_e] && xb_f[xh_e] && (xb_li[xh_e] == x_li) && (t_unit[31:6] == 26'd0);
        wire x_hit  = x_req && xh;
        wire mem_lg = mem_rsp_valid && !mem_rsp_tag[PTAG_W-1] && !mem_rsp_tag[PTAG_W-2];
        reg                lr_v;
        reg  [TAG_W-1:0]   lr_tag;
        reg  [MEM_DW-1:0]  lr_data;
        wire lr_free = !lr_v || !mem_lg;           // the local answer leaves this cycle
        wire port_ok = rq_ready && !l_req && !d_req;
        assign lg_req_ready  = lr_free && (x_hit || port_ok);
        wire lg_mem = lg_req_valid && !x_hit && lr_free;
        wire x_alloc = x_req && !x_hit && lr_free && port_ok;
        // a memory read that fills its entry (not one being taken by a new line this cycle)
        wire x_fill  = mem_lg && xf_v[mem_rsp_tag[TAG_W-1:0]] &&
                       !(x_alloc && (xf_e[mem_rsp_tag[TAG_W-1:0]] == xh_e));
        wire xb_clear = (st == S_TSETUP) || (lg_req_valid && lg_req_we) || (l_req && (st == S_LSRUN));
        always @(posedge clk) begin
            if (!rst_n || flush || xb_clear) begin
                xb_v <= {XB{1'b0}}; xb_f <= {XB{1'b0}}; xf_v <= {NTAG{1'b0}};
            end else begin
                if (x_alloc) begin
                    xb_v[xh_e] <= 1'b1; xb_f[xh_e] <= 1'b0;
                    for (xi = 0; xi < NTAG; xi = xi + 1)
                        if (xf_e[xi] == xh_e) xf_v[xi] <= 1'b0;     // an older fill of this entry
                    xf_v[lg_req_tag] <= 1'b1; xf_e[lg_req_tag] <= xh_e; xf_li[lg_req_tag] <= x_li;
                end
                if (x_fill) begin
                    xb_f[xf_e[mem_rsp_tag[TAG_W-1:0]]] <= 1'b1;
                    xb_li[xf_e[mem_rsp_tag[TAG_W-1:0]]] <= xf_li[mem_rsp_tag[TAG_W-1:0]];
                end
                if (mem_lg && !(x_alloc && (lg_req_tag == mem_rsp_tag[TAG_W-1:0])))
                    xf_v[mem_rsp_tag[TAG_W-1:0]] <= 1'b0;
            end
            if (x_fill)
                xb_d[xf_e[mem_rsp_tag[TAG_W-1:0]]] <= mem_rsp_rdata[511:0];
            if (!rst_n || flush) lr_v <= 1'b0;
            else if (x_hit && lr_free) begin
                lr_v <= 1'b1; lr_tag <= lg_req_tag;
                lr_data <= xb_d[xh_e] >> {lg_req_addr[5:3], 6'b000000};
            end else if (lr_v && !mem_lg) lr_v <= 1'b0;
        end
        assign rq_valid_i = l_req || d_req || lg_mem;
        assign rq_addr_i  = l_req ? l_addr : d_req ? (dl_addr + {58'd0, dlq[1:0], 6'd0}) : lg_req_addr;
        assign rq_we_i    = l_req ? (st == S_LSRUN) : d_req ? 1'b0 : lg_req_we;
        // R42 half-line rows: a store's piece is written through the byte enables of its half of
        // the line, from the register's half it sits in (written to both halves of the data).
        wire [PORT_BYTES-1:0] hl_be   = ({PORT_BYTES{1'b1}} >> (PORT_BYTES/2)) << (t_ps[5] ? PORT_BYTES/2 : 0);
        wire [VLEN*ELEN/2-1:0] hl_half = t_flat[5] ? sr_data[VLEN*ELEN-1 -: VLEN*ELEN/2] : sr_data[VLEN*ELEN/2-1:0];
        assign rq_sh_i    = !(l_req || d_req);
        assign rq_be_pre  = (l_req && hm && (st == S_LSRUN)) ? hl_be
                             : (l_req || d_req) ? {PORT_BYTES{1'b1}}
                             : {{(PORT_BYTES-MEM_BYTES){1'b0}}, lg_req_be};
        assign rq_wd_pre  = (l_req && hm) ? {2{hl_half}}
                             : l_req ? sr_data
                             : {{(PORT_DW-MEM_DW){1'b0}}, lg_req_wdata};
        assign rq_be_i    = rq_sh_i ? (rq_be_pre << {lg_req_addr[5:3], 3'b000}) : rq_be_pre;
        assign rq_wdata_i = rq_sh_i ? (rq_wd_pre << {lg_req_addr[5:3], 6'b000000}) : rq_wd_pre;
        assign rq_tag_i   = l_req ? {1'b1, {(PTAG_W-1-LSLOT_W){1'b0}}, lfree}
                             : d_req ? {2'b01, {(PTAG_W-4){1'b0}}, dlq[1:0]}
                             : {1'b0, {(PTAG_W-1-TAG_W){1'b0}}, lg_req_tag};
        assign lg_rsp_valid  = mem_lg || lr_v;
        assign lg_rsp_tag    = mem_lg ? mem_rsp_tag[TAG_W-1:0] : lr_tag;
        assign lg_rsp_rdata  = mem_lg ? (mem_rsp_rdata >> {lo_off[mem_rsp_tag[TAG_W-1:0]], 6'b000000}) : lr_data;
    end else begin : g_word_port
        assign rq_valid_i = lg_req_valid;
        assign lg_req_ready  = rq_ready;
        assign rq_addr_i  = lg_req_addr;
        assign rq_we_i    = lg_req_we;
        assign rq_be_i    = lg_req_be;
        assign rq_wdata_i = lg_req_wdata;
        assign rq_be_pre  = rq_be_i;
        assign rq_wd_pre  = rq_wdata_i;
        assign rq_sh_i    = 1'b0;
        assign rq_tag_i   = lg_req_tag;
        assign lg_rsp_valid  = mem_rsp_valid;
        assign lg_rsp_tag    = mem_rsp_tag;
        assign lg_rsp_rdata  = mem_rsp_rdata;
    end endgenerate

    generate if (TREQ_REG != 0 && TREQ2 != 0) begin : g_rqreg2
        reg                  v0, v1;
        reg  [63:0]          a0, a1;
        reg                  w0, w1, s0, s1;
        reg  [PORT_BYTES-1:0] b0, b1;
        reg  [PORT_DW-1:0]   d0, d1;
        reg  [PTAG_W-1:0]    t0, t1;
        wire head_free = !v0 || mem_req_ready;      // the head is empty or leaves this cycle
        assign rq_ready = !v1;                       // a register: the skid entry is empty
        always @(posedge clk) begin
            if (!rst_n) begin v0 <= 1'b0; v1 <= 1'b0; end
            else if (head_free) begin
                if (v1) begin v0 <= 1'b1; v1 <= 1'b0; end                  // skid -> head; the walk is not ready, nothing is taken
                else v0 <= rq_valid_i;                                      // walk -> head
            end else if (!v1 && rq_valid_i) v1 <= 1'b1;                     // head stays: walk -> skid
            if (head_free) begin
                if (v1) begin a0 <= a1; w0 <= w1; b0 <= b1; d0 <= d1; s0 <= s1; t0 <= t1; end
                else begin a0 <= rq_addr_i; w0 <= rq_we_i; b0 <= rq_be_pre; d0 <= rq_wd_pre; s0 <= rq_sh_i; t0 <= rq_tag_i; end
            end
            if (!head_free && !v1) begin a1 <= rq_addr_i; w1 <= rq_we_i; b1 <= rq_be_pre; d1 <= rq_wd_pre; s1 <= rq_sh_i; t1 <= rq_tag_i; end
        end
        assign mem_req_valid = v0;
        assign mem_req_addr  = a0;
        assign mem_req_we    = w0;
        assign mem_req_be    = s0 ? (b0 << {a0[5:3], 3'b000}) : b0;
        assign mem_req_wdata = s0 ? (d0 << {a0[5:3], 6'b000000}) : d0;
        assign mem_req_tag   = t0;
    end else if (TREQ_REG != 0) begin : g_rqreg
        reg                  rq_v;
        reg  [63:0]          rq_a;
        reg                  rq_w;
        reg  [PORT_BYTES-1:0] rq_b;
        reg  [PORT_DW-1:0]   rq_d;
        reg                  rq_s;
        reg  [PTAG_W-1:0]    rq_t;
        assign rq_ready = !rq_v || mem_req_ready;
        always @(posedge clk) begin
            if (!rst_n) rq_v <= 1'b0;
            else if (rq_ready) rq_v <= rq_valid_i;
            if (rq_ready) begin
                rq_a <= rq_addr_i; rq_w <= rq_we_i; rq_b <= rq_be_pre; rq_d <= rq_wd_pre; rq_s <= rq_sh_i; rq_t <= rq_tag_i;
            end
        end
        assign mem_req_valid = rq_v;
        assign mem_req_addr  = rq_a;
        assign mem_req_we    = rq_w;
        assign mem_req_be    = rq_s ? (rq_b << {rq_a[5:3], 3'b000}) : rq_b;
        assign mem_req_wdata = rq_s ? (rq_d << {rq_a[5:3], 6'b000000}) : rq_d;
        assign mem_req_tag   = rq_t;
    end else begin : g_norq
        assign rq_ready      = mem_req_ready;
        assign mem_req_valid = rq_valid_i;
        assign mem_req_addr  = rq_addr_i;
        assign mem_req_we    = rq_we_i;
        assign mem_req_be    = rq_be_i;
        assign mem_req_wdata = rq_wdata_i;
        assign mem_req_tag   = rq_tag_i;
    end endgenerate

    // Line slot counts per command: +1 per line issued, -1 per line done (a
    // store's acknowledgement, a load's register write).
    // The window write port: the word walk's own writes (a finished load
    // unit, a fill, a transposed row) go first; a line slot's register write
    // takes any other cycle. So a word-walk command (a transposed X8 tile, a
    // box with a partial line) runs while line commands are still in flight.
    wire legacy_vw = (have_done && !t_store && !t_xpose) ||
                     ((st == S_TRUN) && !ld_nlo && !ld_nhi && !have_done) ||
                     (st == S_XWRITE);
    wire lw_fire = LE && lrdy_have && !vw_hold && !legacy_vw;
    wire l_ack   = l_rsp && ls_st[l_rsp_slot];
    // The eligibility of the transfer the walk is about to start (S_TMUL):
    // every row whole 64-byte lines, in the tensor, row starts line-aligned.
    wire le_elig = LE && !t_xpose && ((t_acc[5:0] + t_CB[5:0]) == 6'd0) &&
                   (((t_s0 | t_s1 | t_s2 | t_s3) & 64'h3f) == 64'd0) &&
                   (t_row_bytes[5:0] == 6'd0) && g_ins;
    // R42 half-line rows: not whole lines, but whole 32-byte pieces, each on a 32-byte boundary.
    wire le_half = LH && !t_xpose && !le_elig && ((t_acc[4:0] + t_CB[4:0]) == 5'd0) &&
                   (((t_s0 | t_s1 | t_s2 | t_s3) & 64'h1f) == 64'd0) &&
                   (t_row_bytes[4:0] == 5'd0) && g_ins;

    //==========================================================================
    // Descriptor parsing, once the 256 bytes are in (ISA sec 9D.3)
    //==========================================================================
    wire [7:0] p_rank  = dl_buf[13][32 +: 8];   // byte 108
    wire [7:0] p_dtype = dl_buf[13][40 +: 8];   // byte 109
    wire [7:0] p_pad   = dl_buf[13][48 +: 8];   // byte 110

    // Block dimension j of the TensorMap being loaded, as a factor of the box
    // element count: 1 past the rank, 2^20 (saturating) past the legal 256.
    function [20:0] box_factor;
        input [2:0] j;
        reg [31:0] b;
        begin
            case (j)
            3'd0: b = dl_buf[11][31:0];
            3'd1: b = dl_buf[11][63:32];
            3'd2: b = dl_buf[12][31:0];
            3'd3: b = dl_buf[12][63:32];
            default: b = dl_buf[13][31:0];
            endcase
            if ({5'd0, j} >= p_rank)   box_factor = 21'd1;
            else if (b > 32'd256)      box_factor = 21'h100000;
            else                       box_factor = b[20:0];
        end
    endfunction
    function [20:0] box_mul;
        input [20:0] p;
        input [20:0] f;
        reg   [41:0] x;
        begin
            x = p * f;
            box_mul = (x >= 42'h100000) ? 21'h100000 : x[20:0];
        end
    endfunction

    // R42 clk3t TXF_BOXEL: box_mul for the factors box_factor returns (1..256, or 2^20 for an oversize block, or 0 for a zero block): p * f is a 21 x 9 product
    // unless f is the saturation value, where the product is 0 for p = 0 and over 2^20 otherwise. Equal to box_mul on that domain.
    function [20:0] box_mul2;
        input [20:0] p;
        input [20:0] f;
        reg   [29:0] x;
        begin
            x = p * f[8:0];
            if (f[20])                box_mul2 = (p != 21'd0) ? 21'h100000 : 21'd0;
            else if (|x[29:20])       box_mul2 = 21'h100000;
            else                      box_mul2 = {1'b0, x[19:0]};
        end
    endfunction
    // The factor of the next fold step, registered: S_LDFOLD steps dl_word every cycle (next index dl_word + 1); S_DWAIT folds when a word's response arrives,
    // and dl_word has been stable since the previous response (at least the S_DLOAD cycle between), its factor index being dl_word - 6 (words 14..18).
    // ldf_q: the previous cycle was S_LDWAIT or S_LDFOLD, i.e. this cycle is an S_LDFOLD cycle (set from the state a cycle earlier, so the factor select is a flop, not logic on `st`: in the first
    // routed screen `st -> bf_q` was a 4 ns-of-net path). It is 0 in every word-walk fold cycle (S_DLOAD / S_DWAIT follow S_IDLE or each other).
    reg        ldf_q;
    reg [20:0] bf_q;
    always @(posedge clk) begin
        ldf_q <= (st == S_LDWAIT) || (st == S_LDFOLD);
        bf_q  <= box_factor(ldf_q ? (dl_word[2:0] + 3'd1) : (dl_word[2:0] - 3'd6));
    end

    //==========================================================================
    // Geometry, on the normalised copy
    //==========================================================================
    // Computed from the normalised copy directly: S_TCHK registers the
    // derived quantities in the same cycle it checks them.
    wire [31:0] n_row_bytes = t_b4 << t_esz;
    wire [63:0] n_CB        = t_c4 << t_esz;
    // Bytes in the box: the element count from the descriptor slot (above)
    // times the element size. Saturated at 2^20 elements, far past any window
    // (at most 255 x 64 bytes), so the comparison is exact where it matters;
    // a block dimension over 256 is refused by blk_ok whatever this says.
    wire [52:0] g_box   = {32'd0, t_boxel} << t_esz;
    wire [52:0] g_win   = {39'd0, t_wlen, 6'd0};
    function blk_ok;
        input [31:0] b;
        begin
            blk_ok = (b != 32'd0) && (b <= 32'd256);
        end
    endfunction
    // The whole box inside the tensor, for padding mode 2.
    function box_in;
        input [63:0] c;
        input [31:0] b;
        input [63:0] e;
        reg   [63:0] hi;
        begin
            hi = c + {32'd0, b};
            box_in = !c[63] && (hi <= e);
        end
    endfunction
    wire g_inside = box_in(t_c0, t_b0, t_e0) && box_in(t_c1, t_b1, t_e1) &&
                    box_in(t_c2, t_b2, t_e2) && box_in(t_c3, t_b3, t_e3) &&
                    box_in(t_c4, t_b4, t_e4);
    reg  g_inside_q;
    always @(posedge clk) g_inside_q <= g_inside;
    wire g_ins = (TCHK_REG != 0) ? g_inside_q : g_inside;
    wire g_bad =
        // The rank the engine executes, and coordinates that exist: Sb+rank-1
        // must not run past S63 (the next index would be S0, which reads 0).
        (t_rank == 8'd0) || (t_rank > 8'd5) ||
        ({2'b00, t_sb} + {2'b00, t_rank[5:0]} > 8'd64) ||
        // Padding: 0 zero, 2 fault, 3 NaN (floating dtypes of this element
        // size only). 1 (clamp) is reserved.
        (t_pad == 8'd1) || (t_pad > 8'd3) ||
        ((t_pad == 8'd3) && (!dtype_float || (dtype_lg != t_esz))) ||
        ((t_pad == 8'd2) && (TCHK_REG == 0) && !g_inside) ||
        // Each block dimension 1..256; a row of whole 8-byte units.
        !blk_ok(t_b0) || !blk_ok(t_b1) || !blk_ok(t_b2) ||
        !blk_ok(t_b3) || !blk_ok(t_b4) ||
        ((n_row_bytes & 32'd7) != 32'd0) ||
        // The contiguous dimension contiguous. (Base and outer strides may
        // have any alignment; see the header.)
        (t_s4 != (64'd1 << t_esz)) ||
        // ISA sec 9D.2: the window is the bounds check. (A stream load has
        // no window; its box is bounded by the block dimensions alone.)
        (!t_ms && (g_box > g_win)) ||
        // TRANSPOSED WRITE: a 2-D tile of 16-bit (or, with HAS_XPOSE >= 2,
        // 1-byte) elements with 4, 8 or 16 source rows, so every destination row is whole lanes inside ONE
        // register, and every source row starting on an 8-byte boundary with
        // a non-negative contiguous coordinate (the corner turn copies whole
        // source units).
        (t_xpose && ((t_rank != 8'd2) || (t_b3 > XR_MAX) || !xrow_ok ||
                     t_c4[63] || (n_CB[2:0] != 3'd0) || t_store ||
                     ((t_base & 64'd7) != 64'd0) || ((t_s3 & 64'd7) != 64'd0)));

    // The multiplier for the starting address: t_acc += c[p] * s[p]
    reg [63:0] mul_c, mul_s;
    always @(*) begin
        case (t_mp)
        3'd0: begin mul_c = t_c0; mul_s = t_s0; end
        3'd1: begin mul_c = t_c1; mul_s = t_s1; end
        3'd2: begin mul_c = t_c2; mul_s = t_s2; end
        default: begin mul_c = t_c3; mul_s = t_s3; end
        endcase
    end
    // R42 clk3t TXF_MULOP: the operand registers capture the pair of the position t_mp will have in the next cycle. The select is a registered one-hot (mps_q), not logic on the
    // state and `t_mp`: in the first routed screen of this bit `st -> DSP input` (4 levels, 5.1 ns of net) replaced `t_mp -> DSP chain` as the worst path of the cone.
    // mps_q is loaded in S_TSETUP with the one-hot of the first multiplied position (5 - rank, at most 3: a rank-1 transfer multiplies nothing and shows position 3, as the old mux's default did)
    // and steps up one position in S_TCHK and in every S_TMUL cycle (stopping at 3): during S_TCHK it selects the first position, during S_TMUL cycle k the position of cycle k + 1,
    // which is min(t_mp + 1, 4) clamped to the pair of position 3 -- the pair the old mux showed for t_mp = 3 and 4.
    reg  [3:0]  mps_q;
    always @(posedge clk) begin
        if (st == S_TSETUP)
            mps_q <= (d_rank[t_desc] >= 8'd5) ? 4'b0001 : (d_rank[t_desc] == 8'd4) ? 4'b0010 : (d_rank[t_desc] == 8'd3) ? 4'b0100 : 4'b1000;
        else if (st == S_TCHK || st == S_TMUL)
            mps_q <= mps_q[3] ? mps_q : (mps_q << 1);
    end
    reg  [63:0] mo_c, mo_s;
    always @(posedge clk) begin
        case (mps_q)
        4'b0001: begin mo_c <= t_c0; mo_s <= t_s0; end
        4'b0010: begin mo_c <= t_c1; mo_s <= t_s1; end
        4'b0100: begin mo_c <= t_c2; mo_s <= t_s2; end
        default: begin mo_c <= t_c3; mo_s <= t_s3; end
        endcase
    end
    wire [63:0] mul_p = (TXF_MULOP != 0) ? (mo_c * mo_s) : (mul_c * mul_s);
    // R41 T2: the product is registered before it is added (t_mp -> t_acc
    // was the engine's deepest path after the xbuf family: mux, 64x64
    // multiply and 64-bit add in one cycle). One more S_TMUL cycle per
    // transfer of rank >= 2; the sum is the same.
    reg  [63:0] mul_q;
    reg         t_pv;            // mul_q holds a product still to be added
    always @(posedge clk) mul_q <= mul_p;
    // R42 clk3t TXF_MULSPLIT: the partial products in place of mul_q
    localparam MSPLIT = (TXF_MULSPLIT != 0) && (TXF_MULOP != 0) && (MUL_PIPE != 0);
    reg  [63:0] pp_ll;
    reg  [31:0] pp_lh, pp_hl;
    always @(posedge clk) begin
        pp_ll <= mo_c[31:0] * mo_s[31:0];
        pp_lh <= mo_c[31:0] * mo_s[63:32];
        pp_hl <= mo_c[63:32] * mo_s[31:0];
    end
    wire [63:0] mul_qe = MSPLIT ? (pp_ll + {(pp_lh + pp_hl), 32'd0}) : mul_q;

    //==========================================================================
    // A window write the register file refused this cycle (vw_ready).
    wire vw_hold = vw_en && !vw_ready;

    // R41 T2: the descriptor words and the corner-turn units are written a
    // cycle after their response arrives, from a copy registered here
    // (rq_*), so the network interface's response register is not in front
    // of dl_buf's and xbuf's write enables and data (0-2 levels, routing:
    // u_cni/rsp_* -> dl_buf/xbuf, +0.29 ... +1.42 ns across placements).
    // Nothing reads them that early: S_DPARSE and the dl_boxel fold read
    // words 0-13 only, at least a cycle after word 13 lands; S_XWRITE
    // starts two cycles after the last unit's response (S_XDRAIN between).
    // Written ahead of the flush branch, as the original write would have
    // been in the response's own cycle.
    reg         rq_dl, rq_x;
    reg  [4:0]  rq_word;
    reg  [3:0]  rq_row;
    reg  [63:0] rq_keep, rq_data;
    always @(posedge clk) begin
        rq_dl   <= rst_n && !flush && lg_rsp_valid && (st == S_DLOAD || st == S_DWAIT);
        rq_x    <= rst_n && !flush && lg_rsp_valid && !(st == S_DLOAD || st == S_DWAIT) && t_xpose;
        rq_word <= dl_word;
        rq_row  <= x_rsp_row;
        rq_keep <= x_rsp_keep;
        rq_data <= lg_rsp_rdata;
    end

    always @(posedge clk) begin
        if (rq_dl) dl_buf[rq_word] <= rq_data;
        if (rq_x)  xbuf[rq_row*64 +: 64] <= rq_data & rq_keep;
        if (!rst_n || flush) begin
            st        <= S_IDLE;
            win_v     <= {WIN_N{1'b0}};
            desc_v    <= {DESC_N{1'b0}};
            tg_v      <= {NTAG{1'b0}};
            sl_v      <= {NSLOT{1'b0}};
            // Reset so that, with HAS_XPOSE = 0, it is a constant 0 that
            // synthesis can prove -- and then remove xbuf and the transposed
            // states rather than build logic no command can reach.
            t_xpose   <= 1'b0;
            vw_en     <= 1'b0;
            done      <= 1'b0;
            fault      <= 1'b0;
            t_fcode    <= `TNCA_TRAP_DESC;
            fault_rctx <= {RCTX_W{1'b0}};
            fault_pc   <= 64'd0;
            done_bar_en <= 1'b0;
            done_err   <= 1'b0;
            sr_v       <= 1'b0;
            ls_v       <= {LSLOT_N{1'b0}};
            ls_rdy     <= {LSLOT_N{1'b0}};
            ls_ms      <= {LSLOT_N{1'b0}};
            t_ms       <= 1'b0;
            mq_rd      <= {LSLOT_W{1'b0}};
            mq_wr      <= {LSLOT_W{1'b0}};
            mq_cnt     <= {(LSLOT_W+1){1'b0}};
            mo_v       <= 1'b0;
            cm_v       <= {CMD_N{1'b0}};
            cm_open    <= {CMD_N{1'b0}};
        end else begin
            // A refused write stays presented (vw_hold); nothing below starts
            // another until it is taken.
            if (!vw_hold) vw_en <= 1'b0;
            done  <= 1'b0;
            fault <= 1'b0;
            done_bar_en <= 1'b0;
            // Cleared every cycle, like `done` itself. Left unreset it stayed
            // X until the first fault, and `txf_done_en && !txf_done_err` is
            // X rather than 1 when a transfer completes -- so every
            // completion poisoned the barrier's operation count instead of
            // decrementing it.
            done_err    <= 1'b0;

            //------------------------------------------------------------------
            // configuration
            //------------------------------------------------------------------
            if (cfg_valid) begin
                case (cfg_op)
                2'd1: desc_v[cfg_desc] <= 1'b0;
                2'd2: begin
                    win_v[cfg_win]    <= 1'b1;
                    win_base[cfg_win] <= cfg_wbase;
                    win_len[cfg_win]  <= cfg_wlen;
                end
                2'd3: win_v[cfg_win] <= 1'b0;
                default: ;   // td.load is a sequence, handled below
                endcase
            end

            //------------------------------------------------------------------
            // memory responses
            //------------------------------------------------------------------
            if (lg_rsp_valid) begin
                if (st == S_DLOAD || st == S_DWAIT) begin
                    // captured by the descriptor sequencer below
                end else if (t_xpose) begin
                    // Into the corner-turn buffer, not the window: a unit
                    // holds one source row's slice of 8/esz columns, which
                    // is a slice of 8/esz DIFFERENT destination rows.
                    tg_v[lg_rsp_tag] <= 1'b0;
                end else if (t_store) begin
                    // A write's response says it has been performed.
                    tg_v[lg_rsp_tag] <= 1'b0;
                end else begin
                    if (lg_rsp_tag[0]) begin
                        sl_dhi[lg_rsp_tag[TAG_W-1:1]] <= lg_rsp_rdata;
                        sl_ghi[lg_rsp_tag[TAG_W-1:1]] <= 1'b1;
                    end else begin
                        sl_dlo[lg_rsp_tag[TAG_W-1:1]] <= lg_rsp_rdata;
                        sl_glo[lg_rsp_tag[TAG_W-1:1]] <= 1'b1;
                    end
                end
            end

            //------------------------------------------------------------------
            // R41 G4 line slots: a response, a register write, the counts and
            // a finished command's completion.
            //------------------------------------------------------------------
            if (LE) begin : le_seq
                integer c;
                if (d_rsp) begin : dl_line
                    integer q;
                    for (q = 0; q < 8; q = q + 1)
                        dl_buf[{mem_rsp_tag[1:0], 3'b000} + q] <= l_rsp_data_z[q*64 +: 64];
                    dlr <= dlr + 3'd1;
                end
                if (l_rsp) begin
                    if (ls_st[l_rsp_slot]) ls_v[l_rsp_slot] <= 1'b0;
                    else begin
                        ls_data[l_rsp_slot] <= mem_rsp_rdata;
                        ls_rdy[l_rsp_slot]  <= 1'b1;
                    end
                end
                if (lw_fire) begin
                    vw_en      <= 1'b1;
                    vw_rctx    <= ls_rctx[lrdy_slot];
                    vw_idx     <= ls_vreg[lrdy_slot];
                    vw_lane_en <= {VLEN{1'b1}};
                    vw_data    <= ls_data[lrdy_slot];
                    // R42 half-line rows: the wanted half of the line, into 8 lanes
                    if (LH && ls_h[lrdy_slot]) begin
                        vw_lane_en <= ls_hd[lrdy_slot] ? {{(VLEN/2){1'b1}}, {(VLEN/2){1'b0}}}
                                                       : {{(VLEN/2){1'b0}}, {(VLEN/2){1'b1}}};
                        vw_data    <= ls_hs[lrdy_slot] ? {2{ls_data[lrdy_slot][VLEN*ELEN-1 -: VLEN*ELEN/2]}}
                                                       : {2{ls_data[lrdy_slot][VLEN*ELEN/2-1:0]}};
                    end
                    ls_v[lrdy_slot]   <= 1'b0;
                    ls_rdy[lrdy_slot] <= 1'b0;
                end
                // Matrix stream: the oldest stream line, once it is back, moves
                // to the output register as that empties; its buffer is free.
                if (MS) begin
                    if (mo_load) begin
                        mo_v    <= 1'b1;
                        mo_data <= ls_data[mq_head];
                        ls_v[mq_head]   <= 1'b0;
                        ls_rdy[mq_head] <= 1'b0;
                        mq_rd   <= mq_rd + 1'b1;
                    end else if (ms_take)
                        mo_v    <= 1'b0;
                    if (l_fire && t_ms) begin
                        mq[mq_wr] <= lfree;
                        mq_wr     <= mq_wr + 1'b1;
                    end
                    mq_cnt <= mq_cnt + ((l_fire && t_ms) ? 1'b1 : 1'b0) - (mo_load ? 1'b1 : 1'b0);
                end
                if (l_fire) begin
                    ls_v[lfree]    <= 1'b1;
                    ls_rdy[lfree]  <= 1'b0;
                    ls_ms[lfree]   <= MS && t_ms;
                    ls_st[lfree]   <= (st == S_LSRUN);
                    ls_cid[lfree]  <= t_cid;
                    ls_vreg[lfree] <= l_vreg;
                    ls_rctx[lfree] <= t_rctx;
                    if (LH) begin
                        ls_h[lfree]  <= hm;
                        ls_hs[lfree] <= l_addr[5];
                        ls_hd[lfree] <= t_flat[5];
                    end
                end
                for (c = 0; c < CMD_N; c = c + 1)
                    cm_cnt[c] <= cm_cnt[c]
                               + ((l_fire && (t_cid == c)) ? 10'd1 : 10'd0)
                               - ((l_ack && (ls_cid[l_rsp_slot] == c)) ? 10'd1 : 10'd0)
                               - ((lw_fire && (ls_cid[lrdy_slot] == c)) ? 10'd1 : 10'd0)
                               - ((mo_load && (ls_cid[mq_head] == c)) ? 10'd1 : 10'd0);
                // A finished line command signals its barrier when the walk is
                // not signalling one of its own this cycle.
                if (cdone_have && !(st == S_DONE) && !(st == S_FAULT)) begin
                    done        <= 1'b1;
                    done_bar_en <= cm_ben[cdone];
                    done_bar    <= cm_bar[cdone];
                    cm_v[cdone] <= 1'b0;
                end
            end

            //------------------------------------------------------------------
            // A load unit whose words are all back goes into its window
            // register. This has the write port first: it is the path that
            // frees a slot and lets the transfer finish. A unit with no
            // memory behind it (all fill) waits a cycle.
            //------------------------------------------------------------------
            if (have_done && !t_store && !t_xpose && !vw_hold) begin
                vw_en      <= 1'b1;
                vw_rctx    <= t_rctx;
                vw_idx     <= sl_vreg[done_slot];
                vw_lane_en <= ({{(VLEN-2){1'b0}}, 2'b11} << sl_lane[done_slot]);
                vw_data    <= {(VLEN*ELEN){1'b0}};
                vw_data[sl_lane[done_slot]*32 +: 64] <= dn_data;
                sl_v[done_slot] <= 1'b0;
            end

            case (st)

            //---------------------------------------------------------------
            S_IDLE: begin
                if (cfg_valid && (cfg_op == 2'd0)) begin
                    dl_slot <= cfg_desc;
                    dl_addr <= cfg_addr;
                    dl_word <= 5'd0;
                    dlq     <= 3'd0;
                    dlr     <= 3'd0;
                    st      <= (LE && (cfg_addr[5:0] == 6'd0)) ? S_LDLOAD : S_DLOAD;
                end else if (cmd_valid) begin
                    t_store  <= cmd_store;
                    t_fcode  <= `TNCA_TRAP_DESC;
                    t_desc   <= cmd_desc;
                    t_win    <= cmd_win;
                    cc0      <= cmd_c0;
                    cc1      <= cmd_c1;
                    cc2      <= cmd_c2;
                    cc3      <= cmd_c3;
                    cc4      <= cmd_c4;
                    t_sb     <= cmd_sb;
                    t_esz    <= cmd_esz;
                    // A constant 0 on an engine built without the feature, so
                    // synthesis removes the corner-turn buffer and its states
                    // instead of keeping logic nothing can reach.
                    t_xpose  <= cmd_xpose && (HAS_XPOSE != 0);
                    t_bar_en <= cmd_bar_en;
                    t_bar    <= cmd_bar;
                    t_rctx   <= cmd_rctx;
                    t_pc     <= cmd_pc;
                    // A window layout this engine does not have, or a
                    // transposed write on an engine built without one, is
                    // refused: the encoding exists, the machine does not
                    // execute it, and running it anyway would transfer the
                    // tile in some other shape and call it done.
                    // Layout 1, the matrix stream: a load, not transposed, and
                    // not predicated off (the matrix command that takes the
                    // lines would wait for them forever).
                    t_ms     <= MS && (cmd_layout == 2'd1);
                    if (((cmd_layout != 2'd0) &&
                         !(MS && (cmd_layout == 2'd1) && !cmd_store && !cmd_xpose && cmd_active)) ||
                        (cmd_xpose && (HAS_XPOSE == 0))) begin
                        t_fcode <= `TNCA_TRAP_ILLEGAL;
                        st      <= S_FAULT;
                    end else
                    // A fully-masked-off command reaches S_DONE without a
                    // single memory access or window write, and still signals
                    // its barrier once -- which is what keeps a static
                    // operation count correct under predication (sec 9A.3).
                    st       <= cmd_active ? S_TSETUP : S_DONE;
                end
            end

            //---------------------------------------------------------------
            // A 256-byte TensorMap is 32 words; the snapshot is taken once.
            S_DLOAD: begin
                if (dl_fire) st <= S_DWAIT;
            end

            S_DWAIT: begin
                if (lg_rsp_valid) begin
                    // Words 11-13 (block dims, rank) are in dl_buf by the time
                    // word 14 arrives: fold one dimension per word after that.
                    if (dl_word >= 5'd14 && dl_word <= 5'd18)
                        dl_boxel <= (dl_word == 5'd14) ? box_factor(3'd0)
                                  : (TXF_BOXEL != 0) ? box_mul2(dl_boxel, bf_q)
                                                       : box_mul(dl_boxel, box_factor(dl_word[2:0] - 3'd6));
                    if (dl_word == 5'd31) st <= S_DPARSE;
                    else begin
                        dl_word <= dl_word + 1'b1;
                        st      <= S_DLOAD;
                    end
                end
            end

            S_DPARSE: begin
                d_base[dl_slot]  <= dl_buf[0];
                d_e0[dl_slot]    <= dl_buf[1];
                d_e1[dl_slot]    <= dl_buf[2];
                d_e2[dl_slot]    <= dl_buf[3];
                d_e3[dl_slot]    <= dl_buf[4];
                d_e4[dl_slot]    <= dl_buf[5];
                d_s0[dl_slot]    <= dl_buf[6];
                d_s1[dl_slot]    <= dl_buf[7];
                d_s2[dl_slot]    <= dl_buf[8];
                d_s3[dl_slot]    <= dl_buf[9];
                d_s4[dl_slot]    <= dl_buf[10];
                d_b0[dl_slot]    <= dl_buf[11][31:0];
                d_b1[dl_slot]    <= dl_buf[11][63:32];
                d_b2[dl_slot]    <= dl_buf[12][31:0];
                d_b3[dl_slot]    <= dl_buf[12][63:32];
                d_b4[dl_slot]    <= dl_buf[13][31:0];
                d_rank[dl_slot]  <= p_rank;
                d_boxel[dl_slot] <= dl_boxel;
                d_dtype[dl_slot] <= p_dtype;
                d_pad[dl_slot]   <= p_pad;
                desc_v[dl_slot]  <= 1'b1;
                st <= S_DONE;
            end

            //---------------------------------------------------------------
            // Copy the snapshot into the transfer and normalise it: descriptor
            // dimension j goes to position 5 - rank + j. Positions below are
            // the identity (extent 1, block 1, stride 0, coordinate 0).
            S_TSETUP: begin
                t_base  <= d_base[t_desc];
                t_rank  <= d_rank[t_desc];
                t_dtype <= d_dtype[t_desc];
                t_pad   <= d_pad[t_desc];
                t_wbase <= win_base[t_win];
                t_wlen  <= win_len[t_win];
                t_boxel <= d_boxel[t_desc];
                t_e0 <= 64'd1; t_e1 <= 64'd1; t_e2 <= 64'd1; t_e3 <= 64'd1; t_e4 <= 64'd1;
                t_s0 <= 64'd0; t_s1 <= 64'd0; t_s2 <= 64'd0; t_s3 <= 64'd0; t_s4 <= 64'd0;
                t_b0 <= 32'd1; t_b1 <= 32'd1; t_b2 <= 32'd1; t_b3 <= 32'd1; t_b4 <= 32'd1;
                t_c0 <= 64'd0; t_c1 <= 64'd0; t_c2 <= 64'd0; t_c3 <= 64'd0; t_c4 <= 64'd0;
                case (d_rank[t_desc])
                8'd1: begin
                    t_e4 <= d_e0[t_desc]; t_s4 <= d_s0[t_desc]; t_b4 <= d_b0[t_desc]; t_c4 <= cc0;
                end
                8'd2: begin
                    t_e3 <= d_e0[t_desc]; t_s3 <= d_s0[t_desc]; t_b3 <= d_b0[t_desc]; t_c3 <= cc0;
                    t_e4 <= d_e1[t_desc]; t_s4 <= d_s1[t_desc]; t_b4 <= d_b1[t_desc]; t_c4 <= cc1;
                end
                8'd3: begin
                    t_e2 <= d_e0[t_desc]; t_s2 <= d_s0[t_desc]; t_b2 <= d_b0[t_desc]; t_c2 <= cc0;
                    t_e3 <= d_e1[t_desc]; t_s3 <= d_s1[t_desc]; t_b3 <= d_b1[t_desc]; t_c3 <= cc1;
                    t_e4 <= d_e2[t_desc]; t_s4 <= d_s2[t_desc]; t_b4 <= d_b2[t_desc]; t_c4 <= cc2;
                end
                8'd4: begin
                    t_e1 <= d_e0[t_desc]; t_s1 <= d_s0[t_desc]; t_b1 <= d_b0[t_desc]; t_c1 <= cc0;
                    t_e2 <= d_e1[t_desc]; t_s2 <= d_s1[t_desc]; t_b2 <= d_b1[t_desc]; t_c2 <= cc1;
                    t_e3 <= d_e2[t_desc]; t_s3 <= d_s2[t_desc]; t_b3 <= d_b2[t_desc]; t_c3 <= cc2;
                    t_e4 <= d_e3[t_desc]; t_s4 <= d_s3[t_desc]; t_b4 <= d_b3[t_desc]; t_c4 <= cc3;
                end
                default: begin    // 5; anything else faults in S_TCHK
                    t_e0 <= d_e0[t_desc]; t_s0 <= d_s0[t_desc]; t_b0 <= d_b0[t_desc]; t_c0 <= cc0;
                    t_e1 <= d_e1[t_desc]; t_s1 <= d_s1[t_desc]; t_b1 <= d_b1[t_desc]; t_c1 <= cc1;
                    t_e2 <= d_e2[t_desc]; t_s2 <= d_s2[t_desc]; t_b2 <= d_b2[t_desc]; t_c2 <= cc2;
                    t_e3 <= d_e3[t_desc]; t_s3 <= d_s3[t_desc]; t_b3 <= d_b3[t_desc]; t_c3 <= cc3;
                    t_e4 <= d_e4[t_desc]; t_s4 <= d_s4[t_desc]; t_b4 <= d_b4[t_desc]; t_c4 <= cc4;
                end
                endcase
                // An unloaded descriptor or an undefined window has nothing
                // to transfer; checked here, before anything is derived.
                if (!desc_v[t_desc] || !win_v[t_win])
                    st <= S_FAULT;
                else
                    st <= S_TCHK;
            end

            //---------------------------------------------------------------
            // Derived quantities, then every geometry rule at once. Nothing
            // has touched memory yet, so a fault here has no side effect.
            S_TCHK: begin
                t_E         <= t_e4 << t_esz;
                t_CB        <= t_c4 << t_esz;
                t_row_bytes <= t_b4 << t_esz;
                t_row_units <= (t_b4 << t_esz) >> 3;
                t_fill      <= (t_pad == 8'd3) ? fill_nan : 64'd0;
                // Positions below 5 - rank are the identity; skip them.
                t_mp        <= 3'd5 - t_rank[2:0];
                t_acc       <= t_base;
                t_pv        <= 1'b0;
                if (g_bad)
                    st <= S_FAULT;
                else
                    st <= S_TMUL;
            end

            //---------------------------------------------------------------
            // base + sum over the outer positions of coordinate * stride,
            // one multiply a cycle. The walk after this is adds only.
            S_TMUL: begin
                if (MUL_PIPE != 0 && t_pv) t_acc <= t_acc + mul_qe;
                if (t_mp < 3'd4) begin
                    if (MUL_PIPE == 0) t_acc <= t_acc + mul_p;
                    t_mp  <= t_mp + 3'd1;
                    t_pv  <= (MUL_PIPE != 0);
                end else if (MUL_PIPE != 0 && t_pv) begin
                    t_pv  <= 1'b0;            // the last product lands now
                end else if (TCHK_REG != 0 && t_pad == 8'd2 && !g_inside_q) begin
                    st    <= S_FAULT;         // padding mode 2 (fault) and the box leaves the tensor: S_TCHK's check, one stage later
                end else begin
                    t_P0 <= t_acc; t_P1 <= t_acc; t_P2 <= t_acc; t_P3 <= t_acc; t_ps <= t_acc + t_CB;
                    t_i0 <= 32'd0; t_i1 <= 32'd0; t_i2 <= 32'd0; t_i3 <= 32'd0;
                    t_v  <= {in_dim(t_c3, 32'd0, t_e3), in_dim(t_c2, 32'd0, t_e2),
                             in_dim(t_c1, 32'd0, t_e1), in_dim(t_c0, 32'd0, t_e0)};
                    t_unit <= 32'd0;
                    tu0_q  <= 1'b1;
                    t_flat <= 32'd0;
                    t_half <= 1'b0;
                    st_prev <= 64'd0;
                    sr_v    <= 1'b0;
                    if (t_xpose) begin
                        r_row_base <= t_acc + t_CB;
                        if (HAS_XPOSE != 0) begin   // read only by the transposed walk
                            r_base0 <= t_acc + t_CB;
                            x_q     <= 4'd0;
                        end
                        x_row <= 32'd0;
                        x_oob_q <= x_oob_f(32'd0, 32'd0);
                        st <= S_XRUN;
                    end else if ((le_elig || le_half) && cfree_have) begin
                        // R41 G4: whole lines; the command gets a record and
                        // the walk is free again once its lines are issued.
                        // (R42: or 32-byte pieces, le_half.)
                        cm_v[cfree]    <= 1'b1;
                        cm_open[cfree] <= 1'b1;
                        cm_cnt[cfree]  <= 10'd0;
                        cm_ben[cfree]  <= t_bar_en;
                        cm_bar[cfree]  <= t_bar;
                        cm_rctx[cfree] <= t_rctx;
                        t_cid  <= cfree;
                        t_line <= 32'd0;
                        t_lh   <= le_half;
                        t_pn   <= 8'd0;
                        t_bar_en <= 1'b0;
                        st <= t_store ? S_LSREAD : S_LRUN;
                    end else if (le_elig || le_half) begin
                        // a line command waits for a free record
                        st <= S_TMUL;
                    end else if (t_ms) begin
                        // the stream moves whole lines inside the tensor only
                        st <= S_FAULT;
                    end else
                        st <= t_store ? S_SRUN : S_TRUN;
                end
            end

            //---------------------------------------------------------------
            // LOAD. One box unit per step: issue its word (or two), or, when
            // no byte of it is inside the tensor, write the fill straight into
            // the window -- padding is the absence of an access, not a masked
            // one.
            S_TRUN: begin : s_trun
                reg adv;
                adv = 1'b0;
                if (!ld_nlo && !ld_nhi) begin
                    if (!have_done && !vw_hold) begin
                        vw_en      <= 1'b1;
                        vw_rctx    <= t_rctx;
                        vw_idx     <= ld_vreg;
                        vw_lane_en <= ({{(VLEN-2){1'b0}}, 2'b11} << ld_lane);
                        vw_data    <= {(VLEN*ELEN){1'b0}};
                        vw_data[ld_lane*32 +: 64] <= t_fill;
                        adv = 1'b1;
                    end
                end else if (ld_fire) begin
                    if (!t_half) begin
                        sl_v[free_slot]    <= 1'b1;
                        sl_nlo[free_slot]  <= ld_nlo;
                        sl_nhi[free_slot]  <= ld_nhi;
                        sl_glo[free_slot]  <= 1'b0;
                        sl_ghi[free_slot]  <= 1'b0;
                        sl_vreg[free_slot] <= ld_vreg;
                        sl_lane[free_slot] <= ld_lane;
                        sl_keep[free_slot] <= ld_keep;
                        sl_m[free_slot]    <= r_m;
                        // A missing word's bytes are all outside the tensor,
                        // so whatever stands in for it is never kept.
                        // (TCHK_REG: not written here: a word that is not fetched is never kept, dn_keep, and a word that is
                        // fetched is written by its response; the write enable no longer follows the walk's bounds compares)
                        if (TCHK_REG == 0) begin
                            sl_dlo[free_slot]  <= 64'd0;
                            sl_dhi[free_slot]  <= 64'd0;
                        end
                        t_slot <= free_slot;
                    end
                    if (!t_half && ld_nlo && ld_nhi)
                        t_half <= 1'b1;       // the high word next cycle
                    else begin
                        t_half <= 1'b0;
                        adv = 1'b1;
                    end
                end
                if (adv) begin
                    if (last_ld) begin
                        t_unit <= 32'd0;
                        tu0_q  <= 1'b1;
                        t_flat <= t_flat + t_row_bytes;
                        if (last_row) st <= S_TDRAIN;
                        else begin
                            if (inc3) begin
                                t_i3 <= t_i3 + 32'd1; t_v[3] <= in_dim(t_c3, t_i3 + 32'd1, t_e3); t_P3 <= t_P3 + t_s3; t_ps <= t_P3 + t_s3 + t_CB;
                            end else if (inc2) begin
                                t_i2 <= t_i2 + 32'd1; t_i3 <= 32'd0;
                                t_v[3:2] <= {in_dim(t_c3, 32'd0, t_e3), in_dim(t_c2, t_i2 + 32'd1, t_e2)};
                                t_P2 <= t_P2 + t_s2; t_P3 <= t_P2 + t_s2; t_ps <= t_P2 + t_s2 + t_CB;
                            end else if (inc1) begin
                                t_i1 <= t_i1 + 32'd1; t_i2 <= 32'd0; t_i3 <= 32'd0;
                                t_v[3:1] <= {in_dim(t_c3, 32'd0, t_e3), in_dim(t_c2, 32'd0, t_e2), in_dim(t_c1, t_i1 + 32'd1, t_e1)};
                                t_P1 <= t_P1 + t_s1; t_P2 <= t_P1 + t_s1; t_P3 <= t_P1 + t_s1; t_ps <= t_P1 + t_s1 + t_CB;
                            end else begin
                                t_i0 <= t_i0 + 32'd1; t_i1 <= 32'd0; t_i2 <= 32'd0; t_i3 <= 32'd0;
                                t_v <= {{in_dim(t_c3, 32'd0, t_e3), in_dim(t_c2, 32'd0, t_e2), in_dim(t_c1, 32'd0, t_e1)}, in_dim(t_c0, t_i0 + 32'd1, t_e0)};
                                t_P0 <= t_P0 + t_s0; t_P1 <= t_P0 + t_s0;
                                t_P2 <= t_P0 + t_s0; t_P3 <= t_P0 + t_s0; t_ps <= t_P0 + t_s0 + t_CB;
                            end
                        end
                    end else begin
                        t_unit <= t_unit + 32'd1;
                        tu0_q <= 1'b0; lastp_ld_q <= (t_unit + 32'd2 == t_row_units); lastp_st_q <= (t_unit + 32'd2 == st_nwords);
                    end
                end
            end

            S_TDRAIN: begin
                if ((sl_v == {NSLOT{1'b0}}) && !lg_rsp_valid) st <= S_DONE;
            end

            //---------------------------------------------------------------
            // STORE. One memory word of the box row per step. A row outside
            // the tensor is skipped whole; a word with no byte to write is
            // skipped; a word whose window unit is not in hand waits for the
            // register to be read.
            S_SRUN: begin : s_srun
                reg adv;
                reg row_end;
                adv = 1'b0;
                row_end = 1'b0;
                if (!t_rowv) begin
                    row_end = 1'b1;
                end else if (st_need_reg) begin
                    st <= S_SREAD;
                end else if (st_be == 8'd0 || st_fire) begin
                    if (st_fire) tg_v[free_tag] <= 1'b1;
                    adv = 1'b1;
                end
                if (adv) begin
                    st_prev <= st_cur;
                    if (last_st) row_end = 1'b1;
                    else begin
                        t_unit <= t_unit + 32'd1;
                        tu0_q <= 1'b0; lastp_ld_q <= (t_unit + 32'd2 == t_row_units); lastp_st_q <= (t_unit + 32'd2 == st_nwords);
                    end
                end
                if (row_end) begin
                    t_unit  <= 32'd0;
                    tu0_q   <= 1'b1;
                    st_prev <= 64'd0;
                    t_flat  <= t_flat + t_row_bytes;
                    if (last_row) st <= S_SDRAIN;
                    else begin
                        if (inc3) begin
                            t_i3 <= t_i3 + 32'd1; t_v[3] <= in_dim(t_c3, t_i3 + 32'd1, t_e3); t_P3 <= t_P3 + t_s3; t_ps <= t_P3 + t_s3 + t_CB;
                        end else if (inc2) begin
                            t_i2 <= t_i2 + 32'd1; t_i3 <= 32'd0;
                                t_v[3:2] <= {in_dim(t_c3, 32'd0, t_e3), in_dim(t_c2, t_i2 + 32'd1, t_e2)};
                            t_P2 <= t_P2 + t_s2; t_P3 <= t_P2 + t_s2; t_ps <= t_P2 + t_s2 + t_CB;
                        end else if (inc1) begin
                            t_i1 <= t_i1 + 32'd1; t_i2 <= 32'd0; t_i3 <= 32'd0;
                                t_v[3:1] <= {in_dim(t_c3, 32'd0, t_e3), in_dim(t_c2, 32'd0, t_e2), in_dim(t_c1, t_i1 + 32'd1, t_e1)};
                            t_P1 <= t_P1 + t_s1; t_P2 <= t_P1 + t_s1; t_P3 <= t_P1 + t_s1; t_ps <= t_P1 + t_s1 + t_CB;
                        end else begin
                            t_i0 <= t_i0 + 32'd1; t_i1 <= 32'd0; t_i2 <= 32'd0; t_i3 <= 32'd0;
                                t_v <= {{in_dim(t_c3, 32'd0, t_e3), in_dim(t_c2, 32'd0, t_e2), in_dim(t_c1, 32'd0, t_e1)}, in_dim(t_c0, t_i0 + 32'd1, t_e0)};
                            t_P0 <= t_P0 + t_s0; t_P1 <= t_P0 + t_s0;
                            t_P2 <= t_P0 + t_s0; t_P3 <= t_P0 + t_s0; t_ps <= t_P0 + t_s0 + t_CB;
                        end
                    end
                end
            end

            S_SREAD: begin
                if (vr_valid) begin
                    sr_data <= vr_data;
                    sr_idx  <= st_vreg;
                    sr_v    <= 1'b1;
                    st      <= S_SRUN;
                end
            end

            S_SDRAIN: begin
                if ((tg_v == {NTAG{1'b0}}) && !lg_rsp_valid) st <= S_DONE;
            end

            //---------------------------------------------------------------
            // TRANSPOSED WRITE. Column block t_unit (8/esz source columns)
            // is read down all t_b3 source rows, one 8-byte unit each,
            // into xbuf[row]. Out-of-bounds units are zeros without an
            // access.
            S_XRUN: begin
                // The zero of an out-of-bounds unit is its own write, on
                // x_unit_oob alone (it implies the step below), not under
                // the handshake.
                if (x_unit_oob)
                    xbuf[x_row[3:0]*64 +: 64] <= 64'd0;
                if (x_unit_oob || x_fire) begin
                    if (!x_unit_oob) begin
                        tg_v[free_tag]    <= 1'b1;
                        xt_row[free_tag]  <= x_row[3:0];
                        xt_keep[free_tag] <= x_keep_mask;
                    end
                    if (x_row == t_b3 - 1) st <= S_XDRAIN;
                    else begin
                        x_row      <= x_row + 1'b1;
                        x_oob_q    <= x_oob_f(x_row + 1'b1, t_unit);
                        r_row_base <= r_row_base + t_s3;
                    end
                end
            end

            S_XDRAIN: begin
                if ((tg_v == {NTAG{1'b0}}) && !lg_rsp_valid) begin
                    x_q <= 4'd0;
                    st  <= S_XWRITE;
                end
            end

            // Destination row c = t_unit*(8/esize) + x_q holds element x_q of
            // every buffered unit, in source-row order: window element
            // (c, r) = source element (r, c). One whole-lane write per row.
            S_XWRITE: begin
              x_q <= x_qe + 1'b1;
              if (!vw_hold) begin
                vw_en      <= 1'b1;
                vw_rctx    <= t_rctx;
                vw_idx     <= x_vreg;
                vw_lane_en <= x_lanes;
                vw_data    <= x_data;
                if (x_qe == x_per_unit - 1) begin
                    if (t_unit == t_row_units - 1) st <= S_DONE;
                    else begin
                        t_unit     <= t_unit + 1'b1;
                        tu0_q      <= 1'b0;
                        x_row      <= 32'd0;
                        // Guarded like its write in S_TMUL: without the
                        // feature r_base0 has no driver, and an unguarded
                        // read here is an undriven net in that engine
                        // (yosys `check`, R36-FPGA-02) even though no
                        // command can reach this state.
                        if (HAS_XPOSE != 0)
                            r_row_base <= r_base0;
                        st         <= S_XRUN;
                        x_oob_q    <= x_oob_f(32'd0, t_unit + 1'b1);
                    end
                end
              end
            end

            //---------------------------------------------------------------
            // Not complete while a write of this transfer is still being held:
            // a reader the completion releases must find it written.
            //---------------------------------------------------------------
            // R41 G4 LINE_ENGINE: one 64-byte line of the row per step.
            S_LRUN, S_LSRUN: begin : s_lrun
              // R42 half-line rows: hm_first, a piece that is its register's first, so a store
              // keeps the register it holds for the next piece
              reg hm_first;
              hm_first = hm && !t_flat[5];
              if ((st == S_LSRUN) && pf_req && vr_valid && !l_fire) begin
                sr_next <= vr_data;
                pf_v    <= 1'b1;
              end
              if (l_fire) begin
                // the next store line's register: prefetched, arriving now, or still to read
                if (st == S_LSRUN && l_more && !hm_first) begin
                    if (pf_v) begin sr_data <= sr_next; pf_v <= 1'b0; end
                    else if (pf_req && vr_valid) sr_data <= vr_data;
                end
                if (hm) begin
                    // pieces: t_flat the window offset of the next piece, t_ps its address
                    t_flat <= t_flat + 32'd32;
                    if ({24'd0, t_pn} + 32'd1 == t_row_pcs) begin
                        t_pn <= 8'd0;
                        if (last_row) st <= S_LEND;
                        else begin
                            if (st == S_LSRUN && !hm_first && !pf_v && !(pf_req && vr_valid)) st <= S_LSREAD;
                            if (inc3) begin
                                t_i3 <= t_i3 + 32'd1; t_P3 <= t_P3 + t_s3; t_ps <= t_P3 + t_s3 + t_CB;
                            end else if (inc2) begin
                                t_i2 <= t_i2 + 32'd1; t_i3 <= 32'd0;
                                t_P2 <= t_P2 + t_s2; t_P3 <= t_P2 + t_s2; t_ps <= t_P2 + t_s2 + t_CB;
                            end else if (inc1) begin
                                t_i1 <= t_i1 + 32'd1; t_i2 <= 32'd0; t_i3 <= 32'd0;
                                t_P1 <= t_P1 + t_s1; t_P2 <= t_P1 + t_s1; t_P3 <= t_P1 + t_s1; t_ps <= t_P1 + t_s1 + t_CB;
                            end else begin
                                t_i0 <= t_i0 + 32'd1; t_i1 <= 32'd0; t_i2 <= 32'd0; t_i3 <= 32'd0;
                                t_P0 <= t_P0 + t_s0; t_P1 <= t_P0 + t_s0;
                                t_P2 <= t_P0 + t_s0; t_P3 <= t_P0 + t_s0; t_ps <= t_P0 + t_s0 + t_CB;
                            end
                        end
                    end else begin
                        t_pn <= t_pn + 8'd1;
                        t_ps <= t_ps + 64'd32;
                        if (st == S_LSRUN && !hm_first && !pf_v && !(pf_req && vr_valid)) st <= S_LSREAD;
                    end
                end else
                if (t_line + 32'd1 == t_row_lines) begin
                    t_line <= 32'd0;
                    t_flat <= t_flat + t_row_bytes;
                    if (last_row) st <= S_LEND;
                    else begin
                        if (st == S_LSRUN && !pf_v && !(pf_req && vr_valid)) st <= S_LSREAD;
                        if (inc3) begin
                            t_i3 <= t_i3 + 32'd1; t_P3 <= t_P3 + t_s3; t_ps <= t_P3 + t_s3 + t_CB;
                        end else if (inc2) begin
                            t_i2 <= t_i2 + 32'd1; t_i3 <= 32'd0;
                            t_P2 <= t_P2 + t_s2; t_P3 <= t_P2 + t_s2; t_ps <= t_P2 + t_s2 + t_CB;
                        end else if (inc1) begin
                            t_i1 <= t_i1 + 32'd1; t_i2 <= 32'd0; t_i3 <= 32'd0;
                            t_P1 <= t_P1 + t_s1; t_P2 <= t_P1 + t_s1; t_P3 <= t_P1 + t_s1; t_ps <= t_P1 + t_s1 + t_CB;
                        end else begin
                            t_i0 <= t_i0 + 32'd1; t_i1 <= 32'd0; t_i2 <= 32'd0; t_i3 <= 32'd0;
                            t_P0 <= t_P0 + t_s0; t_P1 <= t_P0 + t_s0;
                            t_P2 <= t_P0 + t_s0; t_P3 <= t_P0 + t_s0; t_ps <= t_P0 + t_s0 + t_CB;
                        end
                    end
                end else begin
                    t_line <= t_line + 32'd1;
                    if (st == S_LSRUN && !pf_v && !(pf_req && vr_valid)) st <= S_LSREAD;
                end
              end
            end

            S_LSREAD: if (vr_valid) begin
                sr_data <= vr_data;
                pf_v    <= 1'b0;
                st      <= S_LSRUN;
            end

            S_LDLOAD: begin
                if (d_fire) dlq <= dlq + 3'd1;
                if (dlq == 3'd4 || (d_fire && dlq == 3'd3)) st <= S_LDWAIT;
            end

            S_LDWAIT: if (dlr == 3'd4) begin
                dl_word <= 5'd0;
                st <= S_LDFOLD;
            end

            // The box element count, as S_DWAIT folds it while words 14-18
            // arrive: one dimension a step, from the words already in dl_buf.
            S_LDFOLD: begin
                dl_boxel <= (dl_word == 5'd0) ? box_factor(3'd0)
                          : (TXF_BOXEL != 0) ? box_mul2(dl_boxel, bf_q)
                                              : box_mul(dl_boxel, box_factor(dl_word[2:0]));
                if (dl_word == 5'd4) st <= S_DPARSE;
                else dl_word <= dl_word + 5'd1;
            end

            S_LEND: begin
                cm_open[t_cid] <= 1'b0;
                st <= S_IDLE;
            end

            S_DONE: if (!vw_hold) begin
                done        <= 1'b1;
                done_bar_en <= t_bar_en;
                done_bar    <= t_bar;
                t_bar_en    <= 1'b0;
                st          <= S_IDLE;
            end

            //---------------------------------------------------------------
            // A geometry this engine cannot execute is a fault, never an
            // approximation (sec 1.6): a wrong answer that looks right is the
            // one failure mode a capability model exists to prevent.
            S_FAULT: if (!vw_hold) begin
                fault       <= 1'b1;
                fault_code  <= t_fcode;
                fault_rctx  <= t_rctx;
                fault_pc    <= t_pc;
                done        <= 1'b1;
                done_err    <= 1'b1;
                done_bar_en <= t_bar_en;
                done_bar    <= t_bar;
                t_bar_en    <= 1'b0;
                st          <= S_IDLE;
            end

            default: st <= S_IDLE;
            endcase
        end
    end

    wire _unused = &{1'b0, d_dtype[0], 1'b0};

`ifndef SYNTHESIS
    // R41 T2: the registered walk state equals what it replaces. FAIL lines
    // fail the run (tools/run_test.sh).
    always @(posedge clk)
        if (rst_n && !flush) begin
            if ((st == S_TRUN || st == S_SRUN) && (t_rowv !== t_rowv_c))
                $display("FAIL tnca_tensor assert @%0t: registered row bounds %b, comparison %b", $time, t_rowv, t_rowv_c);
            if ((st == S_TRUN || st == S_SRUN) && (t_ps !== t_P3 + t_CB))
                $display("FAIL tnca_tensor assert @%0t: t_ps %h is not t_P3 + t_CB", $time, t_ps);
            if ((st == S_XRUN) && (x_oob_q !== x_unit_oob_c))
                $display("FAIL tnca_tensor assert @%0t: registered unit bounds %b, comparison %b", $time, x_oob_q, x_unit_oob_c);
        end
`endif

endmodule
