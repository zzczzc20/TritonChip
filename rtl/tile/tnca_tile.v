//==============================================================================
// tnca_tile -- one core, one NUCA slice, and their network interfaces
//
// The local mesh port carries four independent channels and each has exactly
// one user, so the core and the slice never contend for it:
//
//   in  VN_REQ   <- the core's requests, heading for some home slice
//   in  VN_RSP   <- this slice's responses, heading back to some core
//   out VN_REQ   -> requests that homed here, into this slice
//   out VN_RSP   -> responses to this core's earlier requests
//
// A core's request usually leaves the tile: the home slice is a function of the
// address (arch overview sec 10.1), not of who asked, so roughly 3 of every 4
// accesses in a 2x2 system cross the mesh. That is the design, not a defect --
// the whole point of a single shared NUCA level is that a line has one home and
// everyone reaches it, rather than each core keeping its own copy.
//
// Instruction fetch is local. Sec 1.1 allows a small instruction buffer
// explicitly and says the restriction is on the DATA storage hierarchy; if
// instruction fetch went through the NUCA its traffic would have to be counted
// in the mesh and slice bandwidth budgets.
//==============================================================================
`include "tnca_noc_pkg.vh"

module tnca_tile #(
    parameter TILE_ID     = 0,
    parameter NUM_TILES   = 4,
    parameter GLOBAL_GRID = 0,
    parameter HOST_ACCESS = 0,
    parameter NX = 2, NY = 2,
    parameter XW          = 2,
    parameter YW          = 2,
    // core
    parameter NUM_RCTX    = 2,
    parameter RCTX_W      = 1,
    parameter VLEN        = 16,
    parameter ELEN        = 32,
    parameter LW          = 4,
    parameter VREGS_PER_RCTX = 64,
    // R41 G2 resource sizing (defaults: the delivered machine): accumulator slots, mbarriers, the barrier epoch width
    parameter ACC_N = 16, ACC_W = 4, BAR_N = 32, BAR_W = 5, BAR_EPOCH_W = 48, FMA_IMPL = 0, MAC_DP = 0, MAC_CUTS = 29, MAC_F32 = 0, MTX_GEMV = 0, HOME_HASH = 0,
    // and the home slice's physical address width (64: unchanged; below 64 an
    // address at or above 2^(PHYS_ADDR_W-1) is folded so it stays out of range)
    parameter PHYS_ADDR_W = 64,
    parameter PHYS_VREGS  = 128,
    parameter PHYS_W      = 7,
    // Capability parameters, so the PROFILE decides and not this file. The
    // system profile keeps the SFU off -- that is the correct configuration,
    // not a defect -- but hard-coding it here is what let the target
    // description claim otherwise (audit F03). spec/r1_profiles.json is the
    // one place the value is chosen.
    // Optional R39/v5 core mechanisms; legacy system defaults stay unchanged.
    parameter USE_BANKED_VRF = 0,
    parameter VRF_BYPASS = 0,
    parameter FE_NOBUBBLE = 0,
    parameter VRF_PREFETCH = 0,
    parameter RCTX_SWITCH = 0,
    parameter MTX_ABUF = 0,
    parameter MTX_PIPE = 0,
    parameter CLKFIX2 = 0,   // R42 clk2: bit field of timing-pipelining options (tnca_core CLKFIX2); 0 = the shipped RTL, cycle for cycle
    parameter VRF_FWD = 0,   // R42 issue: writeback-to-R operand forwarding (tnca_core VRF_FWD)
    parameter MTX_VRF_REG = 0,
    // R42 shrink: area options as one bit field, 0 (default) = the shipped RTL. [1:0] home line data array RAM (0 distributed, 1 block, 2 UltraRAM:
    // tnca_home_pipe DATA_RAM), [3:2] home MSHR line buffer + target data RAM (AUX_RAM), [5:4] VRF response crossbar (tnca_vrf_banked XBAR),
    // [6] VRF valid bits in the bank RAM with a reset sweep (VLD_RAM).
    parameter SHRINK = 0,
    // R42 clk: pipeline fixes of the nine path families as one bit field, 0 (default) = the shipped RTL, cycle for cycle. Each set bit adds register
    // stages or retimes a cone (a bit that adds a cycle says so at its owner); architectural results are unchanged. Bits:
    // [0] LSU line engine: registered completion pick (+1 cycle on every fast-path load/store completion)
    // others are listed at the owning module (tnca_core CLKFIX).
    parameter CLKFIX = 0,
    parameter HYBRID_LSU = 0,
    parameter HOME_BACKGROUND_READS = 0,
    parameter HOME_LINE_WRITE_NOFILL = 0,   // R41 G4: full-line stores allocate without a fill
    parameter HOME_LINE_PIPE = 0,                // R41 G4: pipelined home (tnca_home_pipe) when HYBRID_LSU; 2: chained fills
    parameter TENSOR_LINE = 0,                   // R41 G4: the transfer engine's line path when HYBRID_LSU
    parameter TENSOR_LINE_HALF = 0,   // R42: half-line rows in the line engine (tnca_tensor LINE_HALF)
    parameter TENSOR_TAG_W = 0,   // R42: log2 of the line engine's word-walk tags (0: CTAG_W); at most PORT tag width - 3
    parameter SFU_LANES = 1,
    parameter NOC_PAYLOAD_W = HYBRID_LSU ? 720 : 216,
    parameter LSU_INFLIGHT = 1,
    parameter FPU_OVERLAP = 0,
    parameter RSLICE = 0,
    parameter RPAIR = 0,
    parameter HAS_SYS_ATOMICS = 0,
    parameter CACHE_MAINTENANCE = 0,
    parameter HAS_TENSOR_XPOSE = 0,
    parameter HAS_SFU     = 0,
    parameter HAS_ATOMICS = 1,
    parameter LSU_BEATS   = 8,
    parameter LSU_TAG_W   = 5,
    // slice
    parameter LINE_BYTES  = 64,
    parameter LINE_BITS   = 512,
    parameter SETS        = 64,
    parameter SET_W       = 6,
    parameter WAYS        = 8,
    parameter WAY_W       = 3,
    parameter MSHR_N      = 8,
    parameter MSHR_W      = 3,
    parameter TARGET_N    = 16,
    parameter TARGET_W    = 4,
    parameter RQ_N        = 8,
    parameter RQ_W        = 3,
    parameter SLICE_SRC_W = 4,
    parameter SLICE_TAG_W = 5,
    // DCO (rtl/nuca/tnca_tmu.v)
    parameter DCO_T       = 8,
    parameter DCO_REGISTERED_RANGES = 0,
    parameter NUCA_REGISTER_VICTIM_SELECT = 0,
    parameter NUCA_CACHE_DATA_PIPELINE = 0,
    parameter NUCA_SHARED_DATA_READ = 0,   // R41 G2: one LUTRAM read port per slice line array
    parameter NUCA_REGISTER_VICTIM_RANK = 0,
    parameter DCO_DEAD    = 16,
    parameter DCO_ID_W    = 16,
    parameter [63:0] TMU_BASE = 64'h0000_0000_7FFF_0000
) (
    input  wire                     clk,
    input  wire                     rst_n,

    // ---- launch -------------------------------------------------------------
    input  wire                     launch_valid,
    input  wire [63:0]              launch_pc,
    input  wire [NUM_RCTX-1:0]      launch_role_mask,
    input  wire [63:0]              launch_arg_base,
    input  wire [NUM_RCTX*PHYS_W-1:0] launch_vbase,
    input wire [3:0] grid_slice,
    input wire [31:0] grid_pid_x, grid_pid_y, grid_pid_z,
    input wire [31:0] grid_npid_x, grid_npid_y, grid_npid_z,
    input wire host_allow, host_valid, host_we,
    input wire cache_maint_valid,
    input wire [63:0] cache_maint_base,cache_maint_size,
    output wire cache_maint_ready,cache_maint_done,
    input wire [63:0] host_addr, host_wdata,
    input wire [7:0] host_be,
    output wire host_ready, host_rsp_valid, host_busy,
    output wire [63:0] host_rsp_data,
    output wire                     core_idle,

    output wire                     fault_valid,
    output wire [7:0]               fault_code,
    output wire [63:0]              fault_pc,
    output wire [23:0]              fault_detail,

    // ---- instruction port (local; see the header) ---------------------------
    output wire [63:0]              imem_addr,
    input  wire [63:0]              imem_data,

    // ---- mesh local port ----------------------------------------------------
    output wire [`TNCA_NOC_NV-1:0]                          l_in_valid,
    input  wire [`TNCA_NOC_NV-1:0]                          l_in_ready,
    output wire [`TNCA_NOC_NV*(XW+YW+NOC_PAYLOAD_W)-1:0] l_in_flit,
    input  wire [`TNCA_NOC_NV-1:0]                          l_out_valid,
    output wire [`TNCA_NOC_NV-1:0]                          l_out_ready,
    input  wire [`TNCA_NOC_NV*(XW+YW+NOC_PAYLOAD_W)-1:0] l_out_flit,

    // ---- this slice's memory port -------------------------------------------
    output wire                     mem_req_valid,
    input  wire                     mem_req_ready,
    output wire [63:0]              mem_req_addr,
    output wire                     mem_req_we,
    output wire [LINE_BITS-1:0]     mem_req_wdata,
    output wire [MSHR_W-1:0]        mem_req_tag,
    input  wire                     mem_rsp_valid,
    input  wire [MSHR_W-1:0]        mem_rsp_tag,
    input  wire [LINE_BITS-1:0]     mem_rsp_rdata,

    // ---- DCO: this slice's side of the TMU (straight through) -----------------
    input  wire [75:0]              dco_cfg,
    input  wire                       dco_owner_epoch,
    input  wire [DCO_T-1:0]         dco_t_valid,
    input  wire [DCO_T*64-1:0]      dco_t_base,
    input  wire [DCO_T*64-1:0]      dco_t_size,
    input  wire [DCO_T*65-1:0]      dco_t_end,
    input  wire [DCO_T-1:0]         dco_t_bypass,
    input  wire [DCO_T*6-1:0]       dco_t_lsb,
    input  wire [DCO_DEAD-1:0]      dco_dead_valid,
    input  wire [DCO_DEAD*DCO_ID_W-1:0] dco_dead_id,
    input  wire [15:0]              dco_slow,
    output wire                     tmu_wr_valid,
    input  wire                     tmu_wr_ready,
    output wire [11:0]              tmu_wr_off,
    output wire [63:0]              tmu_wr_data,
    output wire [SLICE_SRC_W-1:0]   tmu_wr_src,
    output wire [11:0]              tmu_rd_off,
    input  wire [63:0]              tmu_rd_data,
    output wire                     tmu_tl_valid,
    input  wire                     tmu_tl_ready,
    output wire [63:0]              tmu_tl_addr,
    output wire                     tmu_tl_drop,
    output wire [31:0]              perf_bypass,
    output wire [31:0]              perf_evict,
    output wire [31:0]              perf_dead_evict,
    output wire [3:0]               perf_gear,

    // ---- counters -----------------------------------------------------------
    output wire [63:0]              perf_cycles,
    output wire [63:0]              perf_issued,
    output wire [31:0]              perf_hit,
    output wire [31:0]              perf_miss,
    output wire [31:0]              perf_merge,
    output wire [31:0]              perf_wb,
    output wire [31:0]              perf_mshr_full,
    output wire [31:0]              perf_hit_past_block
);

    localparam CORE_DW=HYBRID_LSU ? 512 : 64;
    localparam CORE_BYTES=CORE_DW/8;
    localparam FW = XW + YW + NOC_PAYLOAD_W;
    // R41 G4: the slice's tag holds the core's whole port tag when the line
    // LSU's slots widen it (LSU_TAG_W > 5); otherwise it is SLICE_TAG_W.
    localparam S_TAG_W = LSU_TAG_W > SLICE_TAG_W ? LSU_TAG_W : SLICE_TAG_W;
    localparam [31:0] TILE_ID_32   = TILE_ID;
    localparam [31:0] NUM_TILES_32 = NUM_TILES;
    localparam VR = `TNCA_VN_REQ;
    localparam VS = `TNCA_VN_RSP;

    //==========================================================================
    // Core
    //==========================================================================
    wire                 c_req_valid, c_req_ready, c_req_we;
    wire [63:0] c_req_addr;
    wire [CORE_DW-1:0] c_req_wdata;
    wire [CORE_BYTES-1:0] c_req_be;
    wire [LSU_TAG_W-1:0] c_req_tag;
    wire [1:0]           c_req_hint;
    wire                 c_req_amo;
    wire [3:0]           c_req_aop;
    wire [CORE_DW-1:0] c_req_cmp;
    wire                 c_rsp_valid;
    wire [LSU_TAG_W-1:0] c_rsp_tag;
    wire [CORE_DW-1:0] c_rsp_rdata;

    // R42 clk3t (CLKFIX2 bit 29, RSTTREE2): the second tier. Every unit of the tile (the copies below, the network interfaces, the launch gating) hangs off ONE register that is a
    // copy of the root reset, instead of each taking the root across the SLR boundary (link 1c: the root reset drove 5,367 endpoints, up to 7.4 ns of net, most of them in the tiles and
    // the mesh). The tile's units see reset one register later than before (assert and release), all of them in the same cycle; the launch is gated by the same copy.
    wire rst_i;
    generate if (CLKFIX2[29]) begin : g_rst_t2
        (* max_fanout = 400 *) reg rt_q;
        always @(posedge clk) rt_q <= rst_n;
        assign rst_i = rt_q;
    end else begin : g_rst_t20
        assign rst_i = rst_n;
    end endgenerate

    // R42 clk (CLKFIX[11], RSTTREE): one registered copy of the reset for the whole core (`max_fanout` so it is replicated by ~800 endpoints). The units inside the core that
    // have their own copies (LSU, matrix) now hang off this one, a register deeper than the home pipe's copy; the core's own registers and the transfer engine, which took the
    // tile's root reset directly (port-delay screen: rst_n -> u_txf 217 and core own 201 endpoints at -0.55 / -0.46 ns), are one register deep.
    wire rst_core_n;
    generate if (((CLKFIX >> 11) & 1) != 0) begin : g_rst_core
        (* max_fanout = 800 *) reg rc_q;
        always @(posedge clk) rc_q <= rst_i;
        assign rst_core_n = rc_q;
    end else begin : g_rst_core0
        assign rst_core_n = rst_i;
    end endgenerate

    // R42 clk (CLKFIX[15], LREG): the launch is registered inside the tile before it reaches the core. `launch_valid` was one shell flop fanning out into the enables
    // and clears of the core, the matrix and the transfer engine (census with a 2.5 ns port delay: arrival 6.8 / 6.7 / 5.2 ns at 3,171 / 2,704 / 3,253 endpoints).
    // The register is `max_fanout` so synthesis makes one copy per ~800 endpoints; the launch payload is registered with it (loaded every cycle). The core starts
    // one cycle later, so `core_idle` stays low in that cycle (the shell reads started && tile_idle as completion). +1 cycle per launch.
    localparam CF_LREG = (CLKFIX >> 15) & 1;
    (* max_fanout = 800 *) reg launch_valid_r;
    reg [63:0]              launch_pc_r, launch_arg_base_r;
    reg [NUM_RCTX-1:0]      launch_role_mask_r;
    reg [3:0]               launch_slice_r;
    reg [31:0]              launch_pid_x_r, launch_pid_y_r, launch_pid_z_r, launch_npid_x_r, launch_npid_y_r, launch_npid_z_r;
    reg [NUM_RCTX*PHYS_W-1:0] launch_vbase_r;
    wire [3:0]  l_slice  = GLOBAL_GRID ? grid_slice : 4'd0;
    wire [31:0] l_pid_x  = GLOBAL_GRID ? grid_pid_x : TILE_ID_32;
    wire [31:0] l_pid_y  = GLOBAL_GRID ? grid_pid_y : 32'd0;
    wire [31:0] l_pid_z  = GLOBAL_GRID ? grid_pid_z : 32'd0;
    wire [31:0] l_npid_x = GLOBAL_GRID ? grid_npid_x : NUM_TILES_32;
    wire [31:0] l_npid_y = GLOBAL_GRID ? grid_npid_y : 32'd1;
    wire [31:0] l_npid_z = GLOBAL_GRID ? grid_npid_z : 32'd1;
    always @(posedge clk) begin
        launch_valid_r <= rst_i && launch_valid;
        launch_pc_r <= launch_pc; launch_arg_base_r <= launch_arg_base; launch_role_mask_r <= launch_role_mask; launch_slice_r <= l_slice;
        launch_pid_x_r <= l_pid_x; launch_pid_y_r <= l_pid_y; launch_pid_z_r <= l_pid_z;
        launch_npid_x_r <= l_npid_x; launch_npid_y_r <= l_npid_y; launch_npid_z_r <= l_npid_z; launch_vbase_r <= launch_vbase;
    end
    wire core_idle_w;
    assign core_idle = CF_LREG ? (core_idle_w && !launch_valid_r) : core_idle_w;

    tnca_core #(
        .HYBRID_LSU(HYBRID_LSU),.TENSOR_LINE(TENSOR_LINE),.TENSOR_LINE_HALF(TENSOR_LINE_HALF),.TENSOR_TAG_W(TENSOR_TAG_W),.SFU_LANES(SFU_LANES),
        .MEM_DW(CORE_DW),.MEM_BYTES(CORE_BYTES),.MEM_SHIFT(HYBRID_LSU ? 6 : 3),
        .NUM_RCTX(NUM_RCTX), .RCTX_W(RCTX_W), .VLEN(VLEN), .ELEN(ELEN), .LW(LW),
        .VREGS_PER_RCTX(VREGS_PER_RCTX), .ACC_N(ACC_N), .ACC_W(ACC_W), .BAR_N(BAR_N), .BAR_W(BAR_W), .BAR_EPOCH_W(BAR_EPOCH_W), .FMA_IMPL(FMA_IMPL), .MAC_DP(MAC_DP), .MAC_CUTS(MAC_CUTS), .MAC_F32(MAC_F32), .MTX_GEMV(MTX_GEMV), .PHYS_VREGS(PHYS_VREGS), .PHYS_W(PHYS_W),
        .CORE_ID(TILE_ID), .NUM_CORES(NUM_TILES),
        .USE_BANKED_VRF(USE_BANKED_VRF),
        .VRF_BYPASS(VRF_BYPASS),
        .FE_NOBUBBLE(FE_NOBUBBLE),
        .VRF_PREFETCH(VRF_PREFETCH),
        .RCTX_SWITCH(RCTX_SWITCH),
        .CLKFIX2(CLKFIX2),
        .MTX_ABUF(MTX_ABUF), .MTX_PIPE(MTX_PIPE), .VRF_FWD(VRF_FWD),
        .MTX_VRF_REG(MTX_VRF_REG),
        .VRF_XBAR((SHRINK >> 4) & 3), .VRF_VLD_RAM((SHRINK >> 6) & 1), .CLKFIX(CLKFIX),
        .LSU_INFLIGHT(LSU_INFLIGHT),
        .FPU_OVERLAP(FPU_OVERLAP),
        .RSLICE(RSLICE),
        .RPAIR(RPAIR),
        .HAS_SYS_ATOMICS(HAS_SYS_ATOMICS),
        .HAS_TENSOR_XPOSE(HAS_TENSOR_XPOSE),
        .HAS_SFU(HAS_SFU), .HAS_ATOMICS(HAS_ATOMICS),
        // The hybrid path adds a path bit ahead of the pair's unit bit.
        // Use every beat tag representable in the remaining port bits, up to
        // the configured LSU limit; the default five-bit port still fits four.
        .LSU_BEATS(HYBRID_LSU && LSU_BEATS > (1 << (LSU_TAG_W-3)) ?
                   (1 << (LSU_TAG_W-3)) : LSU_BEATS), .LSU_TAG_W(LSU_TAG_W)
    ) u_core (
        .clk(clk), .rst_n(rst_core_n),
        .launch_valid(CF_LREG ? launch_valid_r : launch_valid), .launch_pc(CF_LREG ? launch_pc_r : launch_pc),
        .launch_role_mask(CF_LREG ? launch_role_mask_r : launch_role_mask), .launch_slice(CF_LREG ? launch_slice_r : l_slice),
        .launch_pid_x(CF_LREG ? launch_pid_x_r : l_pid_x),
        .launch_pid_y(CF_LREG ? launch_pid_y_r : l_pid_y), .launch_pid_z(CF_LREG ? launch_pid_z_r : l_pid_z),
        .launch_npid_x(CF_LREG ? launch_npid_x_r : l_npid_x),
        .launch_npid_y(CF_LREG ? launch_npid_y_r : l_npid_y), .launch_npid_z(CF_LREG ? launch_npid_z_r : l_npid_z),
        .launch_arg_base(CF_LREG ? launch_arg_base_r : launch_arg_base), .launch_vbase(CF_LREG ? launch_vbase_r : launch_vbase),
        .core_idle(core_idle_w),
        .fault_valid(fault_valid), .fault_code(fault_code),
        .fault_pc(fault_pc), .fault_rctx(), .fault_detail(fault_detail),
        .imem_addr(imem_addr), .imem_data(imem_data),
        .mem_req_valid(c_req_valid), .mem_req_ready(c_req_ready),
        .mem_req_addr(c_req_addr), .mem_req_we(c_req_we),
        .mem_req_be(c_req_be), .mem_req_wdata(c_req_wdata),
        .mem_req_tag(c_req_tag), .mem_req_hint(c_req_hint),
        .mem_req_amo(c_req_amo), .mem_req_aop(c_req_aop),
        .mem_req_cmp(c_req_cmp),
        .mem_rsp_valid(c_rsp_valid), .mem_rsp_tag(c_rsp_tag),
        .mem_rsp_rdata(c_rsp_rdata),
        .perf_cycles(perf_cycles), .perf_issued(perf_issued),
        .perf_stall_hazard(), .perf_stall_lsu(), .perf_stall_wb(), .perf_squash()
    );

    //==========================================================================
    // Network interfaces
    //==========================================================================
    wire            ni_in_v_req, ni_in_r_req;
    wire [FW-1:0]   ni_in_f_req;
    wire            ni_out_v_rsp, ni_out_r_rsp;
    wire [FW-1:0]   ni_out_f_rsp;

    wire n_req_valid,n_req_ready,n_req_we,n_req_amo,n_rsp_valid;
    wire [63:0] n_req_addr,n_req_cmp;
    wire [CORE_DW-1:0] n_req_wdata,n_rsp_rdata;
    wire [CORE_BYTES-1:0] n_req_be;wire [3:0] n_req_aop;
    wire [LSU_TAG_W-1:0] n_req_tag,n_rsp_tag;
    generate if(HOST_ACCESS) begin: g_host_mux
        // Second copy of the registered quiescence permission, inside this
        // tile (and so inside its SLR pblock). tnca_top proves the global
        // permission is constant while a host access is pending; the grant
        // flop is the only consumer.
        reg host_allow_q;
        always @(posedge clk) host_allow_q <= rst_i && host_allow;
        tnca_idle_host_mux #(.TAG_W(LSU_TAG_W),.DATA_W(CORE_DW)) u_host (
            .clk(clk),.rst_n(rst_i),.host_allow(host_allow_q),
            .c_valid(c_req_valid),.c_ready(c_req_ready),.c_addr(c_req_addr),.c_wdata(c_req_wdata),
            .c_cmp(c_req_cmp[63:0]),.c_we(c_req_we),.c_amo(c_req_amo),.c_be(c_req_be),.c_aop(c_req_aop),.c_tag(c_req_tag),
            .c_rsp_valid(c_rsp_valid),.c_rsp_tag(c_rsp_tag),.c_rsp_data(c_rsp_rdata),
            .h_valid(host_valid),.h_ready(host_ready),.h_we(host_we),.h_addr(host_addr),
            .h_wdata(host_wdata),.h_be(host_be),.h_rsp_valid(host_rsp_valid),.h_rsp_data(host_rsp_data),.host_busy(host_busy),
            .n_valid(n_req_valid),.n_ready(n_req_ready),.n_addr(n_req_addr),.n_wdata(n_req_wdata),
            .n_cmp(n_req_cmp),.n_we(n_req_we),.n_amo(n_req_amo),.n_be(n_req_be),.n_aop(n_req_aop),.n_tag(n_req_tag),
            .n_rsp_valid(n_rsp_valid),.n_rsp_tag(n_rsp_tag),.n_rsp_data(n_rsp_rdata));
    end else begin: g_core_only
        assign n_req_valid=c_req_valid;assign c_req_ready=n_req_ready;
        assign n_req_addr=c_req_addr;assign n_req_wdata=c_req_wdata;assign n_req_cmp=c_req_cmp[63:0];
        assign n_req_we=c_req_we;assign n_req_amo=c_req_amo;assign n_req_be=c_req_be;
        assign n_req_aop=c_req_aop;assign n_req_tag=c_req_tag;
        assign c_rsp_valid=n_rsp_valid;assign c_rsp_tag=n_rsp_tag;assign c_rsp_rdata=n_rsp_rdata;
        assign host_ready=0;assign host_rsp_valid=0;assign host_rsp_data=0;assign host_busy=0;
    end endgenerate

    tnca_core_ni #(
        .DATA_W(CORE_DW),.PAYLOAD_W(NOC_PAYLOAD_W),
        .NX(NX), .NY(NY), .XW(XW), .YW(YW), .TAG_W(LSU_TAG_W), .SRC_W(SLICE_SRC_W),
        .MY_ID(TILE_ID), .LINE_SH(6), .RSTD(CLKFIX2[30]), .HOME_HASH(HOME_HASH)
    ) u_cni (
        .clk(clk), .rst_n(rst_i),
        .req_valid(n_req_valid), .req_ready(n_req_ready),
        .req_addr(n_req_addr), .req_we(n_req_we), .req_be(n_req_be),
        .req_wdata(n_req_wdata), .req_tag(n_req_tag),
        .req_amo(n_req_amo), .req_aop(n_req_aop), .req_cmp(n_req_cmp),
        .rsp_valid(n_rsp_valid), .rsp_tag(n_rsp_tag), .rsp_rdata(n_rsp_rdata),
        .net_in_valid_req(ni_in_v_req), .net_in_ready_req(ni_in_r_req),
        .net_in_flit_req(ni_in_f_req),
        .net_in_valid_rsp(), .net_in_ready_rsp(1'b1), .net_in_flit_rsp(),
        .net_out_valid_req(1'b0), .net_out_ready_req(), .net_out_flit_req({FW{1'b0}}),
        .net_out_valid_rsp(ni_out_v_rsp), .net_out_ready_rsp(ni_out_r_rsp),
        .net_out_flit_rsp(ni_out_f_rsp)
    );

    wire                    s_req_valid, s_req_ready, s_req_we;
    wire [63:0] s_req_addr;
    wire [CORE_DW-1:0] s_req_wdata;
    wire [CORE_BYTES-1:0] s_req_be;
    wire                    s_req_amo;
    wire [3:0]              s_req_aop;
    wire [63:0]             s_req_cmp;
    wire [SLICE_SRC_W-1:0]  s_req_src;
    wire [S_TAG_W-1:0]  s_req_tag;
    wire                    s_rsp_valid, s_rsp_ready;
    wire [SLICE_SRC_W-1:0]  s_rsp_src;
    wire [S_TAG_W-1:0]  s_rsp_tag;
    wire [CORE_DW-1:0] s_rsp_rdata;

    wire            ni_in_v_rsp, ni_in_r_rsp;
    wire [FW-1:0]   ni_in_f_rsp;
    wire            ni_out_v_req, ni_out_r_req;
    wire [FW-1:0]   ni_out_f_req;

    tnca_slice_ni #(
        .DATA_W(CORE_DW),.PAYLOAD_W(NOC_PAYLOAD_W),
        .NX(NX), .NY(NY), .XW(XW), .YW(YW), .TAG_W(S_TAG_W), .WTAG_W(LSU_TAG_W), .SRC_W(SLICE_SRC_W)
    ) u_sni (
        .clk(clk), .rst_n(rst_i),
        .req_valid(s_req_valid), .req_ready(s_req_ready),
        .req_addr(s_req_addr), .req_we(s_req_we), .req_be(s_req_be),
        .req_wdata(s_req_wdata), .req_src(s_req_src), .req_tag(s_req_tag),
        .req_amo(s_req_amo), .req_aop(s_req_aop), .req_cmp(s_req_cmp),
        .rsp_valid(s_rsp_valid), .rsp_ready(s_rsp_ready),
        .rsp_src(s_rsp_src), .rsp_tag(s_rsp_tag), .rsp_rdata(s_rsp_rdata),
        .net_in_valid_req(), .net_in_ready_req(1'b1), .net_in_flit_req(),
        .net_in_valid_rsp(ni_in_v_rsp), .net_in_ready_rsp(ni_in_r_rsp),
        .net_in_flit_rsp(ni_in_f_rsp),
        .net_out_valid_req(ni_out_v_req), .net_out_ready_req(ni_out_r_req),
        .net_out_flit_req(ni_out_f_req),
        .net_out_valid_rsp(1'b0), .net_out_ready_rsp(), .net_out_flit_rsp({FW{1'b0}})
    );

    //==========================================================================
    // R41 G2: the home slice's physical address width. With PHYS_ADDR_W < 64
    // the slice keeps PHYS_ADDR_W bits: the low PHYS_ADDR_W-1 bits of an
    // address and, as the top bit, whether any higher bit was set. An address
    // below 2^(PHYS_ADDR_W-1) is unchanged; one at or above it reaches memory
    // as an address at or above 2^(PHYS_ADDR_W-1), which no outlet aperture of
    // the image contains, so it still faults instead of aliasing a real line.
    // A maintenance size that does not fit saturates (it covers every line).
    //==========================================================================
    localparam SA_W = PHYS_ADDR_W;
    wire [SA_W-1:0] sl_req_addr, sl_maint_base, sl_maint_size, sl_unused_size;
    tnca_addr_fold #(.W(SA_W)) u_fold_req (.addr(s_req_addr), .size(64'd0),
        .addr_w(sl_req_addr), .size_w(sl_unused_size));
    tnca_addr_fold #(.W(SA_W)) u_fold_maint (.addr(cache_maint_base), .size(cache_maint_size),
        .addr_w(sl_maint_base), .size_w(sl_maint_size));
    wire [SA_W-1:0] sl_mem_req_addr;
    generate if (SA_W < 64) begin : g_narrow_home
        assign mem_req_addr = {{(64-SA_W){1'b0}}, sl_mem_req_addr};
    end else begin : g_full_home
        assign mem_req_addr = sl_mem_req_addr;
    end endgenerate

    //==========================================================================
    // NUCA slice
    //==========================================================================
    // Keep private cache lookup/replacement logic with its state, so the
    // tile's SLR constraint also owns the complete combinational cone.
    localparam HOME_PIPE_ON = HOME_LINE_PIPE && HYBRID_LSU;
    wire hs_maint_ready, hp_maint_ready;
    wire hs_maint_done, hp_maint_done;
    wire hs_req_ready, hp_req_ready;
    wire hs_rsp_valid, hp_rsp_valid;
    wire [SLICE_SRC_W-1:0] hs_rsp_src, hp_rsp_src;
    wire [S_TAG_W-1:0] hs_rsp_tag, hp_rsp_tag;
    wire [CORE_DW-1:0] hs_rsp_rdata, hp_rsp_rdata;
    wire hs_mem_req_valid, hp_mem_req_valid;
    wire [SA_W-1:0] hs_mem_req_addr, hp_mem_req_addr;
    wire hs_mem_req_we, hp_mem_req_we;
    wire [LINE_BITS-1:0] hs_mem_req_wdata, hp_mem_req_wdata;
    wire [MSHR_W-1:0] hs_mem_req_tag, hp_mem_req_tag;
    wire [31:0] hs_perf_hit, hp_perf_hit;
    wire [31:0] hs_perf_miss, hp_perf_miss;
    wire [31:0] hs_perf_merge, hp_perf_merge;
    wire [31:0] hs_perf_mshr_full, hp_perf_mshr_full;
    wire [31:0] hs_perf_wb, hp_perf_wb;
    wire [31:0] hs_perf_hit_past_block, hp_perf_hit_past_block;
    wire hs_tmu_wr_valid, hp_tmu_wr_valid;
    // R42 clk2 (CLKFIX2 bit 13, tnca_tmu RDY_LATE): the TMU's write ready reaches the home slice through one register (the slice sees it a cycle late; the TMU ignores its
    // valid in that cycle), so the slice's stall/enable fan-out of the ready starts from a flop in the tile instead of from the port. +1 cycle per TMU register write.
    wire tmu_wr_ready_l;
    generate if(CLKFIX2[13])begin:g_wr_late
     (* dont_touch="true" *) reg wr_q;
     always @(posedge clk)begin if(!rst_i)wr_q<=1'b0; else wr_q<=tmu_wr_ready;end
     assign tmu_wr_ready_l=wr_q;
    end else begin:g_wr_direct assign tmu_wr_ready_l=tmu_wr_ready; end endgenerate
    wire [11:0] hs_tmu_wr_off, hp_tmu_wr_off;
    wire [63:0] hs_tmu_wr_data, hp_tmu_wr_data;
    wire [SLICE_SRC_W-1:0] hs_tmu_wr_src, hp_tmu_wr_src;
    wire [11:0] hs_tmu_rd_off, hp_tmu_rd_off;
    wire hs_tmu_tl_valid, hp_tmu_tl_valid;
    wire [63:0] hs_tmu_tl_addr, hp_tmu_tl_addr;
    wire hs_tmu_tl_drop, hp_tmu_tl_drop;
    wire [31:0] hs_perf_bypass, hp_perf_bypass;
    wire [31:0] hs_perf_evict, hp_perf_evict;
    wire [31:0] hs_perf_dead_evict, hp_perf_dead_evict;
    wire [3:0] hs_perf_gear, hp_perf_gear;
    // R41 G4: the serial slice exists only without the pipelined home, so the
    // hierarchy reports the area that is built (it was idle but synthesised,
    // and grew with HOME_MSHR_N). Its outputs read as zero otherwise.
    generate if (!HOME_PIPE_ON) begin : g_slice
    (* KEEP_HIERARCHY = "yes" *) tnca_nuca_slice #(
        .REGISTER_VICTIM_OWNER(1), .REGISTER_VICTIM_SELECT(NUCA_REGISTER_VICTIM_SELECT), .CACHE_DATA_PIPELINE(NUCA_CACHE_DATA_PIPELINE), .SHARED_DATA_READ(NUCA_SHARED_DATA_READ), .REGISTER_VICTIM_RANK(NUCA_REGISTER_VICTIM_RANK), .MAINTENANCE(CACHE_MAINTENANCE), .DCO_REGISTERED_RANGES(DCO_REGISTERED_RANGES),
        .FULL_LINE_TAG(!(NX==2 && NY==2)),
        .ADDR_W(SA_W), .LINE_BYTES(LINE_BYTES), .LINE_BITS(LINE_BITS),
        .WORD_BITS(CORE_DW), .WORD_BYTES(CORE_BYTES), .HIT_CHAIN(HYBRID_LSU), .FAST_FILL_READ(HYBRID_LSU), .BACKGROUND_READ_REQUESTS(HOME_BACKGROUND_READS), .LINE_WRITE_NOFILL(HOME_LINE_WRITE_NOFILL),
        .SETS(SETS), .SET_W(SET_W), .WAYS(WAYS), .WAY_W(WAY_W),
        .MSHR_N(MSHR_N), .MSHR_W(MSHR_W),
        .TARGET_N(TARGET_N), .TARGET_W(TARGET_W),
        .RQ_N(RQ_N), .RQ_W(RQ_W),
        .SRC_W(SLICE_SRC_W), .TAG_W(S_TAG_W),
        .SLICE_ID(TILE_ID),
        .DCO_T(DCO_T), .DCO_DEAD(DCO_DEAD), .DCO_ID_W(DCO_ID_W),
        .TMU_BASE(TMU_BASE)
    ) u_slice (
        .clk(clk), .rst_n(rst_i),
        .maint_valid(cache_maint_valid && !HOME_PIPE_ON),.maint_base(sl_maint_base),.maint_size(sl_maint_size),
        .maint_ready(hs_maint_ready),.maint_done(hs_maint_done),.maint_busy(),
        .req_ready(hs_req_ready), .req_valid(s_req_valid && !HOME_PIPE_ON),
        .req_addr(sl_req_addr), .req_we(s_req_we), .req_be(s_req_be),
        .req_wdata(s_req_wdata), .req_src(s_req_src), .req_tag(s_req_tag),
        .req_amo(s_req_amo), .req_aop(s_req_aop), .req_cmp({{(CORE_DW-64){1'b0}},s_req_cmp}),
        .rsp_valid(hs_rsp_valid), .rsp_ready(s_rsp_ready),
        .rsp_src(hs_rsp_src), .rsp_tag(hs_rsp_tag), .rsp_rdata(hs_rsp_rdata),
        .mem_req_valid(hs_mem_req_valid), .mem_req_ready(mem_req_ready),
        .mem_req_addr(hs_mem_req_addr), .mem_req_we(hs_mem_req_we),
        .mem_req_wdata(hs_mem_req_wdata), .mem_req_tag(hs_mem_req_tag),
        .mem_rsp_valid(mem_rsp_valid && !HOME_PIPE_ON), .mem_rsp_tag(mem_rsp_tag),
        .mem_rsp_rdata(mem_rsp_rdata),
        .perf_hit(hs_perf_hit), .perf_miss(hs_perf_miss), .perf_merge(hs_perf_merge),
        .perf_mshr_full(hs_perf_mshr_full), .perf_target_full(),
        .perf_wb(hs_perf_wb), .perf_hit_past_block(hs_perf_hit_past_block),
        .dco_owner_epoch(dco_owner_epoch), .dco_cfg(dco_cfg), .dco_t_valid(dco_t_valid), .dco_t_base(dco_t_base),
        .dco_t_end(dco_t_end), .dco_t_size(dco_t_size), .dco_t_bypass(dco_t_bypass), .dco_t_lsb(dco_t_lsb),
        .dco_dead_valid(dco_dead_valid), .dco_dead_id(dco_dead_id),
        .dco_slow(dco_slow),
        .tmu_wr_valid(hs_tmu_wr_valid), .tmu_wr_ready(tmu_wr_ready_l),
        .tmu_wr_off(hs_tmu_wr_off), .tmu_wr_data(hs_tmu_wr_data), .tmu_wr_src(hs_tmu_wr_src),
        .tmu_rd_off(hs_tmu_rd_off), .tmu_rd_data(tmu_rd_data),
        .tmu_tl_valid(hs_tmu_tl_valid), .tmu_tl_ready(tmu_tl_ready),
        .tmu_tl_addr(hs_tmu_tl_addr), .tmu_tl_drop(hs_tmu_tl_drop),   // a 64-bit port at any ADDR_W
        .perf_bypass(hs_perf_bypass), .perf_evict(hs_perf_evict),
        .perf_dead_evict(hs_perf_dead_evict), .perf_gear(hs_perf_gear)
    );
    end else begin : g_no_slice
        assign hs_maint_ready = 1'b0; assign hs_maint_done = 1'b0; assign hs_req_ready = 1'b0;
        assign hs_rsp_valid = 1'b0; assign hs_rsp_src = {SLICE_SRC_W{1'b0}}; assign hs_rsp_tag = {S_TAG_W{1'b0}};
        assign hs_rsp_rdata = {CORE_DW{1'b0}}; assign hs_mem_req_valid = 1'b0; assign hs_mem_req_addr = {SA_W{1'b0}};
        assign hs_mem_req_we = 1'b0; assign hs_mem_req_wdata = {LINE_BITS{1'b0}}; assign hs_mem_req_tag = {MSHR_W{1'b0}};
        assign hs_perf_hit = 32'd0; assign hs_perf_miss = 32'd0; assign hs_perf_merge = 32'd0;
        assign hs_perf_mshr_full = 32'd0; assign hs_perf_wb = 32'd0; assign hs_perf_hit_past_block = 32'd0;
        assign hs_tmu_wr_valid = 1'b0; assign hs_tmu_wr_off = 12'd0; assign hs_tmu_wr_data = 64'd0;
        assign hs_tmu_wr_src = {SLICE_SRC_W{1'b0}}; assign hs_tmu_rd_off = 12'd0; assign hs_tmu_tl_valid = 1'b0;
        assign hs_tmu_tl_addr = 64'd0; assign hs_tmu_tl_drop = 1'b0; assign hs_perf_bypass = 32'd0;
        assign hs_perf_evict = 32'd0; assign hs_perf_dead_evict = 32'd0; assign hs_perf_gear = 4'd0;
    end endgenerate

    // R41 G4: the pipelined home. The serial slice above stays the instance
    // serial slice (g_slice.u_slice) is built only when it is off.
    generate if (HOME_PIPE_ON) begin : g_home_pipe
    // R42 clk (CLKFIX[11] RSTTREE): a registered, dont_touch copy of the reset for the units below. The run-3 image drove 21k reset-started endpoints from one
    // synchroniser flop (8.4-9.2 ns of net); every copy hangs off the incoming reset one register deep, so all copies assert and release in the same cycle
    // (the incoming reset is the root in every module that makes copies). 0 cycles in operation; reset reaches these units one cycle later.
    wire rst_hp_n;
    if(((CLKFIX>>11)&1)!=0)begin:g_rst_loc
     (* max_fanout = 1500 *) reg hp_q;   // the home pipe's whole control block is a synchronous reset (~10k endpoints): synthesis may replicate this copy (max_fanout), dont_touch could not
     always @(posedge clk)begin hp_q<=rst_i;end
     assign rst_hp_n=hp_q;
    end else begin:g_rst_loc0 assign rst_hp_n=rst_i; end
    (* KEEP_HIERARCHY = "yes" *) tnca_home_pipe #(
        .MAINTENANCE(CACHE_MAINTENANCE), .FULL_LINE_TAG(!(NX==2 && NY==2)),
        .ADDR_W(SA_W), .LINE_BYTES(LINE_BYTES), .LINE_BITS(LINE_BITS),
        .WORD_BITS(CORE_DW), .WORD_BYTES(CORE_BYTES), .LINE_WRITE_NOFILL(HOME_LINE_WRITE_NOFILL),
        .SETS(SETS), .SET_W(SET_W), .WAYS(WAYS), .WAY_W(WAY_W),
        .MSHR_N(MSHR_N), .MSHR_W(MSHR_W), .TARGET_N(TARGET_N), .TARGET_W(TARGET_W),
        .RQ_N(RQ_N), .RQ_W(RQ_W), .SRC_W(SLICE_SRC_W), .TAG_W(S_TAG_W),
        .SLICE_ID(TILE_ID), .DCO_T(DCO_T), .DCO_DEAD(DCO_DEAD), .DCO_ID_W(DCO_ID_W), .TMU_BASE(TMU_BASE),
        .FILL_CHAIN(HOME_LINE_PIPE >= 2 ? 1 : 0),
        .DATA_RAM(SHRINK & 3), .AUX_RAM((SHRINK >> 2) & 3), .CLKFIX(CLKFIX), .MSHR_FIFO(HOME_LINE_PIPE >= 3 ? 1 : 0)
    ) u_home_pipe (
        .clk(clk), .rst_n(rst_hp_n), .maint_valid(cache_maint_valid), .maint_base(sl_maint_base), .maint_size(sl_maint_size), .maint_busy(), .req_valid(s_req_valid), .req_addr(sl_req_addr), .req_we(s_req_we), .req_be(s_req_be), .req_wdata(s_req_wdata), .req_src(s_req_src), .req_tag(s_req_tag), .req_amo(s_req_amo), .req_aop(s_req_aop), .req_cmp({{(CORE_DW-64){1'b0}},s_req_cmp}), .rsp_ready(s_rsp_ready), .mem_req_ready(mem_req_ready), .mem_rsp_valid(mem_rsp_valid), .mem_rsp_tag(mem_rsp_tag), .mem_rsp_rdata(mem_rsp_rdata), .perf_target_full(), .dco_owner_epoch(dco_owner_epoch), .dco_cfg(dco_cfg), .dco_t_valid(dco_t_valid), .dco_t_base(dco_t_base), .dco_t_end(dco_t_end), .dco_t_size(dco_t_size), .dco_t_bypass(dco_t_bypass), .dco_t_lsb(dco_t_lsb), .dco_dead_valid(dco_dead_valid), .dco_dead_id(dco_dead_id), .dco_slow(dco_slow), .tmu_wr_ready(tmu_wr_ready_l), .tmu_rd_data(tmu_rd_data), .tmu_tl_ready(tmu_tl_ready),
        .maint_ready(hp_maint_ready), .maint_done(hp_maint_done), .req_ready(hp_req_ready), .rsp_valid(hp_rsp_valid), .rsp_src(hp_rsp_src), .rsp_tag(hp_rsp_tag), .rsp_rdata(hp_rsp_rdata), .mem_req_valid(hp_mem_req_valid), .mem_req_addr(hp_mem_req_addr), .mem_req_we(hp_mem_req_we), .mem_req_wdata(hp_mem_req_wdata), .mem_req_tag(hp_mem_req_tag), .perf_hit(hp_perf_hit), .perf_miss(hp_perf_miss), .perf_merge(hp_perf_merge), .perf_mshr_full(hp_perf_mshr_full), .perf_wb(hp_perf_wb), .perf_hit_past_block(hp_perf_hit_past_block), .tmu_wr_valid(hp_tmu_wr_valid), .tmu_wr_off(hp_tmu_wr_off), .tmu_wr_data(hp_tmu_wr_data), .tmu_wr_src(hp_tmu_wr_src), .tmu_rd_off(hp_tmu_rd_off), .tmu_tl_valid(hp_tmu_tl_valid), .tmu_tl_addr(hp_tmu_tl_addr), .tmu_tl_drop(hp_tmu_tl_drop), .perf_bypass(hp_perf_bypass), .perf_evict(hp_perf_evict), .perf_dead_evict(hp_perf_dead_evict), .perf_gear(hp_perf_gear)
    );
    end endgenerate
    assign cache_maint_ready = HOME_PIPE_ON ? hp_maint_ready : hs_maint_ready;
    assign cache_maint_done = HOME_PIPE_ON ? hp_maint_done : hs_maint_done;
    assign s_req_ready = HOME_PIPE_ON ? hp_req_ready : hs_req_ready;
    assign s_rsp_valid = HOME_PIPE_ON ? hp_rsp_valid : hs_rsp_valid;
    assign s_rsp_src = HOME_PIPE_ON ? hp_rsp_src : hs_rsp_src;
    assign s_rsp_tag = HOME_PIPE_ON ? hp_rsp_tag : hs_rsp_tag;
    assign s_rsp_rdata = HOME_PIPE_ON ? hp_rsp_rdata : hs_rsp_rdata;
    assign mem_req_valid = HOME_PIPE_ON ? hp_mem_req_valid : hs_mem_req_valid;
    assign sl_mem_req_addr = HOME_PIPE_ON ? hp_mem_req_addr : hs_mem_req_addr;
    assign mem_req_we = HOME_PIPE_ON ? hp_mem_req_we : hs_mem_req_we;
    assign mem_req_wdata = HOME_PIPE_ON ? hp_mem_req_wdata : hs_mem_req_wdata;
    assign mem_req_tag = HOME_PIPE_ON ? hp_mem_req_tag : hs_mem_req_tag;
    assign perf_hit = HOME_PIPE_ON ? hp_perf_hit : hs_perf_hit;
    assign perf_miss = HOME_PIPE_ON ? hp_perf_miss : hs_perf_miss;
    assign perf_merge = HOME_PIPE_ON ? hp_perf_merge : hs_perf_merge;
    assign perf_mshr_full = HOME_PIPE_ON ? hp_perf_mshr_full : hs_perf_mshr_full;
    assign perf_wb = HOME_PIPE_ON ? hp_perf_wb : hs_perf_wb;
    assign perf_hit_past_block = HOME_PIPE_ON ? hp_perf_hit_past_block : hs_perf_hit_past_block;
    assign tmu_wr_valid = HOME_PIPE_ON ? hp_tmu_wr_valid : hs_tmu_wr_valid;
    assign tmu_wr_off = HOME_PIPE_ON ? hp_tmu_wr_off : hs_tmu_wr_off;
    assign tmu_wr_data = HOME_PIPE_ON ? hp_tmu_wr_data : hs_tmu_wr_data;
    assign tmu_wr_src = HOME_PIPE_ON ? hp_tmu_wr_src : hs_tmu_wr_src;
    assign tmu_rd_off = HOME_PIPE_ON ? hp_tmu_rd_off : hs_tmu_rd_off;
    assign tmu_tl_valid = HOME_PIPE_ON ? hp_tmu_tl_valid : hs_tmu_tl_valid;
    assign tmu_tl_addr = HOME_PIPE_ON ? hp_tmu_tl_addr : hs_tmu_tl_addr;
    assign tmu_tl_drop = HOME_PIPE_ON ? hp_tmu_tl_drop : hs_tmu_tl_drop;
    assign perf_bypass = HOME_PIPE_ON ? hp_perf_bypass : hs_perf_bypass;
    assign perf_evict = HOME_PIPE_ON ? hp_perf_evict : hs_perf_evict;
    assign perf_dead_evict = HOME_PIPE_ON ? hp_perf_dead_evict : hs_perf_dead_evict;
    assign perf_gear = HOME_PIPE_ON ? hp_perf_gear : hs_perf_gear;
    // home observation for testbench probes (est of whichever home is in use)
    wire [3:0] home_est;
    generate if (HOME_PIPE_ON) begin : g_home_est assign home_est = g_home_pipe.u_home_pipe.est; end
    else begin : g_home_est_s assign home_est = g_slice.u_slice.est; end endgenerate

    //==========================================================================
    // Local mesh port
    //==========================================================================
    assign l_in_valid[VR]            = ni_in_v_req;
    assign l_in_flit[VR*FW +: FW]    = ni_in_f_req;
    assign ni_in_r_req               = l_in_ready[VR];

    assign l_in_valid[VS]            = ni_in_v_rsp;
    assign l_in_flit[VS*FW +: FW]    = ni_in_f_rsp;
    assign ni_in_r_rsp               = l_in_ready[VS];

    assign ni_out_v_req              = l_out_valid[VR];
    assign ni_out_f_req              = l_out_flit[VR*FW +: FW];
    assign l_out_ready[VR]           = ni_out_r_req;

    assign ni_out_v_rsp              = l_out_valid[VS];
    assign ni_out_f_rsp              = l_out_flit[VS*FW +: FW];
    assign l_out_ready[VS]           = ni_out_r_rsp;

    wire _unused = &{1'b0, c_req_hint, 1'b0};

endmodule
