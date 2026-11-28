//==============================================================================
// tnca_lsu_pair -- two load/store units behind one request port, so an access
// can start while the one ahead of it waits for memory (R39-08, LSU_INFLIGHT=2)
//
// tnca_lsu keeps one instruction in flight: it plans and issues the beats of an
// access, then waits for every response, then completes, and only then takes
// the next. On the board the wait is most of a scalar load and half of a
// vector one. Here a second unit takes the next access as soon as the first
// has issued all its beats, so the second's beats go out while the first's
// responses come back.
//
// ORDERING
// --------
// The second unit is accepted only once the first has ISSUED its last beat,
// so every request of the earlier access reaches the port before any of the
// later one. The memories behind this core perform requests in the order
// they arrive and reorder only the responses (tnca_fpga_mem's single data
// port; tnca_mem_model applies a request when it accepts it, then delays or
// shuffles the reply) -- so a load or store accepted while the other unit
// drains a load or a store sees, and leaves, memory exactly as program order
// would. An atomic waits for both units to be idle, as it always has, and so
// does anything behind one; `fence` (which waits for req_ready) still means
// every access is complete. req_ready keeps that meaning: both units idle.
// req_ready_load is the weaker one the core uses for any other access. (A
// memory that performed two requests out of order -- different NUCA slices
// -- would need address checks here; no profile with this switch has one.)
//
// Only one unit issues beats at a time (the second is accepted only once the
// first has issued its last), so the memory port is the issuing unit's. The
// unit's beat tag gets the unit number as its top bit, and a response goes
// back by it. Two completions waiting together leave oldest first.
//
// REQ_REG (default 1, R41 F10) gives each unit a registered request boundary
// (tnca_lsu): the port's valid is a queue register and issue spends a local
// credit. "Issued its last beat" then means "its queue is empty", which a
// unit reaches before it reports draining, so the rules above are unchanged.
//==============================================================================
`include "tnca_defs.vh"
`default_nettype none

module tnca_lsu_pair #(
    parameter VLEN      = 16,
    parameter ELEN      = 32,
    parameter RCTX_W    = 1,
    parameter MEM_DW    = 64,
    parameter MEM_BYTES = 8,
    parameter MEM_SHIFT = 3,
    parameter NUM_BEATS = 8,          // outstanding beats per unit
    parameter BEAT_W    = 4,          // the port's tag width: unit bit + beat tag
    parameter REQ_REG   = 1,          // registered request boundary per unit
    // R41 G4: 1 builds only unit 0 (the hybrid LSU's slow path with
    // LSU_INFLIGHT 1, where the line path supplies the memory parallelism);
    // the port, tags and ordering are those of a pair whose second unit is
    // never idle-and-takeable.
    parameter UNITS     = 2,
    parameter FREE_LOAD = 0,          // R42 clk: tnca_lsu FREE_LOAD of each unit
    // R42 clk (CLKFIX[14]): 1 puts one register stage on the memory request port (valid, address, store, byte enables, write data, tag, hint, atomic fields):
    // the units' byte-enable / write-data expansion (an OR over the 16 lanes behind the queue head) and the port mux ended at the tile boundary in one cycle
    // (census, 2.5 ns port delay: u_lsu slow q_hhi/q_hlo -> l_in_flit, 7 levels, -1.07 ns). The stage takes a request whenever it is empty or its request is
    // leaving (full rate); the unit sees "the port took it" when the stage did. +1 cycle on every word-path memory request, nothing else.
    parameter MEM_OREG  = 0
) (
    input  wire                     clk,
    input  wire                     rst_n,

    output wire                     req_ready,       // both idle: anything
    output wire                     req_ready_load,  // a plain load now
    input  wire                     req_valid,
    input  wire                     req_store,
    input  wire                     req_vector,
    input  wire                     req_indexed,
    input  wire [2:0]               req_size,
    input  wire                     req_signed,
    input  wire [1:0]               req_hint,
    input  wire [63:0]              req_base,
    input  wire [63:0]              req_offset,
    input  wire [VLEN*ELEN-1:0]     req_index,
    input  wire [63:0]              req_sdata,
    input  wire                     req_amo,
    input  wire [`TNCA_AOP_W-1:0]   req_aop,
    input  wire [63:0]              req_cmp,
    input  wire [VLEN*ELEN-1:0]     req_vdata,
    input  wire [VLEN-1:0]          req_mask,
    input  wire [RCTX_W-1:0]        req_rctx,
    input  wire [2:0]               req_dst_class,
    input  wire [7:0]               req_dst_idx,

    output wire                     cpl_valid,
    input  wire                     cpl_ack,
    output wire [RCTX_W-1:0]        cpl_rctx,
    output wire [2:0]               cpl_dst_class,
    output wire [7:0]               cpl_dst_idx,
    output wire [63:0]              cpl_sdata,
    output wire [VLEN*ELEN-1:0]     cpl_vdata,
    output wire [VLEN-1:0]          cpl_lane_en,

    output wire                     mem_req_valid,
    input  wire                     mem_req_ready,
    output wire [63:0]              mem_req_addr,
    output wire                     mem_req_we,
    output wire [MEM_BYTES-1:0]     mem_req_be,
    output wire [MEM_DW-1:0]        mem_req_wdata,
    output wire [BEAT_W-1:0]        mem_req_tag,
    output wire [1:0]               mem_req_hint,
    output wire                     mem_req_amo,
    output wire [`TNCA_AOP_W-1:0]   mem_req_aop,
    output wire [63:0]              mem_req_cmp,

    input  wire                     mem_rsp_valid,
    input  wire [BEAT_W-1:0]        mem_rsp_tag,
    input  wire [MEM_DW-1:0]        mem_rsp_rdata
);
    localparam UB = BEAT_W - 1;       // a unit's own tag width

    wire [1:0] u_ready, u_drain, u_atomic, u_cplv, u_mvalid, u_take, u_ack;
    wire [RCTX_W-1:0]    u_cpl_rctx  [0:1];
    wire [2:0]           u_cpl_dstc  [0:1];
    wire [7:0]           u_cpl_dsti  [0:1];
    wire [63:0]          u_cpl_sdata [0:1];
    wire [VLEN*ELEN-1:0] u_cpl_vdata [0:1];
    wire [VLEN-1:0]      u_cpl_lane  [0:1];
    wire [63:0]          u_addr  [0:1];
    wire [1:0]           u_we, u_amo;
    wire [MEM_BYTES-1:0] u_be    [0:1];
    wire [MEM_DW-1:0]    u_wdata [0:1];
    wire [UB-1:0]        u_tag   [0:1];
    wire [1:0]           u_hint  [0:1];
    wire [`TNCA_AOP_W-1:0] u_aop [0:1];
    wire [63:0]          u_cmp   [0:1];

    // An idle unit with the other one draining anything but an atomic takes
    // anything but an atomic.
    assign req_ready      = &u_ready;
    assign req_ready_load = (UNITS < 2) ? u_ready[0] :
                            (&u_ready)
                          | (u_ready[0] & u_drain[1] & ~u_atomic[1])
                          | (u_ready[1] & u_drain[0] & ~u_atomic[0]);
    assign u_take[0] = req_valid && u_ready[0];
    assign u_take[1] = req_valid && !u_ready[0] && u_ready[1];

    // Which unit holds the older access, for the completion order.
    reg old;
    always @(posedge clk) begin
        if (!rst_n)
            old <= 1'b0;
        else if (u_take[0] && u_ready[1])
            old <= 1'b0;                       // the only one in flight
        else if (u_take[1] && u_ready[0])
            old <= 1'b1;
        else if (u_ack[old])
            old <= ~old;                       // the older completed
    end

    wire pick = u_cplv[old] ? old : ~old;
    assign cpl_valid     = |u_cplv;
    assign u_ack[0]      = cpl_ack && (pick == 1'b0) && u_cplv[0];
    assign u_ack[1]      = cpl_ack && (pick == 1'b1) && u_cplv[1];
    assign cpl_rctx      = u_cpl_rctx[pick];
    assign cpl_dst_class = u_cpl_dstc[pick];
    assign cpl_dst_idx   = u_cpl_dsti[pick];
    assign cpl_sdata     = u_cpl_sdata[pick];
    assign cpl_vdata     = u_cpl_vdata[pick];
    assign cpl_lane_en   = u_cpl_lane[pick];

    // One unit issues at a time; the port is its.
    wire mu = u_mvalid[1];
    wire o_take;                       // the stage (MEM_OREG) or the port takes the issuing unit's request
    generate if (MEM_OREG != 0) begin : g_oreg
        reg                   o_v;
        reg [63:0]            o_addr;
        reg                   o_we, o_amo;
        reg [MEM_BYTES-1:0]   o_be;
        reg [MEM_DW-1:0]      o_wdata;
        reg [BEAT_W-1:0]      o_tag;
        reg [1:0]             o_hint;
        reg [`TNCA_AOP_W-1:0] o_aop;
        reg [63:0]            o_cmp;
        assign o_take = !o_v || mem_req_ready;
        always @(posedge clk) begin
            if (!rst_n) o_v <= 1'b0;
            else if (o_take) o_v <= |u_mvalid;
            if (o_take) begin
                o_addr <= u_addr[mu]; o_we <= u_we[mu]; o_be <= u_be[mu]; o_wdata <= u_wdata[mu];
                o_tag <= {mu, u_tag[mu]}; o_hint <= u_hint[mu]; o_amo <= u_amo[mu]; o_aop <= u_aop[mu]; o_cmp <= u_cmp[mu];
            end
        end
        assign mem_req_valid = o_v;
        assign mem_req_addr  = o_addr;
        assign mem_req_we    = o_we;
        assign mem_req_be    = o_be;
        assign mem_req_wdata = o_wdata;
        assign mem_req_tag   = o_tag;
        assign mem_req_hint  = o_hint;
        assign mem_req_amo   = o_amo;
        assign mem_req_aop   = o_aop;
        assign mem_req_cmp   = o_cmp;
    end else begin : g_direct
        assign o_take = mem_req_ready;
        assign mem_req_valid = |u_mvalid;
        assign mem_req_addr  = u_addr[mu];
        assign mem_req_we    = u_we[mu];
        assign mem_req_be    = u_be[mu];
        assign mem_req_wdata = u_wdata[mu];
        assign mem_req_tag   = {mu, u_tag[mu]};
        assign mem_req_hint  = u_hint[mu];
        assign mem_req_amo   = u_amo[mu];
        assign mem_req_aop   = u_aop[mu];
        assign mem_req_cmp   = u_cmp[mu];
    end endgenerate

    genvar g;
    generate
        if (UNITS < 2) begin : g_one
            assign u_ready[1] = 1'b1; assign u_drain[1] = 1'b0; assign u_atomic[1] = 1'b0;
            assign u_cplv[1] = 1'b0; assign u_mvalid[1] = 1'b0;
            assign u_cpl_rctx[1] = {RCTX_W{1'b0}}; assign u_cpl_dstc[1] = 3'd0; assign u_cpl_dsti[1] = 8'd0;
            assign u_cpl_sdata[1] = 64'd0; assign u_cpl_vdata[1] = {VLEN*ELEN{1'b0}}; assign u_cpl_lane[1] = {VLEN{1'b0}};
            assign u_addr[1] = 64'd0; assign u_we[1] = 1'b0; assign u_amo[1] = 1'b0; assign u_be[1] = {MEM_BYTES{1'b0}};
            assign u_wdata[1] = {MEM_DW{1'b0}}; assign u_tag[1] = {UB{1'b0}}; assign u_hint[1] = 2'd0;
            assign u_aop[1] = {`TNCA_AOP_W{1'b0}}; assign u_cmp[1] = 64'd0;
        end
        for (g = 0; g < UNITS; g = g + 1) begin : g_unit
            tnca_lsu #(
                .VLEN(VLEN), .ELEN(ELEN), .RCTX_W(RCTX_W),
                .MEM_DW(MEM_DW), .MEM_BYTES(MEM_BYTES), .MEM_SHIFT(MEM_SHIFT),
                .NUM_BEATS(NUM_BEATS), .BEAT_W(UB), .REQ_REG(REQ_REG), .FREE_LOAD(FREE_LOAD)
            ) u (
                .clk(clk), .rst_n(rst_n),
                .req_ready(u_ready[g]), .req_valid(u_take[g]),
                .req_store(req_store), .req_vector(req_vector),
                .req_indexed(req_indexed), .req_size(req_size),
                .req_signed(req_signed), .req_hint(req_hint),
                .req_base(req_base), .req_offset(req_offset),
                .req_index(req_index), .req_sdata(req_sdata),
                .req_amo(req_amo), .req_aop(req_aop), .req_cmp(req_cmp),
                .req_vdata(req_vdata), .req_mask(req_mask),
                .req_rctx(req_rctx), .req_dst_class(req_dst_class),
                .req_dst_idx(req_dst_idx),
                .cpl_valid(u_cplv[g]), .cpl_ack(u_ack[g]),
                .cpl_rctx(u_cpl_rctx[g]), .cpl_dst_class(u_cpl_dstc[g]),
                .cpl_dst_idx(u_cpl_dsti[g]), .cpl_sdata(u_cpl_sdata[g]),
                .cpl_vdata(u_cpl_vdata[g]), .cpl_lane_en(u_cpl_lane[g]),
                .o_draining(u_drain[g]), .o_amo(u_atomic[g]),
                .mem_req_valid(u_mvalid[g]),
                .mem_req_ready(o_take && (mu == g)),
                .mem_req_addr(u_addr[g]), .mem_req_we(u_we[g]),
                .mem_req_be(u_be[g]), .mem_req_wdata(u_wdata[g]),
                .mem_req_tag(u_tag[g]), .mem_req_hint(u_hint[g]),
                .mem_req_amo(u_amo[g]), .mem_req_aop(u_aop[g]),
                .mem_req_cmp(u_cmp[g]),
                .mem_rsp_valid(mem_rsp_valid && (mem_rsp_tag[UB] == g)),
                .mem_rsp_tag(mem_rsp_tag[UB-1:0]),
                .mem_rsp_rdata(mem_rsp_rdata)
            );
        end
    endgenerate

`ifndef SYNTHESIS
    // synthesis translate_off
    always @(posedge clk)
        if (rst_n && (&u_mvalid))
            $display("FAIL tnca_lsu_pair assert @%0t: both units issuing at once", $time);
    // synthesis translate_on
`endif

endmodule

`default_nettype wire
