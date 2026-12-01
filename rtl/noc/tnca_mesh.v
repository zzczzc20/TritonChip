//==============================================================================
// tnca_mesh -- NX x NY mesh of tnca_router, with the local ports exposed
//
// Node index is y*NX + x. Port convention inside a router:
//   0 local, 1 north (+y), 2 east (+x), 3 south (-y), 4 west (-x)
//
// Edge ports are tied off with valid low and ready high, which is safe because
// XY routing never produces a hop off the array: a flit's X hops finish before
// any Y hop, and both coordinates are in range by construction.
//==============================================================================

// tnca_router_sel -- tnca_router (FAST = 0) or tnca_router_fast (FAST = 1) behind one module boundary, so the instance name in the mesh is
// the same for both (R42 clk2 bit 11 had put the router in generate blocks, which renamed it for every image, FAST = 0 included).
module tnca_router_sel #(
    parameter XW        = 2,
    parameter YW        = 2,
    parameter PAYLOAD_W = 144,
    parameter NV        = 2,
    parameter DEPTH     = 4,
    parameter AW        = 2,
    parameter X_HERE    = 0,
    parameter Y_HERE    = 0,
    parameter FAST      = 0
) (
    input  wire                        clk,
    input  wire                        rst_n,
    input  wire [5*NV-1:0]             in_valid,
    output wire [5*NV-1:0]             in_ready,
    input  wire [5*NV*(XW+YW+PAYLOAD_W)-1:0] in_flit,
    output wire [5*NV-1:0]             out_valid,
    input  wire [5*NV-1:0]             out_ready,
    output wire [5*NV*(XW+YW+PAYLOAD_W)-1:0] out_flit
);
    generate
        if (FAST != 0) begin : g_f
            tnca_router_fast #(
                .XW(XW), .YW(YW), .PAYLOAD_W(PAYLOAD_W), .NV(NV),
                .DEPTH(DEPTH), .AW(AW), .X_HERE(X_HERE), .Y_HERE(Y_HERE)
            ) u_core (
                .clk(clk), .rst_n(rst_n),
                .in_valid(in_valid), .in_ready(in_ready), .in_flit(in_flit),
                .out_valid(out_valid), .out_ready(out_ready), .out_flit(out_flit)
            );
        end else begin : g_b
            tnca_router #(
                .XW(XW), .YW(YW), .PAYLOAD_W(PAYLOAD_W), .NV(NV),
                .DEPTH(DEPTH), .AW(AW), .X_HERE(X_HERE), .Y_HERE(Y_HERE)
            ) u_core (
                .clk(clk), .rst_n(rst_n),
                .in_valid(in_valid), .in_ready(in_ready), .in_flit(in_flit),
                .out_valid(out_valid), .out_ready(out_ready), .out_flit(out_flit)
            );
        end
    endgenerate
endmodule

module tnca_mesh #(
    parameter NX        = 2,
    parameter NY        = 2,
    parameter XW        = 2,
    parameter YW        = 2,
    parameter PAYLOAD_W = 144,
    parameter NV        = 2,
    parameter DEPTH     = 4,
    parameter AW        = 2,
    parameter LINK_STAGES = 0,
    parameter RST_LOC = 0,        // R42 clk (RSTTREE): 1 = one registered reset copy per router (the elastic links keep the root reset)
    parameter ROUTER_FAST = 0,    // R42 clk2 (CLKFIX2 bit 11): tnca_router_fast, same cycles
    parameter RST_LINK = 0,       // R42 clk3t (CLKFIX2 bit 29): the elastic links hang off a registered copy of the reset per node, not the root (3,818 loads of the root reset in link 1c)
    parameter RSTD = 0            // R42 clk3t (CLKFIX2 bit 30): the links' payload memories ignore the reset
) (
    input  wire                                  clk,
    input  wire                                  rst_n,

    // local ports, flattened as (node*NV + vn)
    input  wire [NX*NY*NV-1:0]                   l_in_valid,
    output wire [NX*NY*NV-1:0]                   l_in_ready,
    input  wire [NX*NY*NV*(XW+YW+PAYLOAD_W)-1:0] l_in_flit,

    output wire [NX*NY*NV-1:0]                   l_out_valid,
    input  wire [NX*NY*NV-1:0]                   l_out_ready,
    output wire [NX*NY*NV*(XW+YW+PAYLOAD_W)-1:0] l_out_flit
);

    localparam FW = XW + YW + PAYLOAD_W;
    localparam N  = NX * NY;
    localparam NC = 5 * NV;

    localparam P_LOCAL = 0, P_NORTH = 1, P_EAST = 2, P_SOUTH = 3, P_WEST = 4;

    // per-router bundles
    wire [N*NC-1:0]     r_in_valid,  r_in_ready;
    wire [N*NC*FW-1:0]  r_in_flit;
    wire [N*NC-1:0]     r_out_valid, r_out_ready;
    wire [N*NC*FW-1:0]  r_out_flit;

    genvar x, y, v;

    generate
        for (y = 0; y < NY; y = y + 1) begin : g_y
            for (x = 0; x < NX; x = x + 1) begin : g_x
                localparam integer NODE = y*NX + x;

                // R42 clk3t RST_LINK (CLKFIX2 bit 29): the links of this node's output ports take a registered copy of the root reset of their own (one register deep, like the router's), `max_fanout` so
                // synthesis may replicate it; the router's dont_touch copy keeps only the router's loads
                wire rst_l_n;
                if (RST_LINK != 0) begin : g_rk
                    (* max_fanout = 300 *) reg ql;
                    always @(posedge clk) ql <= rst_n;
                    assign rst_l_n = ql;
                end else begin : g_rk0
                    assign rst_l_n = rst_n;
                end

                wire rst_r_n;
                if (RST_LOC != 0) begin : g_rl
                    (* dont_touch = "true" *) reg q;
                    always @(posedge clk) q <= rst_n;
                    assign rst_r_n = q;
                end else begin : g_rl0
                    assign rst_r_n = rst_n;
                end

                // The router instance keeps the name u_r directly under g_x[]: flow/fpga/place_r40_multicore.tcl
                // finds it as u_system/u_mesh/g_y[].g_x[].u_r, so the ROUTER_FAST choice sits inside tnca_router_sel
                // (a generate block around the instance would rename it to g_rb.u_r / g_rf.u_r and the placement
                // hook would refuse the image).
                tnca_router_sel #(
                    .XW(XW), .YW(YW), .PAYLOAD_W(PAYLOAD_W), .NV(NV),
                    .DEPTH(DEPTH), .AW(AW), .X_HERE(x), .Y_HERE(y), .FAST(ROUTER_FAST)
                ) u_r (
                    .clk(clk), .rst_n(rst_r_n),
                    .in_valid (r_in_valid [NODE*NC +: NC]),
                    .in_ready (r_in_ready [NODE*NC +: NC]),
                    .in_flit  (r_in_flit  [NODE*NC*FW +: NC*FW]),
                    .out_valid(r_out_valid[NODE*NC +: NC]),
                    .out_ready(r_out_ready[NODE*NC +: NC]),
                    .out_flit (r_out_flit [NODE*NC*FW +: NC*FW])
                );

                for (v = 0; v < NV; v = v + 1) begin : g_v
                    localparam integer LC = NODE*NC + P_LOCAL*NV + v;
                    localparam integer NC_ = NODE*NC + P_NORTH*NV + v;
                    localparam integer EC = NODE*NC + P_EAST*NV + v;
                    localparam integer SC = NODE*NC + P_SOUTH*NV + v;
                    localparam integer WC = NODE*NC + P_WEST*NV + v;

                    // ---- local ------------------------------------------
                    assign r_in_valid[LC] = l_in_valid[NODE*NV + v];
                    assign r_in_flit[LC*FW +: FW] = l_in_flit[(NODE*NV+v)*FW +: FW];
                    assign l_in_ready[NODE*NV + v] = r_in_ready[LC];

                    assign l_out_valid[NODE*NV + v] = r_out_valid[LC];
                    assign l_out_flit[(NODE*NV+v)*FW +: FW] = r_out_flit[LC*FW +: FW];
                    assign r_out_ready[LC] = l_out_ready[NODE*NV + v];

                    // ---- east / west --------------------------------------
                    if (x + 1 < NX) begin : g_e
                        localparam integer PEER = y*NX + (x+1);
                        localparam integer PW_ = PEER*NC + P_WEST*NV + v;
                        tnca_elastic_link #(.W(FW),.STAGES(LINK_STAGES),.RSTD(RSTD)) link(
                            .clk(clk),.rst_n(rst_l_n),
                            .in_valid(r_out_valid[EC]),.in_ready(r_out_ready[EC]),.in_data(r_out_flit[EC*FW+:FW]),
                            .out_valid(r_in_valid[PW_]),.out_ready(r_in_ready[PW_]),.out_data(r_in_flit[PW_*FW+:FW]),.empty());
                    end else begin : g_e_edge
                        assign r_in_valid[EC]         = 1'b0;   // R42 clk2: explicit tie-off of the unused port (was undriven)
                        assign r_in_flit[EC*FW +: FW] = {FW{1'b0}};
                        assign r_out_ready[EC] = 1'b1;
                    end

                    if (x == 0) begin : g_w_edge
                        assign r_in_valid[WC]         = 1'b0;
                        assign r_in_flit[WC*FW +: FW] = {FW{1'b0}};
                        assign r_out_ready[WC]        = 1'b1;
                    end else begin : g_w
                        localparam integer PEER = y*NX + (x-1);
                        localparam integer PE_ = PEER*NC + P_EAST*NV + v;
                        tnca_elastic_link #(.W(FW),.STAGES(LINK_STAGES),.RSTD(RSTD)) link(
                            .clk(clk),.rst_n(rst_l_n),
                            .in_valid(r_out_valid[WC]),.in_ready(r_out_ready[WC]),.in_data(r_out_flit[WC*FW+:FW]),
                            .out_valid(r_in_valid[PE_]),.out_ready(r_in_ready[PE_]),.out_data(r_in_flit[PE_*FW+:FW]),.empty());
                    end

                    // ---- north / south ------------------------------------
                    if (y + 1 < NY) begin : g_n
                        localparam integer PEER = (y+1)*NX + x;
                        localparam integer PS_ = PEER*NC + P_SOUTH*NV + v;
                        tnca_elastic_link #(.W(FW),.STAGES(LINK_STAGES),.RSTD(RSTD)) link(
                            .clk(clk),.rst_n(rst_l_n),
                            .in_valid(r_out_valid[NC_]),.in_ready(r_out_ready[NC_]),.in_data(r_out_flit[NC_*FW+:FW]),
                            .out_valid(r_in_valid[PS_]),.out_ready(r_in_ready[PS_]),.out_data(r_in_flit[PS_*FW+:FW]),.empty());
                    end else begin : g_n_edge
                        assign r_in_valid[NC_]         = 1'b0;
                        assign r_in_flit[NC_*FW +: FW] = {FW{1'b0}};
                        assign r_out_ready[NC_] = 1'b1;
                    end

                    if (y == 0) begin : g_s_edge
                        assign r_in_valid[SC]         = 1'b0;
                        assign r_in_flit[SC*FW +: FW] = {FW{1'b0}};
                        assign r_out_ready[SC]        = 1'b1;
                    end else begin : g_s
                        localparam integer PEER = (y-1)*NX + x;
                        localparam integer PN_ = PEER*NC + P_NORTH*NV + v;
                        tnca_elastic_link #(.W(FW),.STAGES(LINK_STAGES),.RSTD(RSTD)) link(
                            .clk(clk),.rst_n(rst_l_n),
                            .in_valid(r_out_valid[SC]),.in_ready(r_out_ready[SC]),.in_data(r_out_flit[SC*FW+:FW]),
                            .out_valid(r_in_valid[PN_]),.out_ready(r_in_ready[PN_]),.out_data(r_in_flit[PN_*FW+:FW]),.empty());
                    end
                end
            end
        end
    endgenerate

endmodule
