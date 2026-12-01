// R42 clk3t: synthesis-only fan-out screen of the root reset into the mesh (3 x 1, the three-core image's NoC: NOC_PAYLOAD_W 723, 2 virtual networks, depth 4,
// NOC_LINK_STAGES 2). The reset enters through ONE register (the root stand-in, `r_rst_n`), so `report_high_fanout_nets` / the sink count of that net's loads is what the
// image's `reset_sync` drives inside the mesh. Inputs are registered, outputs XOR-reduced. CLKFIX bit 11 selects the router copies (RST_LOC), CLKFIX2 bit 29 the links on them
// (RST_LINK), bit 30 the payload memories without reset (RSTD).
`default_nettype none
module ooc_mesh_c3 #(
    parameter CLKFIX = 0,
    parameter CLKFIX2 = 0,
    parameter NX = 3, parameter NY = 1, parameter XW = 2, parameter YW = 2,
    parameter PAYLOAD_W = 723, parameter NV = 2, parameter LS = 2
) (
    input  wire clk,
    input  wire i_rst_n,
    input  wire [NX*NY*NV-1:0] i_valid,
    input  wire [NX*NY*NV-1:0] i_ready,
    input  wire [NX*NY*NV*(XW+YW+PAYLOAD_W)-1:0] i_flit,    // every payload bit is its own input (independent bits cannot be merged by synthesis)
    output reg  [NX*NY*NV-1:0] o_ready,
    output reg  [NX*NY*NV-1:0] o_valid,
    output reg  [63:0] o_hash
);
    localparam FW = XW + YW + PAYLOAD_W;
    localparam N = NX * NY;
    (* dont_touch = "true" *) reg r_rst_n;
    always @(posedge clk) r_rst_n <= i_rst_n;
    reg [N*NV-1:0] r_valid, r_ready; reg [N*NV*FW-1:0] r_flit;
    always @(posedge clk) begin r_valid <= i_valid; r_ready <= i_ready; r_flit <= i_flit; end
    wire [N*NV-1:0] l_in_ready, l_out_valid;
    wire [N*NV*FW-1:0] l_in_flit = r_flit;
    wire [N*NV*FW-1:0] l_out_flit;
    tnca_mesh #(.NX(NX), .NY(NY), .XW(XW), .YW(YW), .PAYLOAD_W(PAYLOAD_W), .NV(NV), .DEPTH(4), .AW(2), .LINK_STAGES(LS),
                .RST_LOC((CLKFIX >> 11) & 1), .ROUTER_FAST(CLKFIX2[11]), .RST_LINK(CLKFIX2[29]), .RSTD(CLKFIX2[30])) u_mesh (
        .clk(clk), .rst_n(r_rst_n),
        .l_in_valid(r_valid), .l_in_ready(l_in_ready), .l_in_flit(l_in_flit),
        .l_out_valid(l_out_valid), .l_out_ready(r_ready), .l_out_flit(l_out_flit));
    // every output bit is observed (an XOR of all 64-bit chunks of every flit), so no payload bit of a queue or a router is trimmed as dead logic
    localparam CH = (FW + 63) / 64;
    integer j, c;
    reg [63:0] h;
    reg [CH*64-1:0] pf;
    always @(*) begin
        h = 64'd0;
        for (j = 0; j < N*NV; j = j + 1) begin
            pf = {{(CH*64-FW){1'b0}}, l_out_flit[j*FW +: FW]};
            for (c = 0; c < CH; c = c + 1) h = h ^ pf[c*64 +: 64];
        end
    end
    always @(posedge clk) begin o_ready <= l_in_ready; o_valid <= l_out_valid; o_hash <= h; end
endmodule
`default_nettype wire
