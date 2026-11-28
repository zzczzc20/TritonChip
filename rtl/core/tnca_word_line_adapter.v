// Position an eight-byte legacy request inside a 64-byte cache word. Addresses
// retain their original low bits for MMIO decoding. Tags own their offsets
// until a reply returns; the producer owns credit allocation as before.
`default_nettype none
module tnca_word_line_adapter #(
    parameter TAG_W=3,
    // R42 clk (CLKFIX[14]): 1 puts one register stage on the line-wide request (valid, address, byte enables, write data, store, atomic fields, tag, hint): the lane-mask
    // expansion of the LSU's queue head (an OR over the 16 lanes) and this word shift ended at the tile boundary in one cycle (census, 2.5 ns port delay: u_lsu slow
    // q_hhi/q_hlo -> l_in_flit, 7 levels, -1.07 ns). The stage takes a request whenever it is empty or its request is leaving (full rate); +1 cycle on every word-path request.
    parameter MEM_OREG=0
)(
    input wire clk,rst_n,
    input wire n_req_valid,
    output wire n_req_ready,
    input wire [63:0] n_req_addr,n_req_wdata,
    input wire n_req_we,n_req_amo,
    input wire [7:0] n_req_be,
    input wire [TAG_W-1:0] n_req_tag,
    input wire [1:0] n_req_hint,
    input wire [3:0] n_req_aop,
    input wire [63:0] n_req_cmp,
    output wire n_rsp_valid,
    output wire [TAG_W-1:0] n_rsp_tag,
    output wire [63:0] n_rsp_rdata,
    output wire w_req_valid,
    input wire w_req_ready,
    output wire [63:0] w_req_addr,w_req_be,
    output wire [511:0] w_req_wdata,
    output wire w_req_we,w_req_amo,
    output wire [TAG_W-1:0] w_req_tag,
    output wire [1:0] w_req_hint,
    output wire [3:0] w_req_aop,
    output wire [63:0] w_req_cmp,
    input wire w_rsp_valid,
    input wire [TAG_W-1:0] w_rsp_tag,
    input wire [511:0] w_rsp_rdata
);
    reg [2:0] word_offset[0:(1<<TAG_W)-1];
    reg [(1<<TAG_W)-1:0] active;
    wire take=n_req_valid && n_req_ready;
    wire [63:0]  s_be_in={56'd0,n_req_be}<<n_req_addr[5:0];
    wire [511:0] s_wdata_in={448'd0,n_req_wdata}<<(n_req_addr[5:0]*8);
    generate if (MEM_OREG != 0) begin : g_oreg
        // a two-entry stage (main + skid): the producer's ready is a register (`!s_v`), so the port's ready no longer reaches the LSU's queue pop, state and
        // length registers (first version with one entry and ready = !o_v || w_req_ready: u_lsu <- l_in_ready 1,300 endpoints at -0.76 ns in the port-delay screen)
        reg                   o_v, o_we, o_amo;
        reg [63:0]            o_addr, o_be, o_cmp;
        reg [511:0]           o_wdata;
        reg [TAG_W-1:0]       o_tag;
        reg [1:0]             o_hint;
        reg [3:0]             o_aop;
        reg                   s_v, s_we, s_amo;
        reg [63:0]            s_addr, s_be, s_cmp;
        reg [511:0]           s_wdata;
        reg [TAG_W-1:0]       s_tag;
        reg [1:0]             s_hint;
        reg [3:0]             s_aop;
        wire in_fire=n_req_valid && !s_v;
        always @(posedge clk) begin
            if(!rst_n) begin o_v<=1'b0; s_v<=1'b0; end
            else if(o_v && !w_req_ready) begin
                // the main entry waits: a new request goes behind it
                if(in_fire) s_v<=1'b1;
            end else begin
                // the main entry is empty or leaves now
                if(s_v) begin o_v<=1'b1; s_v<=1'b0; end
                else o_v<=in_fire;
            end
            if(!(o_v && !w_req_ready)) begin
                if(s_v) begin
                    o_addr<=s_addr; o_be<=s_be; o_wdata<=s_wdata; o_we<=s_we; o_amo<=s_amo; o_tag<=s_tag; o_hint<=s_hint; o_aop<=s_aop; o_cmp<=s_cmp;
                end else begin
                    o_addr<=n_req_addr; o_be<=s_be_in; o_wdata<=s_wdata_in; o_we<=n_req_we; o_amo<=n_req_amo; o_tag<=n_req_tag; o_hint<=n_req_hint; o_aop<=n_req_aop; o_cmp<=n_req_cmp;
                end
            end
            if(in_fire && o_v && !w_req_ready) begin
                s_addr<=n_req_addr; s_be<=s_be_in; s_wdata<=s_wdata_in; s_we<=n_req_we; s_amo<=n_req_amo; s_tag<=n_req_tag; s_hint<=n_req_hint; s_aop<=n_req_aop; s_cmp<=n_req_cmp;
            end
        end
        assign n_req_ready=!s_v;
        assign w_req_valid=o_v;
        assign w_req_addr=o_addr;
        assign w_req_be=o_be;
        assign w_req_wdata=o_wdata;
        assign w_req_we=o_we;
        assign w_req_amo=o_amo;
        assign w_req_tag=o_tag;
        assign w_req_hint=o_hint;
        assign w_req_aop=o_aop;
        assign w_req_cmp=o_cmp;
    end else begin : g_direct
        assign w_req_valid=n_req_valid;
        assign n_req_ready=w_req_ready;
        assign w_req_addr=n_req_addr;
        assign w_req_be=s_be_in;
        assign w_req_wdata=s_wdata_in;
        assign w_req_we=n_req_we;
        assign w_req_amo=n_req_amo;
        assign w_req_tag=n_req_tag;
        assign w_req_hint=n_req_hint;
        assign w_req_aop=n_req_aop;
        assign w_req_cmp=n_req_cmp;
    end endgenerate
    assign n_rsp_valid=w_rsp_valid;
    assign n_rsp_tag=w_rsp_tag;
    assign n_rsp_rdata=w_rsp_rdata>>(word_offset[w_rsp_tag]*64);
    always @(posedge clk) begin
        if(!rst_n) active<=0;
        else begin
            if(w_rsp_valid) active[w_rsp_tag]<=0;
            if(take) begin active[n_req_tag]<=1;word_offset[n_req_tag]<=n_req_addr[5:3];end
        end
    end
`ifndef SYNTHESIS
    always @(posedge clk) if(rst_n) begin
        if(take && n_req_addr[2:0]!=0) $fatal(1,"word adapter requires eight-byte aligned requests");
        if(take && active[n_req_tag] && !(w_rsp_valid && w_rsp_tag==n_req_tag)) $fatal(1,"word adapter tag reused");
        if(w_rsp_valid && !active[w_rsp_tag]) $fatal(1,"word adapter unowned response");
    end
`endif
endmodule
`default_nettype wire
