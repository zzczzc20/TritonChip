// Two-entry elastic request FIFOs cut both payload and ready paths at every
// stage. Responses are one line/cycle with no backpressure, as at the home.
// Platform placement assigns these stages to physical boundaries; this module
// carries no SLR assumptions. idle includes buffered requests and replies.
`default_nettype none
module tnca_line_link #(
 parameter SRC_W=2,TAG_W=3,STAGES=2,
 parameter RSTD=0   // R42 clk3t (CLKFIX2 bit 30): the request queues' payload memories and the reply data registers are not reset (only the valid flags and pointers are); a reply datum is read only with its valid
)(
 input wire clk,rst_n,
 input wire s_req_valid,output wire s_req_ready,input wire [63:0] s_req_addr,
 input wire s_req_we,input wire [511:0] s_req_wdata,
 input wire [SRC_W-1:0] s_req_src,input wire [TAG_W-1:0] s_req_tag,
 output wire s_rsp_valid,output wire [511:0] s_rsp_rdata,
 output wire [SRC_W-1:0] s_rsp_src,output wire [TAG_W-1:0] s_rsp_tag,
 output wire m_req_valid,input wire m_req_ready,output wire [63:0] m_req_addr,
 output wire m_req_we,output wire [511:0] m_req_wdata,
 output wire [SRC_W-1:0] m_req_src,output wire [TAG_W-1:0] m_req_tag,
 input wire m_rsp_valid,input wire [511:0] m_rsp_rdata,
 input wire [SRC_W-1:0] m_rsp_src,input wire [TAG_W-1:0] m_rsp_tag,
 output wire idle
);
 localparam QW=64+1+512+SRC_W+TAG_W,RW=512+SRC_W+TAG_W;
 wire [STAGES:0] valid,ready,reply_valid;
 wire [(STAGES+1)*QW-1:0] payload;
 wire [(STAGES+1)*RW-1:0] reply;
 wire [STAGES:0] occupied;
 assign valid[0]=s_req_valid;assign s_req_ready=ready[0];
 assign payload[0+:QW]={s_req_addr,s_req_we,s_req_wdata,s_req_src,s_req_tag};
 assign m_req_valid=valid[STAGES];assign ready[STAGES]=m_req_ready;
 assign {m_req_addr,m_req_we,m_req_wdata,m_req_src,m_req_tag}=payload[STAGES*QW+:QW];
 assign reply_valid[STAGES]=m_rsp_valid;
 assign reply[STAGES*RW+:RW]={m_rsp_rdata,m_rsp_src,m_rsp_tag};
 assign s_rsp_valid=reply_valid[0];assign {s_rsp_rdata,s_rsp_src,s_rsp_tag}=reply[0+:RW];
 assign occupied[STAGES]=m_rsp_valid;assign idle=!(|occupied);
 generate for(genvar s=0;s<STAGES;s=s+1)begin:g_stage
  wire [1:0] count;
  tnca_fifo #(.W(QW),.DEPTH(2),.AW(1),.RSTD(RSTD)) request(
   .clk(clk),.rst_n(rst_n),.in_valid(valid[s]),.in_ready(ready[s]),.in_data(payload[s*QW+:QW]),
   .out_valid(valid[s+1]),.out_ready(ready[s+1]),.out_data(payload[(s+1)*QW+:QW]),.count(count));
  reg rv;reg [RW-1:0] rd;
  // The registers stay directly in g_stage[]: flow/fpga/place_r40_multicore.tcl finds them as <link>/g_stage[n].rd_reg* / .rv_reg* (a generate block around them renamed them to g_stage[n].g_rstd.rd_reg
  // and the placement hook refused the image, found by tools/r42/joint2/hook_dryrun.tcl on the synthesized kernel), so RSTD is a constant condition inside one always block.
  if(RSTD!=0)begin:g_ri
   initial rd={RW{1'b0}};   // R42 clk3t RSTDATA: zero at configuration, as the reset left it
  end
  always @(posedge clk)begin
   if(!rst_n)rv<=0;else rv<=reply_valid[s+1];
   if(RSTD!=0)begin
    if(reply_valid[s+1])rd<=reply[(s+1)*RW+:RW];   // R42 clk3t (CLKFIX2 bit 30): the datum register follows its valid only (no reset: 522 reset / enable loads a stage)
   end else begin
    if(!rst_n)rd<=0;else if(reply_valid[s+1])rd<=reply[(s+1)*RW+:RW];
   end
  end
  assign reply_valid[s]=rv;assign reply[s*RW+:RW]=rd;
  assign occupied[s]=(|count) || rv;
 end endgenerate
 generate if(STAGES<0)begin:g_bad_stages
  tnca_invalid_line_link_stage_count invalid_configuration();
 end endgenerate
endmodule
`default_nettype wire
