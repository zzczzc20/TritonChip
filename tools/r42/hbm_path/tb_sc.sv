// The linked SmartConnect of one memory outlet alone (the link's netlist of interconnect1_12: 512-bit AXI4 at the
// kernel clock in, 256-bit AXI3 at the HBM clock out), in front of a responder that takes every address at once
// and answers in order after +D cycles of the HBM clock. What it shows is the SmartConnect's own share of the
// memory path: how often it takes a read at the kernel side, and its round trip. rdgen is tb_hmss.sv's.
// DUT: another SmartConnect of the same ports (scgen.tcl), default the linked one.
`timescale 1ps/1ps
module tb_sc;
 reg aclk=0,hclk=0;
 always #5000 aclk=~aclk;             // 100 MHz, the kernel clock
 always #1111 hclk=~hclk;             // 450 MHz, the HBM AXI clock
 reg rst_n=0;initial #400000 rst_n=1;
 reg go=0;
 wire arvalid,arready,rvalid,rlast,rready;wire [63:0] araddr;wire [4:0] arid,rid;wire [1:0] rresp;wire [511:0] rdata;
 wire done;
 rdgen #(.P(0)) gen(.clk(aclk),.go(go),.arvalid(arvalid),.arready(arready),.araddr(araddr),.arid(arid),
  .rvalid(rvalid),.rlast(rlast),.rid(rid),.rresp(rresp),.rready(rready),.done(done));
 wire m_arvalid,m_rready;wire [32:0] m_araddr;wire [3:0] m_arlen;
 reg m_rvalid=0,m_rlast=0;reg [255:0] m_rdata=0;
 integer D=40,STALL=0;
 initial begin void'($value$plusargs("D=%d",D));void'($value$plusargs("STALL=%d",STALL));end
 // responder: a queue of (beats, due cycle), answered in order
 integer q_beats[0:1023],q_due[0:1023],head=0,tail=0,hcycle=0,beat=0,m_reads=0,first_ar=-1,last_ar=0;
 wire m_arready=1;
 always @(posedge hclk)begin
  hcycle<=hcycle+1;
  if(m_arvalid && m_arready)begin
   q_beats[tail%1024]=m_arlen+1;q_due[tail%1024]=hcycle+D;tail=tail+1;m_reads=m_reads+1;
   if(first_ar<0)first_ar=hcycle;last_ar=hcycle;
  end
  if(m_rvalid && m_rready)begin
   if(m_rlast)begin head=head+1;beat=0;end else beat=beat+1;
  end
  if(!m_rvalid || m_rready)begin
   if(head<tail && q_due[head%1024]<=hcycle)begin
    m_rvalid<=1;m_rlast<=(beat==q_beats[head%1024]-1);m_rdata<={8{hcycle}};
   end else m_rvalid<=0;
  end
 end
`ifndef DUT
`define DUT bd_85ad_interconnect1_12_0
`endif
 `DUT dut(.aclk(aclk),.aclk1(hclk),.aresetn(rst_n),
  .S00_AXI_awid('0),.S00_AXI_awaddr('0),.S00_AXI_awlen('0),.S00_AXI_awsize('0),.S00_AXI_awburst('0),.S00_AXI_awlock('0),
  .S00_AXI_awcache('0),.S00_AXI_awprot('0),.S00_AXI_awqos('0),.S00_AXI_awvalid(1'b0),.S00_AXI_wdata('0),.S00_AXI_wstrb('0),
  .S00_AXI_wlast(1'b0),.S00_AXI_wvalid(1'b0),.S00_AXI_bready(1'b1),
  .S00_AXI_arid(arid),.S00_AXI_araddr(araddr),.S00_AXI_arlen(8'd0),.S00_AXI_arsize(3'd6),.S00_AXI_arburst(2'd1),
  .S00_AXI_arlock(1'b0),.S00_AXI_arcache(4'd3),.S00_AXI_arprot(3'd0),.S00_AXI_arqos(4'd0),.S00_AXI_arvalid(arvalid),
  .S00_AXI_arready(arready),.S00_AXI_rid(rid),.S00_AXI_rdata(rdata),.S00_AXI_rresp(rresp),.S00_AXI_rlast(rlast),
  .S00_AXI_rvalid(rvalid),.S00_AXI_rready(rready),
  .M00_AXI_awready(1'b1),.M00_AXI_wready(1'b1),.M00_AXI_bresp(2'b0),.M00_AXI_bvalid(1'b0),
  .M00_AXI_araddr(m_araddr),.M00_AXI_arlen(m_arlen),.M00_AXI_arvalid(m_arvalid),.M00_AXI_arready(m_arready),
  .M00_AXI_rdata(m_rdata),.M00_AXI_rresp(2'b0),.M00_AXI_rlast(m_rlast),.M00_AXI_rvalid(m_rvalid),.M00_AXI_rready(m_rready));
 initial begin
  wait(rst_n);repeat(400)@(posedge aclk);go=1;
  fork
   begin wait(done);repeat(20)@(posedge aclk);
    $display("SC D %0d: HBM-side reads %0d, beats a read %0d, one every %f HBM cycles",D,m_reads,q_beats[0],1.0*(last_ar-first_ar)/(m_reads-1));
    $finish;end
   begin #2000000000;$display("TIMEOUT");$finish;end
  join
 end
endmodule
