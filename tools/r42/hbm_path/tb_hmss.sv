// Read traffic of the three memory outlets into the linked HBM subsystem (SmartConnect, register slice, HBM core
// with its switch: the link's own netlists and the HBM secure model). One full-line read a transaction, as
// tnca_line_axi issues them (512 bits, one beat, 32 IDs), addresses striped as tnca_line_axi stripes them.
//   +MODE=0  every outlet its own sequential run, a line every third line (the own-outlet layout)
//   +MODE=1  every outlet on one pseudo-channel throughout
//   +MODE=2  three sequential runs in different regions, interleaved at every outlet in runs of +RUN lines
//   +W= reads in flight an outlet   +N= lines an outlet   +MASK= active outlets (bit p)   +ONEID=1 one ID
`timescale 1ps/1ps
module rdgen #(parameter P=0)(
 input wire clk,go,
 output reg arvalid,input wire arready,output reg [63:0] araddr,output reg [4:0] arid,
 input wire rvalid,rlast,input wire [4:0] rid,input wire [1:0] rresp,output wire rready,
 output reg done);
 integer MODE=0,W=32,N=2000,RUN=4,ONEID=0,MASK=7;
 initial begin
  void'($value$plusargs("MODE=%d",MODE));void'($value$plusargs("W=%d",W));void'($value$plusargs("N=%d",N));
  void'($value$plusargs("RUN=%d",RUN));void'($value$plusargs("ONEID=%d",ONEID));void'($value$plusargs("MASK=%d",MASK));
 end
 assign rready=1;
 integer asked=0,answered=0,cycle=0,first=-1,last=0,latmin=1<<30,latmax=0,order_breaks=0,errors=0;
 longint latsum=0;
 integer asked_at[0:31],seq_of[0:31];reg [31:0] busy=0;
 integer next_seq=0,i,free;
 function [63:0] address(input integer n);
  longint line,off,s,j;
  begin
   case(MODE)
    1: off=(((P*5+3)+32*(n>>6))<<12)|((n&63)<<6);
    2: begin s=(n/RUN)%3;j=(n/(3*RUN))*RUN+n%RUN;line=s*100000+P+3*j;off=line<<6;end
    default: begin line=P*8194+3*n;off=line<<6;end
   endcase
   address={31'd0,off[16:12],off[32:17],off[11:0]};
  end
 endfunction
 initial begin arvalid=0;done=0;araddr=0;arid=0;end
 always @(posedge clk)begin
  cycle<=cycle+1;
  if(rvalid)begin
   if(!busy[rid])errors=errors+1;
   if(rresp!=0)errors=errors+1;
   if(rlast)begin
    if(seq_of[rid]!=next_seq)order_breaks=order_breaks+1;
    next_seq=next_seq+1;
    i=cycle-asked_at[rid];latsum=latsum+i;if(i<latmin)latmin=i;if(i>latmax)latmax=i;
    busy[rid]=0;answered=answered+1;last=cycle;
   end
  end
  if(arvalid && arready)begin
   busy[arid]=1;asked_at[arid]=cycle;seq_of[arid]=asked;asked=asked+1;if(first<0)first=cycle;arvalid<=0;
  end
  if(go && MASK[P] && asked<N && !(arvalid && !arready))begin
   free=-1;
   for(i=31;i>=0;i=i-1)if(!busy[i] && !(arvalid && arready && arid==i))free=i;
   if(ONEID)free=($countones(busy)+(arvalid&&arready)<W)?0:-1;
   if(free>=0 && $countones(busy)+((arvalid&&arready)?1:0)<W)begin
    arvalid<=1;arid<=free[4:0];araddr<=address(asked+((arvalid&&arready)?1:0));
   end
  end
  if(!done && (answered==N || !MASK[P]) && go)begin
   done<=1;
   if(MASK[P])$display("RESULT port %0d mode %0d W %0d N %0d cycles %0d lines_per_cycle %f lat min %0d avg %f max %0d order_breaks %0d errors %0d",
     P,MODE,W,N,last-first,1.0*N/(last-first),latmin,1.0*latsum/N,latmax,order_breaks,errors);
  end
 end
endmodule

module tb_hmss;
 reg hbm_aclk=0,hbm_ref_clk=0,ctrl_aclk=0,aclk=0,aclk1=0;
 always #1111 hbm_aclk=~hbm_aclk;          // 450 MHz
 always #5000 hbm_ref_clk=~hbm_ref_clk;    // 100 MHz
 always #10000 ctrl_aclk=~ctrl_aclk;       // 50 MHz
 always #5000 aclk=~aclk;                  // 100 MHz, the kernel clock
 always #5000 aclk1=~aclk1;
 reg rst_n=0;initial #400000 rst_n=1;
 wire hbm_aresetn=rst_n,ctrl_aresetn=rst_n,aresetn=rst_n,aresetn1=rst_n;
 wire hbm_mc_init_seq_complete;
 reg go=0;
`define PORT(p) \
 wire [0:0] S0``p``_AXI_arvalid,S0``p``_AXI_arready,S0``p``_AXI_rvalid,S0``p``_AXI_rlast,S0``p``_AXI_rready; \
 wire [63:0] S0``p``_AXI_araddr;wire [4:0] S0``p``_AXI_arid,S0``p``_AXI_rid;wire [1:0] S0``p``_AXI_rresp; \
 wire [511:0] S0``p``_AXI_rdata; \
 wire [7:0] S0``p``_AXI_arlen=0;wire [2:0] S0``p``_AXI_arsize=6,S0``p``_AXI_arprot=0;wire [1:0] S0``p``_AXI_arburst=1; \
 wire [0:0] S0``p``_AXI_arlock=0;wire [3:0] S0``p``_AXI_arcache=3,S0``p``_AXI_arqos=0;wire done``p``; \
 rdgen #(.P(p-1)) gen``p``(.clk(aclk1),.go(go),.arvalid(S0``p``_AXI_arvalid),.arready(S0``p``_AXI_arready), \
  .araddr(S0``p``_AXI_araddr),.arid(S0``p``_AXI_arid),.rvalid(S0``p``_AXI_rvalid),.rlast(S0``p``_AXI_rlast), \
  .rid(S0``p``_AXI_rid),.rresp(S0``p``_AXI_rresp),.rready(S0``p``_AXI_rready),.done(done``p``));
 `PORT(1)
 `PORT(2)
 `PORT(3)
`include "tb_ports.vh"
 integer limit_us=3000;
 initial begin
  void'($value$plusargs("LIMIT_US=%d",limit_us));
  wait(rst_n);
  fork
   begin wait(hbm_mc_init_seq_complete===1'b1);$display("INIT complete at %0t ps",$time);
    repeat(200)@(posedge aclk1);go=1;
    wait(done1 && done2 && done3);repeat(20)@(posedge aclk1);$display("DONE at %0t ps",$time);$finish;end
   begin #(limit_us*1000000);$display("TIMEOUT at %0t ps init %b",$time,hbm_mc_init_seq_complete);$finish;end
   forever begin #20000000;$display("t %0t ps init %b go %b",$time,hbm_mc_init_seq_complete,go);end
  join
 end
endmodule
