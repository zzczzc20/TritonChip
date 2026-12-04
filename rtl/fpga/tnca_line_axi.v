// NUCA full-line port to AXI4 INCR bursts. One instance per memory outlet.
// Unique home ownership implements atomics/masks above this adapter; writes
// here replace a complete 64-byte line. Independent AXI IDs retain source/tag.
// NUCA writebacks are fire-and-forget: B releases the internal slot but
// produces no home response. WRITE_RESPONSES=1 is an explicit diagnostic mode.
// Same-line accesses with a write wait for completion, preserving acceptance
// order across AXI's independent channels. Different lines overlap.
// Reset MUST reset the attached AXI fabric too (including pending AW/W).
// Fault stops admission and drains well-formed accepted responses. Malformed
// or missing replies require platform recovery; no completion is fabricated.
// The aperture (axi_base/axi_size) and admission_limit are quasi-static MMIO
// registers in another SLR. This adapter uses registered local copies, with
// the aperture bound precomputed, so the request-ready path starts at local
// flops. The MMIO changes them only while idle and then holds admissions
// longer than this copy takes (tnca_multicore_mmio SETTLE).
`default_nettype none
module tnca_line_axi #(
 parameter SRC_W=2,TAG_W=3,OUT_N=8,DATA_W=256,DYNAMIC_LIMIT=0,
 parameter ID_W=(OUT_N>1?$clog2(OUT_N):1),
 parameter MEM_BASE=64'h20000,WRITE_RESPONSES=0,PIPELINED_ISSUE=0,HBM_STRIPED=0,
 // R41 G2 (resources): 1 = the slot line buffers are distributed RAM instead
 // of registers: a write slot's line (written once, on admission, read by the
 // W channel) and a read slot's beats (written by R, read once, on the last
 // beat) are kept in separate arrays, each with one write port. The bytes on
 // every handshake and every response are the same as with 0 (the default,
 // which builds the module that existed before); WDATA differs only while
 // WVALID is low.
 parameter LINE_LUTRAM=0,
 // R41 G2: bits of a slot's line address kept for the same-line hazard check.
 // Below 64, addresses that differ only above this width are treated as the
 // same line (a conservative wait, never a missed hazard); the homes of an
 // image with PHYS_ADDR_W send no higher bits at all.
 parameter HAZARD_ADDR_W=64,
 // R42 clk (CLKFIX[12]): 1 puts a one-entry register between the request port and the admission logic. The outlet link's read pointer / RAM output sat
 // in front of the address compare, the slot search and the enables of `address`/`bus_address` (10 levels, 8.5 ns of net in the run-3 image); the logic now
 // starts at local registers. +1 cycle on every memory request; the request that cannot be admitted (illegal address, no slot, hazard) waits in the register.
 parameter REQ_REG=0,
 // R42 clk3t (CLKFIX2 bit 28, FREE_WR): the slot arrays (`address`, `bus_address`, `source`, `tag`, and the line buffer) load the request into the FIRST FREE slot in every cycle,
 // not when the admission decision says so. A free slot's arrays are read by nobody (every reader is gated by `active`), and the first-free slot at the admission edge is the
 // slot `free_slot` the original wrote, so what is kept is the same; the write enables (3,438 `bus_address` / `tag` / `source` and 1,500 `address` clock-enable pins per outlet array
 // set in link 1c) no longer wait for the address-legality, hazard, window and admission compares (q_addr -> 9 levels -> CE) but start at the `active` flags (a priority decode).
 // `active`, `writing`, `sent`, `rbeat` and the issue registers still follow the decision. Cycle-exact; the AXI address / id / data outputs differ from the original only while
 // their valid is low (a free slot's stale content is not zero-reset on every cycle).
 parameter FREE_WR=0
)(
 input wire clk,rst_n,
 input wire [7:0] admission_limit,
 input wire req_valid,output wire req_ready,
 input wire [63:0] req_addr,input wire req_we,
 input wire [511:0] req_wdata,input wire [TAG_W-1:0] req_tag,
 input wire [SRC_W-1:0] req_src,
 output reg rsp_valid,output reg [511:0] rsp_rdata,
 output reg [TAG_W-1:0] rsp_tag,output reg [SRC_W-1:0] rsp_src,
 input wire [63:0] axi_base,axi_size,
 output reg fault,output wire idle,
 output reg [63:0] read_lines,write_lines,read_beats,write_beats,
 output wire m_awvalid,input wire m_awready,output wire [63:0] m_awaddr,
 output wire [ID_W-1:0] m_awid,output wire [7:0] m_awlen,
 output wire [2:0] m_awsize,output wire [1:0] m_awburst,
 output wire m_wvalid,input wire m_wready,output wire [DATA_W-1:0] m_wdata,
 output wire [DATA_W/8-1:0] m_wstrb,output wire m_wlast,
 input wire m_bvalid,output wire m_bready,input wire [ID_W-1:0] m_bid,
 input wire [1:0] m_bresp,
 output wire m_arvalid,input wire m_arready,output wire [63:0] m_araddr,
 output wire [ID_W-1:0] m_arid,output wire [7:0] m_arlen,
 output wire [2:0] m_arsize,output wire [1:0] m_arburst,
 input wire m_rvalid,output wire m_rready,input wire [DATA_W-1:0] m_rdata,
 input wire [ID_W-1:0] m_rid,input wire [1:0] m_rresp,input wire m_rlast
);
 localparam BEATS=512/DATA_W;
 localparam BEAT_W=(BEATS>1?$clog2(BEATS):1);
 // R42 clk REQ_REG: the request as the admission logic sees it (the port itself when REQ_REG is 0)
 reg q_v;reg [63:0] q_addr;reg q_we;reg [511:0] q_wdata;reg [TAG_W-1:0] q_tag;reg [SRC_W-1:0] q_src;
 wire in_valid=REQ_REG ? q_v : req_valid;
 wire [63:0] in_addr=REQ_REG ? q_addr : req_addr;
 wire in_we=REQ_REG ? q_we : req_we;
 wire [511:0] in_wdata=REQ_REG ? q_wdata : req_wdata;
 wire [TAG_W-1:0] in_tag=REQ_REG ? q_tag : req_tag;
 wire [SRC_W-1:0] in_src=REQ_REG ? q_src : req_src;
 wire req_ready_i;
 assign req_ready=REQ_REG ? (rst_n && !fault && (!q_v || req_ready_i)) : req_ready_i;
 always @(posedge clk)begin
  if(!rst_n)q_v<=0;
  else if(req_valid && req_ready)begin q_v<=1;q_addr<=req_addr;q_we<=req_we;q_wdata<=req_wdata;q_tag<=req_tag;q_src<=req_src;end
  else if(q_v && req_ready_i)q_v<=0;
 end
 reg [OUT_N-1:0] active,writing,sent;
 reg [HAZARD_ADDR_W-1:0] address[0:OUT_N-1];
 reg [63:0] bus_address[0:OUT_N-1];
 reg [511:0] line[0:OUT_N-1];
 reg [SRC_W-1:0] source[0:OUT_N-1];
 reg [TAG_W-1:0] tag[0:OUT_N-1];
 reg [BEAT_W-1:0] rbeat[0:OUT_N-1];
 reg issue_valid,aw_done,w_done;
 reg [ID_W-1:0] issue_slot;
 // Optional one-entry skid queue keeps request-ready independent of AXI
 // ready. The current issue can retire and be replaced on the same edge.
 // Slots are reserved on home acceptance, including this queued issue.
 reg pending_valid;
 reg [ID_W-1:0] pending_slot;
 reg [BEAT_W-1:0] wbeat;
 integer i,free_slot;
 reg hazard;
 localparam COUNT_W=$clog2(OUT_N+1);
 reg [COUNT_W-1:0] active_count;
 integer count_i;
 always @*begin
  active_count=0;
  for(count_i=0;count_i<OUT_N;count_i=count_i+1)active_count=active_count+active[count_i];
 end
 // Original aperture check, for an aligned base (so base <= 2^64-64) and
 // size >= 64 (so offset <= size-64 < 2^64-64, no wrap):
 //   off <= size-64 && base <= 2^64-64-off  <=>  off <= min(size-64, 2^64-64-base)
 reg [63:0] base_q,bound_q,sb_q,bb_q;
 reg window_ok_q,limit_ok_q;
 reg [7:0] limit_q;
 wire [63:0] size_bound=axi_size-64,base_bound=64'hffffffffffffffc0-axi_base;
 always @(posedge clk)begin
  base_q<=axi_base;
  window_ok_q<=axi_base[5:0]==0 && axi_size>=64 &&
    (!HBM_STRIPED || (axi_base==0 && axi_size==64'h200000000));
  // R42 clk3t FREE_WR: the two bounds (a 64-bit subtraction each, from the aperture registers in another SLR) are registered before the compare and the select (129 `bound_q` loads, 8 levels, 6 ns of net in
  // link 1c). The copy settles one cycle later (two cycles after the control write; the MMIO holds admissions for SETTLE = 2 cycles and a request needs several more to reach the adapter).
  sb_q<=size_bound;bb_q<=base_bound;
  bound_q<=FREE_WR ? (sb_q<bb_q ? sb_q : bb_q) : (size_bound<base_bound ? size_bound : base_bound);
  limit_q<=admission_limit;
  limit_ok_q<=admission_limit>=1 && admission_limit<=OUT_N;
 end
 wire admission_ok=!DYNAMIC_LIMIT || (limit_ok_q && active_count<limit_q);
 wire [63:0] offset=in_addr-MEM_BASE;
 // Page striping is a bijection of the 8 GiB logical window onto the 32 HBM
 // pseudo-channels: logical page p is page p/32 of channel p%32. Logical
 // addresses remain the ownership/hazard key; only the AXI address changes.
 // A channel is 2^STRIPE_PC_BITS bytes: HBM_STRIPED 1 is the U280's 256 MiB
 // (the address is then the same bits as before this parameter had a second
 // meaning), HBM_STRIPED n >= 29 a card whose channels are 2^n bytes (29 on
 // the U55C, 512 MiB: the window takes the lower half of each channel, and
 // the allocation behind it is the card's whole 32 << n bytes).
 localparam STRIPE_PC_BITS=HBM_STRIPED>1 ? HBM_STRIPED : 28;
 wire [63:0] stripe_channel={59'd0,offset[16:12]};
 wire [63:0] bus_offset=HBM_STRIPED ? (stripe_channel<<STRIPE_PC_BITS) | {36'd0,offset[32:17],offset[11:0]} : offset;
 wire legal_address=in_addr>=MEM_BASE && in_addr[5:0]==0 && window_ok_q && offset<=bound_q;
`ifndef SYNTHESIS
 reg [63:0] size_shadow;
 always @(posedge clk)begin
  size_shadow<=axi_size;
  if(rst_n && (in_valid || !idle) &&
     (base_q!==axi_base || size_shadow!==axi_size || (DYNAMIC_LIMIT && limit_q!==admission_limit)))
   $fatal(1,"tnca_line_axi: traffic while an aperture/limit copy differs from its control");
 end
`endif
 always @* begin
  free_slot=-1;hazard=0;
  for(integer k=OUT_N-1;k>=0;k=k-1)begin
   if(!active[k])free_slot=k;
   if(active[k] && address[k]==in_addr[HAZARD_ADDR_W-1:0] && (writing[k] || in_we))hazard=1;
  end
 end
 // R42 clk3t FREE_WR: the first free slot as a one-hot (a function of the active flags only); the same slot as free_slot
 reg [OUT_N-1:0] ff_oh;reg ff_have;reg ff_lower;integer ffk;
 always @* begin
  ff_oh=0;ff_have=0;ff_lower=1;
  for(ffk=0;ffk<OUT_N;ffk=ffk+1)begin ff_oh[ffk]=ff_lower && !active[ffk];ff_lower=ff_lower && active[ffk];end
  ff_have=!ff_lower;
 end
 // Invalid addresses are refused and latched as faults, never translated into
 // zero-valued successful memory responses.
 assign req_ready_i=rst_n && !fault && (PIPELINED_ISSUE ? !pending_valid : !issue_valid) && free_slot>=0 && !hazard && legal_address && admission_ok;
 // A request parked in the register behind a fault is not work in flight (the unregistered port leaves it at the link, which is what link_idle reports).
 assign idle=!(|active) && !issue_valid && !pending_valid && !(REQ_REG && q_v && !fault);
 assign m_arvalid=issue_valid && !writing[issue_slot];
 assign m_araddr=bus_address[issue_slot];
 assign m_arid=issue_slot;assign m_arlen=BEATS-1;
 assign m_arsize=$clog2(DATA_W/8);assign m_arburst=2'b01;
 assign m_awvalid=issue_valid && writing[issue_slot] && !aw_done;
 assign m_awaddr=m_araddr;assign m_awid=issue_slot;
 assign m_awlen=BEATS-1;assign m_awsize=m_arsize;assign m_awburst=2'b01;
 assign m_wvalid=issue_valid && writing[issue_slot] && !w_done;
 wire [511:0] w_line;
 wire [511:0] r_line;   // LINE_LUTRAM: the read slot m_rid's beats so far
 assign m_wdata=w_line[wbeat*DATA_W+:DATA_W];
 assign m_wstrb={DATA_W/8{1'b1}};assign m_wlast=wbeat==BEATS-1;
 wire issue_done=issue_valid && (writing[issue_slot] ?
   ((aw_done || m_awready) && (w_done || (m_wready && m_wlast))) : m_arready);
 wire read_match=m_rid<OUT_N && active[m_rid] && !writing[m_rid] && sent[m_rid];
 wire read_final=m_rvalid && read_match && rbeat[m_rid]==BEATS-1 && m_rlast;
 wire write_match=m_bid<OUT_N && active[m_bid] && writing[m_bid] && sent[m_bid];
 assign m_rready=rst_n;
 // Only one line completion per cycle at the non-backpressured home port.
 assign m_bready=rst_n && !read_final;
 generate
  if(!(DATA_W==64 || DATA_W==128 || DATA_W==256 || DATA_W==512))begin:g_bad_width
   tnca_invalid_axi_data_width invalid_configuration();
  end
  if(OUT_N<1 || OUT_N>(1<<ID_W))begin:g_bad_slots
   tnca_invalid_axi_slot_geometry invalid_configuration();
  end
  if(MEM_BASE%64!=0)begin:g_bad_base
   tnca_invalid_axi_base_alignment invalid_configuration();
  end
  if(HBM_STRIPED>1 && (HBM_STRIPED<29 || HBM_STRIPED>40))begin:g_bad_stripe_channel
   tnca_invalid_striped_channel_size invalid_configuration();
  end
 endgenerate
 wire r_write=m_rvalid && m_rready && read_match;
 generate if(LINE_LUTRAM)begin:g_lutram_lines
  // No reset: a slot's data is read only after this tenure wrote it.
  (* ram_style="distributed" *) reg [511:0] wbuf[0:OUT_N-1];
  always @(posedge clk) if(FREE_WR ? (rst_n && ff_have) : (rst_n && in_valid && req_ready_i)) wbuf[free_slot]<=in_wdata;
  assign w_line=wbuf[issue_slot];
  for(genvar b=0;b<BEATS;b=b+1)begin:g_rbeat
   (* ram_style="distributed" *) reg [DATA_W-1:0] rbuf[0:OUT_N-1];
   always @(posedge clk) if(rst_n && r_write && rbeat[m_rid]==b) rbuf[m_rid]<=m_rdata;
   assign r_line[b*DATA_W+:DATA_W]=rbuf[m_rid];
  end
 end else begin:g_register_lines
  assign w_line=line[issue_slot];
  assign r_line=line[m_rid];
 end endgenerate
 always @(posedge clk)begin
  if(!rst_n)begin
   active<=0;writing<=0;sent<=0;issue_valid<=0;issue_slot<=0;pending_valid<=0;pending_slot<=0;
   aw_done<=0;w_done<=0;wbeat<=0;fault<=0;rsp_valid<=0;
   rsp_src<=0;rsp_tag<=0;rsp_rdata<=0;
   read_lines<=0;write_lines<=0;read_beats<=0;write_beats<=0;
   for(i=0;i<OUT_N;i=i+1)begin address[i]<=0;bus_address[i]<=0;if(!LINE_LUTRAM)line[i]<=0;source[i]<=0;tag[i]<=0;rbeat[i]<=0;end
  end else begin
   rsp_valid<=0;
   // R42 clk3t FREE_WR (one beat per line, as in the image): the reply datum, source and tag follow the R channel and the slot arrays every cycle; only rsp_valid is decided (read_final below).
   // They are read only with rsp_valid, so the 512 + SRC_W + TAG_W enables no longer wait for m_rid -> active / writing / sent -> read_final (6 levels from the interconnect's registers in link 1c).
   if(FREE_WR && BEATS==1)begin rsp_rdata<=m_rdata;rsp_src<=source[m_rid];rsp_tag<=tag[m_rid];end
   if(in_valid && !fault && !legal_address)fault<=1;
   if(m_arvalid && m_arready)begin
    issue_valid<=0;sent[issue_slot]<=1;read_lines<=read_lines+1;
   end
   if(m_awvalid && m_awready)begin aw_done<=1;write_lines<=write_lines+1;end
   if(m_wvalid && m_wready)begin
    write_beats<=write_beats+1;
    if(m_wlast)w_done<=1;else wbeat<=wbeat+1;
   end
   if(issue_valid && writing[issue_slot] &&
     (aw_done || (m_awvalid && m_awready)) &&
     (w_done || (m_wvalid && m_wready && m_wlast)))begin
    issue_valid<=0;sent[issue_slot]<=1;
   end
   if(PIPELINED_ISSUE && pending_valid && (!issue_valid || issue_done))begin
    issue_slot<=pending_slot;issue_valid<=1;pending_valid<=0;
    aw_done<=0;w_done<=0;wbeat<=0;
   end
   // R42 clk3t FREE_WR: the first free slot takes the request's fields every cycle (nothing reads a free slot); the decision below only claims the slot
   if(FREE_WR)begin
    for(i=0;i<OUT_N;i=i+1)if(ff_oh[i])begin
     address[i]<=in_addr[HAZARD_ADDR_W-1:0];bus_address[i]<=base_q+bus_offset;if(!LINE_LUTRAM)line[i]<=in_wdata;
     source[i]<=in_src;tag[i]<=in_tag;
    end
   end
   // New issue state must win over the prior issue's completion/AW/W flags.
   // A full pending queue refuses admission, even if it drains this cycle.
   if(in_valid && req_ready_i)begin
    active[free_slot]<=1;writing[free_slot]<=in_we;sent[free_slot]<=0;
    if(!FREE_WR)begin
     address[free_slot]<=in_addr[HAZARD_ADDR_W-1:0];bus_address[free_slot]<=base_q+bus_offset;if(!LINE_LUTRAM)line[free_slot]<=in_wdata;
     source[free_slot]<=in_src;tag[free_slot]<=in_tag;
    end
    rbeat[free_slot]<=0;
    if(!issue_valid || (PIPELINED_ISSUE && issue_done && !pending_valid))begin
     issue_slot<=free_slot;issue_valid<=1;aw_done<=0;w_done<=0;wbeat<=0;
    end else begin
     pending_valid<=1;pending_slot<=free_slot;
    end
   end
   if(m_rvalid && m_rready)begin
    if(!read_match)fault<=1;
    else begin
     read_beats<=read_beats+1;
     if(m_rresp!=0 || m_rlast!=(rbeat[m_rid]==BEATS-1))fault<=1;
     if(!LINE_LUTRAM)line[m_rid][rbeat[m_rid]*DATA_W+:DATA_W]<=m_rdata;
     if(read_final)begin
      active[m_rid]<=0;rsp_valid<=1;rsp_src<=source[m_rid];rsp_tag<=tag[m_rid];
      rsp_rdata<=r_line;rsp_rdata[rbeat[m_rid]*DATA_W+:DATA_W]<=m_rdata;
     end else if(rbeat[m_rid]<BEATS-1)rbeat[m_rid]<=rbeat[m_rid]+1;
    end
   end
   if(m_bvalid && m_bready)begin
    if(!write_match)fault<=1;
    else begin
     if(m_bresp!=0)fault<=1;
     active[m_bid]<=0;
     if(WRITE_RESPONSES)begin rsp_valid<=1;rsp_src<=source[m_bid];rsp_tag<=tag[m_bid];rsp_rdata<=0;end
    end
   end
  end
 end
endmodule
`default_nettype wire
