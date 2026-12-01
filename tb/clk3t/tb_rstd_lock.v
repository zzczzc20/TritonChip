// R42 clk3t: lockstep of the link queues with and without the reset on their payload (CLKFIX2 bit 30, RSTD) under random traffic and random reset pulses (1..6 cycles, including mid-traffic).
// tnca_line_link and tnca_elastic_link, each as RSTD 0 beside RSTD 1 with the same inputs; every valid / ready flag and `idle` is compared on every cycle, every payload while its valid is high.
// The queue behaviour must be identical: the payload memory and the reply data register are never read without their valid.
`timescale 1ns/1ps
module tb_rstd_lock;
    parameter SEED = 1;
    parameter CYCLES = 300000;
    parameter STAGES = 2;
    localparam SRC_W = 2, TAG_W = 6, QW = 64 + 1 + 512 + SRC_W + TAG_W;
    reg clk = 0; always #5 clk = ~clk;
    reg rst_n = 0;
    integer seed = SEED, cyc = 0, rstleft = 0, nerr = 0;
    // inputs
    reg s_req_valid = 0, m_req_ready = 0, m_rsp_valid = 0, s_req_we = 0;
    reg [63:0] s_req_addr = 0; reg [511:0] s_req_wdata = 0; reg [SRC_W-1:0] s_req_src = 0; reg [TAG_W-1:0] s_req_tag = 0;
    reg [511:0] m_rsp_rdata = 0; reg [SRC_W-1:0] m_rsp_src = 0; reg [TAG_W-1:0] m_rsp_tag = 0;
    reg e_in_valid = 0, e_out_ready = 0; reg [63:0] e_in_data = 0;
    // line link x2
    wire [1:0] s_req_ready, s_rsp_valid, m_req_valid, idle;
    wire [511:0] s_rsp_rdata [0:1]; wire [SRC_W-1:0] s_rsp_src [0:1]; wire [TAG_W-1:0] s_rsp_tag [0:1];
    wire [63:0] m_req_addr [0:1]; wire [1:0] m_req_we; wire [511:0] m_req_wdata [0:1]; wire [SRC_W-1:0] m_req_src [0:1]; wire [TAG_W-1:0] m_req_tag [0:1];
    genvar g;
    generate for (g = 0; g < 2; g = g + 1) begin : l
        tnca_line_link #(.SRC_W(SRC_W), .TAG_W(TAG_W), .STAGES(STAGES), .RSTD(g)) dut (
            .clk(clk), .rst_n(rst_n),
            .s_req_valid(s_req_valid), .s_req_ready(s_req_ready[g]), .s_req_addr(s_req_addr), .s_req_we(s_req_we), .s_req_wdata(s_req_wdata), .s_req_src(s_req_src), .s_req_tag(s_req_tag),
            .s_rsp_valid(s_rsp_valid[g]), .s_rsp_rdata(s_rsp_rdata[g]), .s_rsp_src(s_rsp_src[g]), .s_rsp_tag(s_rsp_tag[g]),
            .m_req_valid(m_req_valid[g]), .m_req_ready(m_req_ready), .m_req_addr(m_req_addr[g]), .m_req_we(m_req_we[g]), .m_req_wdata(m_req_wdata[g]), .m_req_src(m_req_src[g]), .m_req_tag(m_req_tag[g]),
            .m_rsp_valid(m_rsp_valid), .m_rsp_rdata(m_rsp_rdata), .m_rsp_src(m_rsp_src), .m_rsp_tag(m_rsp_tag), .idle(idle[g]));
    end endgenerate
    // elastic link x2
    wire [1:0] e_in_ready, e_out_valid, e_empty; wire [63:0] e_out_data [0:1];
    generate for (g = 0; g < 2; g = g + 1) begin : e
        tnca_elastic_link #(.W(64), .STAGES(STAGES), .RSTD(g)) dut (
            .clk(clk), .rst_n(rst_n), .in_valid(e_in_valid), .in_ready(e_in_ready[g]), .in_data(e_in_data),
            .out_valid(e_out_valid[g]), .out_ready(e_out_ready), .out_data(e_out_data[g]), .empty(e_empty[g]));
    end endgenerate
    task bad(input [255:0] what);
        begin nerr = nerr + 1; if (nerr < 10) $display("MISMATCH at cycle %0d: %0s", cyc, what); end
    endtask
    integer nvalid_l = 0, nvalid_e = 0, nrst = 0;
    always @(negedge clk) begin
        // drive: random traffic, a reset pulse now and then
        s_req_valid = ($random(seed) & 3) != 0; m_req_ready = ($random(seed) & 3) != 0; m_rsp_valid = ($random(seed) & 3) != 0; s_req_we = $random(seed);
        s_req_addr = {$random(seed), $random(seed)}; s_req_wdata = {16{$random(seed)}}; s_req_src = $random(seed); s_req_tag = $random(seed);
        m_rsp_rdata = {16{$random(seed)}}; m_rsp_src = $random(seed); m_rsp_tag = $random(seed);
        e_in_valid = ($random(seed) & 3) != 0; e_out_ready = ($random(seed) & 3) != 0; e_in_data = {$random(seed), $random(seed)};
        if (rstleft > 0) begin rstleft = rstleft - 1; rst_n = (rstleft == 0); end
        else if (cyc > 8 && ($unsigned($random(seed)) % 997) == 0) begin rstleft = 1 + $unsigned($random(seed)) % 6; rst_n = 0; nrst = nrst + 1; end
        else if (cyc == 6) rst_n = 1;
    end
    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (cyc > 10) begin
            if (s_req_ready[0] !== s_req_ready[1]) bad("s_req_ready");
            if (m_req_valid[0] !== m_req_valid[1]) bad("m_req_valid");
            if (m_req_valid[0] && ({m_req_addr[0], m_req_we[0], m_req_wdata[0], m_req_src[0], m_req_tag[0]} !== {m_req_addr[1], m_req_we[1], m_req_wdata[1], m_req_src[1], m_req_tag[1]})) bad("m_req payload");
            if (s_rsp_valid[0] !== s_rsp_valid[1]) bad("s_rsp_valid");
            if (s_rsp_valid[0] && ({s_rsp_rdata[0], s_rsp_src[0], s_rsp_tag[0]} !== {s_rsp_rdata[1], s_rsp_src[1], s_rsp_tag[1]})) bad("s_rsp payload");
            if (idle[0] !== idle[1]) bad("idle");
            if (e_in_ready[0] !== e_in_ready[1]) bad("e_in_ready");
            if (e_out_valid[0] !== e_out_valid[1]) bad("e_out_valid");
            if (e_out_valid[0] && (e_out_data[0] !== e_out_data[1])) bad("e_out_data");
            if (e_empty[0] !== e_empty[1]) bad("e_empty");
            if (m_req_valid[0] && m_req_ready) nvalid_l = nvalid_l + 1;
            if (e_out_valid[0] && e_out_ready) nvalid_e = nvalid_e + 1;
        end
        if (cyc == CYCLES) begin
            if (nerr == 0 && nvalid_l > 1000 && nvalid_e > 1000 && nrst > 50) $display("RSTD LOCK PASS stages=%0d seed=%0d cycles=%0d resets=%0d line_link_transfers=%0d elastic_transfers=%0d", STAGES, SEED, CYCLES, nrst, nvalid_l, nvalid_e);
            else $display("RSTD LOCK FAIL errors=%0d transfers=%0d/%0d resets=%0d", nerr, nvalid_l, nvalid_e, nrst);
            $finish;
        end
    end
endmodule
