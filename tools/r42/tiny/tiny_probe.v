// R42 tiny worker: diagnostic probe (not RTL; lives under tools/, never in rtl/ or tb/). A second top that reads the single-core device by
// hierarchical reference and writes one line per running cycle of the R (register-read) stage while a launch is in flight.
// Enabled by +tprobe=<file>. Lines:
//   L <cyc>                      launch running starts
//   I <cyc> r<ctx> <pc-hex>      an instruction leaves R for X (issues)
//   S <cyc> r<ctx> <pc-hex> <k>  the instruction in R is held; k = first reason of the core's exclusive priority chain
//                                (1 hazard, 2 lsu, 3 fpu, 4 mtx, 5 txf, 6 fence, 7 arrive, 8 rsv, 9 wb steal, 10 vrf, 11 vrf wb freeze)
//   G <cyc>                      R gave way (context switch)
//   B <cyc>                      nothing in R (front-end bubble, fetch wait, pipeline refill)
//   E <cyc> run=<cycles>         launch running ends
`timescale 1ns/1ps
module tiny_probe;
    integer fh; reg [1023:0] path; reg on;
    reg [63:0] cyc, t0; reg run_q;
    initial begin
        on = 0; cyc = 0; run_q = 0; t0 = 0;
        if ($value$plusargs("tprobe=%s", path)) begin fh = $fopen(path, "w"); on = 1; end
    end
    wire clk = tnca_device.dut.u_core.clk;
    wire run = |tnca_device.dut.u_core.running;
    wire rv  = tnca_device.dut.u_core.r_valid;
    wire kr  = tnca_device.dut.u_core.kill_r;
    wire sf  = tnca_device.dut.u_core.stall_front;
    wire sr  = tnca_device.dut.u_core.stall_raw;
    wire rp  = tnca_device.dut.u_core.rp_go;
    wire [3:0] code = tnca_device.dut.u_core.x_haz ? 4'd1 : tnca_device.dut.u_core.x_lsu ? 4'd2 : tnca_device.dut.u_core.x_fpu ? 4'd3 :
                      tnca_device.dut.u_core.x_mtx ? 4'd4 : tnca_device.dut.u_core.x_txf ? 4'd5 : tnca_device.dut.u_core.x_fence ? 4'd6 :
                      tnca_device.dut.u_core.x_arr ? 4'd7 : tnca_device.dut.u_core.x_rsv ? 4'd8 : tnca_device.dut.u_core.x_wb ? 4'd9 :
                      tnca_device.dut.u_core.x_vrf ? 4'd10 : tnca_device.dut.u_core.x_vrfwb ? 4'd11 : 4'd0;
    always @(posedge clk) if (on) begin
        cyc <= cyc + 1;
        run_q <= run;
        if (run && !run_q) begin t0 = cyc; $fdisplay(fh, "L %0d", cyc); end
        if (run) begin
            if (rv && !kr && !sf)
                $fdisplay(fh, "I %0d r%0d %0h", cyc, tnca_device.dut.u_core.r_rctx, tnca_device.dut.u_core.r_pc);
            else if (rv && sr && !rp)
                $fdisplay(fh, "S %0d r%0d %0h %0d", cyc, tnca_device.dut.u_core.r_rctx, tnca_device.dut.u_core.r_pc, code);
            else if (rp)
                $fdisplay(fh, "G %0d", cyc);
            else
                $fdisplay(fh, "B %0d", cyc);
        end
        if (!run && run_q) $fdisplay(fh, "E %0d run=%0d", cyc, cyc - t0);
    end
endmodule
