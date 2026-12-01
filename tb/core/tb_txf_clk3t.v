// R42 clk3t: lockstep bench of the transfer engine against itself as it was (tnca_tensor_ref, a renamed copy of the base commit's rtl/core/tnca_tensor.v),
// for the CLKFIX2 bits 24-27 (TXF_MULOP, TXF_BOXEL, TXF_XLANE, TXF_MULSPLIT; parameter TXF = the four bits) and for the default (TXF 0).
//
// One driver gives both engines the same inputs in the same cycles; each engine has its own memory, register file and random environment (same seeds), and every
// output of the two (window write port, window read request, memory request, status, completion, fault) is compared on every cycle, so the engines must be
// cycle-identical, not just equal in result. The registered box element count (dl_boxel) is compared when a descriptor is parsed. At the end the memories and the
// register files are compared.
//
// The program is random TensorMaps and transfers chosen to reach what the three bits change: rank 1..5 (S_TMUL multiplies 0..4 positions), block extents 0 / 1 / small /
// 256 / 257 / 300 / huge (the box element count saturates at 2^20), TensorMaps at line-aligned (S_LDFOLD) and unaligned (S_DWAIT fold) addresses, loads, stores and
// transposed loads (16-bit and 1-byte elements, 4 / 8 / 16 rows, plus illegal row counts), coordinates negative, inside and past the edge, padding modes 0-3,
// faulting geometries (zero block, oversize block, a box larger than its window, a wrong contiguous stride).
`timescale 1ns/1ps
`default_nettype none
module tb_txf_clk3t;
parameter SEED = 1;
parameter NCMD = 300;
parameter LINE = 0;          // LINE_ENGINE of both engines
parameter LHALF = 0;
parameter TCHKREG = 0;       // TCHK_REG
parameter TREQ = 0;          // TREQ_REG
parameter TREQ2 = 0;
parameter TXF = 0;           // bit 0 TXF_MULOP, bit 1 TXF_BOXEL, bit 2 TXF_XLANE, bit 3 TXF_MULSPLIT of the current engine
parameter MAXLAT = 20;
parameter VW_STALL = 20;
parameter REQ_STALL = 20;
parameter LSW = 5;
parameter TGW = 4;
localparam MEMB = 65536;

reg clk = 0; always #5 clk = ~clk;
reg rst_n = 0;
integer cycle = 0; always @(posedge clk) cycle <= cycle + 1;

// ---- the shared inputs ----
reg         cfg_v = 0; reg [1:0] cfg_op = 0; reg [3:0] cfg_desc = 0; reg [4:0] cfg_win = 0; reg [63:0] cfg_addr = 0; reg [7:0] cfg_wbase = 0, cfg_wlen = 0;
reg         cmd_v = 0, cmd_store = 0, cmd_xpose = 0, cmd_act = 1; reg [3:0] cmd_desc = 0; reg [4:0] cmd_win = 0;
reg  [63:0] cmd_c0 = 0, cmd_c1 = 0, cmd_c2 = 0, cmd_c3 = 0, cmd_c4 = 0; reg [2:0] cmd_esz = 0; reg [5:0] cmd_sb = 1;

wire [1:0] busy, done, done_ben, fault, done_err, bany;
reg  [7:0] mem [0:1][0:MEMB-1];
reg [511:0] vrf [0:1][0:255];
integer nfault [0:1]; integer ndone [0:1];

genvar g;
generate for (g = 0; g < 2; g = g + 1) begin : inst
    localparam PDW = LINE ? 512 : 64;
    localparam PBY = LINE ? 64 : 8;
    localparam PTW = LINE ? LSW + 1 : TGW;
    wire vw_en; wire [0:0] vw_rctx; wire [7:0] vw_idx; wire [15:0] vw_lane; wire [511:0] vw_data;
    reg  vw_ready;
    wire vr_req; wire [0:0] vr_rctx; wire [7:0] vr_idx; reg vr_valid; reg [511:0] vr_data;
    wire mreq_v; reg mreq_r; wire [63:0] mreq_a; wire mreq_we; wire [PBY-1:0] mreq_be;
    wire [PDW-1:0] mreq_wd; wire [PTW-1:0] mreq_tag;
    reg  mrsp_v; reg [PTW-1:0] mrsp_tag; reg [PDW-1:0] mrsp_rd;
    wire [1:0] infl;
    wire [7:0] fcode; wire [0:0] frctx; wire [63:0] fpc; wire [4:0] dbar;
    `define TX_PORTS \
        .clk(clk), .rst_n(rst_n), .flush(1'b0), \
        .cfg_valid(cfg_v), .cfg_op(cfg_op), .cfg_desc(cfg_desc), .cfg_win(cfg_win), \
        .cfg_addr(cfg_addr), .cfg_wbase(cfg_wbase), .cfg_wlen(cfg_wlen), \
        .cmd_valid(cmd_v), .cmd_store(cmd_store), .cmd_desc(cmd_desc), .cmd_win(cmd_win), \
        .cmd_c0(cmd_c0), .cmd_c1(cmd_c1), .cmd_c2(cmd_c2), .cmd_c3(cmd_c3), .cmd_c4(cmd_c4), \
        .cmd_sb(cmd_sb), .cmd_esz(cmd_esz), .cmd_xpose(cmd_xpose), .cmd_layout(2'd0), \
        .cmd_bar_en(1'b1), .cmd_bar(5'd3), .cmd_rctx(1'b0), .cmd_pc(64'h1234), .cmd_active(cmd_act), \
        .busy(busy[g]), .done(done[g]), .done_bar_en(done_ben[g]), .done_bar(dbar), \
        .fault(fault[g]), .fault_code(fcode), .fault_rctx(frctx), .fault_pc(fpc), .done_err(done_err[g]), \
        .vw_en(vw_en), .vw_rctx(vw_rctx), .vw_idx(vw_idx), .vw_lane_en(vw_lane), .vw_data(vw_data), \
        .vw_ready(vw_ready), \
        .vr_req(vr_req), .vr_rctx(vr_rctx), .vr_idx(vr_idx), .vr_valid(vr_valid), .vr_data(vr_data), \
        .mem_req_valid(mreq_v), .mem_req_ready(mreq_r), .mem_req_addr(mreq_a), .mem_req_we(mreq_we), \
        .mem_req_be(mreq_be), .mem_req_wdata(mreq_wd), .mem_req_tag(mreq_tag), \
        .mem_rsp_valid(mrsp_v), .mem_rsp_tag(mrsp_tag), .mem_rsp_rdata(mrsp_rd), \
        .busy_any(bany[g]), .inflight_rctx(infl)
    if (g == 0) begin : u_ref
        tnca_tensor_ref #(.VLEN(16), .ELEN(32), .RCTX_W(1), .BAR_W(5), .MEM_DW(64), .MEM_BYTES(8),
                      .TAG_W(TGW), .NTAG(1 << TGW), .HAS_XPOSE(2), .LINE_ENGINE(LINE), .LINE_HALF(LINE ? LHALF : 0), .LSLOT_N(1 << LSW), .LSLOT_W(LSW),
                      .CMD_N(8), .CMD_W(3), .PTAG_W(PTW), .PORT_DW(PDW), .PORT_BYTES(PBY),
                      .TCHK_REG(TCHKREG), .TREQ_REG(TREQ), .TREQ2(TREQ2)) dut (`TX_PORTS);
    end else begin : u_cur
        tnca_tensor #(.VLEN(16), .ELEN(32), .RCTX_W(1), .BAR_W(5), .MEM_DW(64), .MEM_BYTES(8),
                      .TAG_W(TGW), .NTAG(1 << TGW), .HAS_XPOSE(2), .LINE_ENGINE(LINE), .LINE_HALF(LINE ? LHALF : 0), .LSLOT_N(1 << LSW), .LSLOT_W(LSW),
                      .CMD_N(8), .CMD_W(3), .PTAG_W(PTW), .PORT_DW(PDW), .PORT_BYTES(PBY),
                      .TCHK_REG(TCHKREG), .TREQ_REG(TREQ), .TREQ2(TREQ2),
                      .TXF_MULOP(TXF & 1), .TXF_BOXEL((TXF >> 1) & 1), .TXF_XLANE((TXF >> 2) & 1), .TXF_MULSPLIT((TXF >> 3) & 1)) dut (`TX_PORTS);
    end

    integer seed_v = SEED * 31 + 1;
    integer seed_r = SEED * 13 + 5;
    always @(negedge clk) vw_ready = ($unsigned($random(seed_v)) % 100) >= VW_STALL;
    always @(posedge clk) if (rst_n) begin
        if (vw_en && vw_ready) begin : wr
            integer l;
            for (l = 0; l < 16; l = l + 1)
                if (vw_lane[l]) vrf[g][vw_idx][l*32 +: 32] <= vw_data[l*32 +: 32];
        end
        vr_valid <= vr_req && !vr_valid && (($unsigned($random(seed_r)) % 3) == 0);
        vr_data  <= vrf[g][vr_idx];
    end

    integer seed_m = SEED * 17 + 3;
    reg [PTW-1:0] q_tag [0:255]; reg [PDW-1:0] q_d [0:255]; integer q_due [0:255]; reg q_v [0:255];
    integer k, b, n, pick;
    always @(negedge clk) mreq_r = ($unsigned($random(seed_m)) % 100) >= REQ_STALL;
    always @(posedge clk) begin
        if (!rst_n) begin
            for (k = 0; k < 256; k = k + 1) q_v[k] = 0;
            mrsp_v <= 0;
        end else begin
            if (mreq_v && mreq_r) begin : acc
                reg [63:0] base; reg [PDW-1:0] rd; reg [31:0] ba;
                base = LINE ? {mreq_a[63:6], 6'd0} : {mreq_a[63:3], 3'd0};
                ba = base[15:0];                  // addresses wrap in the 64 KiB memory (identically for both engines)
                rd = 0;
                for (b = 0; b < PBY; b = b + 1) begin
                    rd[b*8 +: 8] = mem[g][(ba + b) % MEMB];
                    if (mreq_we && mreq_be[b]) mem[g][(ba + b) % MEMB] = mreq_wd[b*8 +: 8];
                end
                pick = -1;
                for (k = 255; k >= 0; k = k - 1) if (!q_v[k]) pick = k;
                if (pick < 0) $fatal(1, "inst %0d: response queue full", g);
                q_v[pick] = 1; q_tag[pick] = mreq_tag; q_d[pick] = rd;
                q_due[pick] = cycle + 1 + ($unsigned($random(seed_m)) % MAXLAT);
            end
            mrsp_v <= 0;
            pick = -1; n = 0;
            for (k = 0; k < 256; k = k + 1)
                if (q_v[k] && q_due[k] <= cycle) begin
                    n = n + 1;
                    if (pick < 0 || ($unsigned($random(seed_m)) % n) == 0) pick = k;
                end
            if (pick >= 0) begin
                mrsp_v <= 1; mrsp_tag <= q_tag[pick]; mrsp_rd <= q_d[pick]; q_v[pick] = 0;
            end
        end
    end
    always @(posedge clk) if (rst_n) begin
        if (done[g]) ndone[g] = ndone[g] + 1;
        if (fault[g]) nfault[g] = nfault[g] + 1;
    end
end endgenerate

// ---- the lockstep comparison: every output, every cycle ----
reg [255:0] lk_what;
always @(posedge clk) if (rst_n) begin
    lk_what = "";
    if (inst[0].vw_en !== inst[1].vw_en || (inst[0].vw_en && (inst[0].vw_rctx !== inst[1].vw_rctx || inst[0].vw_idx !== inst[1].vw_idx ||
        inst[0].vw_lane !== inst[1].vw_lane || inst[0].vw_data !== inst[1].vw_data))) lk_what = "vw";
    if (inst[0].vr_req !== inst[1].vr_req || (inst[0].vr_req && (inst[0].vr_idx !== inst[1].vr_idx || inst[0].vr_rctx !== inst[1].vr_rctx))) lk_what = "vr";
    if (inst[0].mreq_v !== inst[1].mreq_v || (inst[0].mreq_v && (inst[0].mreq_a !== inst[1].mreq_a || inst[0].mreq_we !== inst[1].mreq_we ||
        inst[0].mreq_be !== inst[1].mreq_be || inst[0].mreq_wd !== inst[1].mreq_wd || inst[0].mreq_tag !== inst[1].mreq_tag))) lk_what = "mem";
    if (busy[0] !== busy[1] || done[0] !== done[1] || done_ben[0] !== done_ben[1] || fault[0] !== fault[1] || done_err[0] !== done_err[1] ||
        bany[0] !== bany[1] || inst[0].infl !== inst[1].infl) lk_what = "status";
    if ((done[0] && (inst[0].dbar !== inst[1].dbar)) || (fault[0] && (inst[0].fcode !== inst[1].fcode || inst[0].frctx !== inst[1].frctx ||
        inst[0].fpc !== inst[1].fpc))) lk_what = "done/fault";
    // the registered box element count when a TensorMap is parsed (S_DPARSE = 3)
    if (inst[0].u_ref.dut.st === 5'd3 && inst[0].u_ref.dut.dl_boxel !== inst[1].u_cur.dut.dl_boxel) lk_what = "dl_boxel";
    if (lk_what != "") $fatal(1, "LOCK: the engines differ at cycle %0d (%0s)", cycle, lk_what);
end

// ---- the program ----
integer seed = SEED;
integer i, c, t, nq;
integer n_rank [0:7], n_x, n_xok, n_ld, n_st, n_tdl, n_tdw, n_big, n_zero, n_flt0;
integer quiet;

task put64(input integer a, input [63:0] v);
    integer bb;
    begin for (bb = 0; bb < 8; bb = bb + 1) begin mem[0][(a + bb) % MEMB] = v[bb*8 +: 8]; mem[1][(a + bb) % MEMB] = v[bb*8 +: 8]; end end
endtask

function integer rnd(input integer n);
    begin rnd = $unsigned($random(seed)) % n; end
endfunction

task settle;      // until both engines are idle and nothing is in flight, for a few cycles
    integer ncy;
    begin
        quiet = 0; ncy = 0;
        while (quiet < 8) begin
            @(negedge clk);
            if (busy[0] || bany[0] || busy[1] || bany[1] || inst[0].vw_en || inst[1].vw_en) quiet = 0; else quiet = quiet + 1;
            ncy = ncy + 1;
            if (ncy > 200000) $fatal(1, "timeout: the engines did not go idle (cycle %0d)", cycle);
        end
    end
endtask

// a TensorMap into memory at `a`: rank r (descriptor order), dims 0..r-1
task make_desc(input integer a, input integer rank, input integer dtype, input integer esz, input integer pad, input integer base,
               input integer e0, input integer e1, input integer e2, input integer e3, input integer e4,
               input integer s0, input integer s1, input integer s2, input integer s3, input integer s4,
               input integer b0, input integer b1, input integer b2, input integer b3, input integer b4);
    integer q;
    begin
        for (q = 0; q < 256; q = q + 8) put64(a + q, 64'd0);
        put64(a + 0, base);
        put64(a + 8, e0); put64(a + 16, e1); put64(a + 24, e2); put64(a + 32, e3); put64(a + 40, e4);
        put64(a + 48, s0); put64(a + 56, s1); put64(a + 64, s2); put64(a + 72, s3); put64(a + 80, s4);
        put64(a + 88, {b1[31:0], b0[31:0]}); put64(a + 96, {b3[31:0], b2[31:0]});
        // block 4 (the contiguous one) is word 13's low 32 bits, rank / dtype / pad its bytes 4..6 (byte 108, 109, 110)
        put64(a + 104, {8'd0, pad[7:0], dtype[7:0], rank[7:0], b4[31:0]});
    end
endtask

task pulse_cfg(input [1:0] op, input integer desc, input integer win, input integer addr, input integer wbase, input integer wlen);
    begin
        @(negedge clk);
        cfg_v = 1; cfg_op = op; cfg_desc = desc; cfg_win = win; cfg_addr = addr; cfg_wbase = wbase; cfg_wlen = wlen;
        @(negedge clk);
        cfg_v = 0;
    end
endtask

task pulse_cmd(input integer store, input integer xpose, input integer desc, input integer win, input integer esz,
               input integer c0, input integer c1, input integer c2, input integer c3, input integer c4, input integer active);
    begin
        @(negedge clk);
        cmd_v = 1; cmd_store = store; cmd_xpose = xpose; cmd_desc = desc; cmd_win = win; cmd_esz = esz; cmd_act = active;
        cmd_c0 = c0; cmd_c1 = c1; cmd_c2 = c2; cmd_c3 = c3; cmd_c4 = c4;
        @(negedge clk);
        cmd_v = 0;
    end
endtask

// random block extent: mostly a few, sometimes the edge cases of the box element count
function integer rblock(input integer dummy);
    integer r;
    begin
        r = rnd(40);
        if (r < 24) rblock = 1 + rnd(4);
        else if (r < 30) rblock = 8 << rnd(3);
        else if (r == 30) rblock = 0;
        else if (r == 31) rblock = 256;
        else if (r == 32) rblock = 257;
        else if (r == 33) rblock = 300;
        else if (r == 34) rblock = 65536;
        else if (r == 35) rblock = 32'h40000000;
        else rblock = 1 + rnd(16);
    end
endfunction

integer rank, esz, dtype, pad, slot, win, wlen, base, da, bsum, cor, nbad;
integer ee [0:4], ss [0:4], bb [0:4], cc [0:4];
integer kind, xp, j, inw, ok, nxs, xrows;
integer ncy, nf_before, nf_ok;
initial begin
    for (i = 0; i < 8; i = i + 1) n_rank[i] = 0;
    nxs = 0; xrows = 4; n_x = 0; n_xok = 0; n_ld = 0; n_st = 0; n_tdl = 0; n_tdw = 0; n_big = 0; n_zero = 0; n_flt0 = 0; nbad = 0; nf_ok = 0;
    ndone[0] = 0; ndone[1] = 0; nfault[0] = 0; nfault[1] = 0;
    for (i = 0; i < MEMB; i = i + 1) begin mem[0][i] = $random(seed); mem[1][i] = mem[0][i]; end
    for (i = 0; i < 256; i = i + 1) begin vrf[0][i] = {16{$random(seed)}}; vrf[1][i] = vrf[0][i]; end
    repeat (4) @(posedge clk); rst_n = 1;
    for (t = 0; t < NCMD; t = t + 1) begin
        slot = rnd(16); win = rnd(8);
        kind = rnd(10);            // 0..5 load, 6..7 store, 8..9 transposed load
        xp = (kind >= 8);
        esz = rnd(4); if (esz == 3 && rnd(2)) esz = 2;       // log2 bytes 0..3
        rank = 1 + rnd(5);
        if (xp) begin rank = 2; esz = (nxs / 3) % 2; xrows = 4 << (nxs % 3); nxs = nxs + 1; end      // transposed: the six (element size, row count) combinations in turn
        dtype = (esz == 2) ? 2 : (esz == 1) ? rnd(2) : (esz == 0) ? (3 + rnd(6)) % 9 : 6;
        if (esz == 0 && dtype == 0) dtype = 3;
        pad = (rnd(5) == 0) ? 2 : ((rnd(6) == 0 && (esz == 2 || esz == 1 || esz == 0) && (dtype <= 2 || dtype >= 7)) ? 3 : 0);
        base = 32'h2000 + rnd(32768);
        if (rnd(3) != 0) base = base & ~63; else if (rnd(2)) base = base & ~7;
        // legal geometry first: small outer blocks, a contiguous row of whole 8-byte units
        for (j = 0; j < 5; j = j + 1) begin ee[j] = 1 + rnd(30); ss[j] = 0; bb[j] = 1; end
        for (j = 0; j < rank; j = j + 1) begin
            bb[j] = 1 + rnd(4);
            ss[j] = (rnd(6) == 0) ? 4 * rnd(40) : 8 * (1 + rnd(40));
            if (rnd(12) == 0) ss[j] = 0 - ss[j];
        end
        ss[rank-1] = 1 << esz;
        ee[rank-1] = 1 + rnd(160);
        bb[rank-1] = (8 * (1 + rnd(8))) >> esz; if (bb[rank-1] == 0) bb[rank-1] = 1;
        bsum = 1; for (j = 0; j < rank; j = j + 1) bsum = bsum * bb[j];
        for (j = 0; j < rank - 1; j = j + 1) if (bsum * (1 << esz) > 1024 && bb[j] > 1) begin bsum = bsum / bb[j]; bb[j] = 1; end
        if (xp) begin
            bb[0] = xrows; bb[1] = (8 * (1 + rnd(4))) >> esz; ss[0] = 8 * (4 + rnd(60)); ss[1] = 1 << esz;
            base = base & ~7; pad = 0; ee[0] = 1 + rnd(60); ee[1] = 8 + rnd(200);
        end
        wlen = 16 + rnd(17);
        // ---- an illegal geometry in one case of eight ----
        cor = (rnd(8) == 0) ? 1 + rnd(11) : 0;
        case (cor)
        1: bb[rnd(rank)] = (rnd(3) == 0) ? 0 : (rnd(2)) ? 257 + rnd(100) : 255 + rnd(3);       // 0, 257..356, 255 / 256 / 257
        2: begin for (j = 0; j < 5; j = j + 1) bb[j] = (rnd(3) == 0) ? 0 : (rnd(3) == 0) ? 65536 : (rnd(2) ? 256 : 1 + rnd(300)); end
        3: ss[rank-1] = 1 << rnd(4);
        4: wlen = 1 + rnd(3);
        5: begin rank = rnd(2) ? 0 : 6 + rnd(2); end
        6: begin dtype = (dtype + 1 + rnd(5)) % 10; pad = 3; end
        7: begin bb[rnd(rank)] = 32'h40000000; end
        8: begin if (xp) bb[0] = 1 + rnd(20); else bb[rank-1] = bb[rank-1] + 1; end
        9: begin for (j = 0; j < rank; j = j + 1) bb[j] = (rnd(2) == 0) ? 256 : (rnd(2) ? 128 : 16 << rnd(4)); end     // several large legal block extents: the element count saturates at 2^20
        11: begin if (rank >= 2) begin bb[0] = 0; bb[1 + rnd(rank - 1)] = (rnd(2)) ? 300 : 65536; end else bb[0] = 0; end     // a zero block followed by an oversize one: the element count stays 0 (saturation flag with p = 0)
        10: begin bb[rnd(rank)] = 256; end                                                                          // a block of exactly 256 (the largest legal one: factor 256)
        default: ;
        endcase
        da = ((slot % 8) * 512) + (rnd(2) ? 0 : 24);
        if (rnd(12) == 0) da = da + 8 * (1 + rnd(7));
        make_desc(da, rank, dtype, esz, pad, base, ee[0], ee[1], ee[2], ee[3], ee[4], ss[0], ss[1], ss[2], ss[3], ss[4],
                  bb[0], bb[1], bb[2], bb[3], bb[4]);
        pulse_cfg(2'd2, 0, win, 0, rnd(200), wlen);
        pulse_cfg(2'd0, slot, win, da, 0, 0);
        settle;
        if (da % 64 == 0) n_tdl = n_tdl + 1; else n_tdw = n_tdw + 1;
        for (j = 0; j < 5; j = j + 1) if (bb[j] > 256) n_big = n_big + 1; else if (bb[j] == 0) n_zero = n_zero + 1;
        for (j = 0; j < 5; j = j + 1) cc[j] = (rnd(5) == 0) ? (rnd(12) - 6) : rnd(ee[j] > 2 ? ee[j] - 1 : 2);
        if (rank >= 1 && rank <= 5)
            cc[rank-1] = xp ? ((8 * rnd(10)) >> esz) : ((rnd(5) == 0) ? (rnd(40) - 12) : (rnd(4) == 0 ? 16 * rnd(4) : rnd(ee[rank-1] > 2 ? ee[rank-1] - 1 : 2)));
        nf_before = nfault[0];
        pulse_cmd(kind == 6 || kind == 7, xp, slot, win, esz, cc[0], cc[1], cc[2], cc[3], cc[4], rnd(25) != 0);
        settle;
        if (rank >= 1 && rank <= 5) n_rank[rank] = n_rank[rank] + 1;
        if (nfault[0] == nf_before) begin
            nf_ok = nf_ok + 1;
            if (xp) n_xok = n_xok + 1;
        end
        if (xp) n_x = n_x + 1; else if (kind == 6 || kind == 7) n_st = n_st + 1; else n_ld = n_ld + 1;
    end
    repeat (8) @(posedge clk);
    if (nfault[0] != nfault[1]) $fatal(1, "faults differ: %0d vs %0d", nfault[0], nfault[1]);
    if (ndone[0] != ndone[1]) $fatal(1, "completions differ: %0d vs %0d", ndone[0], ndone[1]);
    for (i = 0; i < MEMB; i = i + 1)
        if (mem[0][i] !== mem[1][i]) $fatal(1, "memory byte %h differs: %h vs %h", i, mem[0][i], mem[1][i]);
    for (i = 0; i < 256; i = i + 1)
        if (vrf[0][i] !== vrf[1][i]) $fatal(1, "register %0d differs:\n%h\n%h", i, vrf[0][i], vrf[1][i]);
    $display("TXF LOCK PASS seed=%0d line=%0d txf=%0d commands=%0d (loads %0d stores %0d transposed %0d, %0d of them without a fault; ranks 1-5: %0d %0d %0d %0d %0d) tdloads line/word %0d/%0d big-blocks %0d zero-blocks %0d completions=%0d faults=%0d fault-free commands=%0d cycles=%0d",
             SEED, LINE, TXF, NCMD, n_ld, n_st, n_x, n_xok, n_rank[1], n_rank[2], n_rank[3], n_rank[4], n_rank[5], n_tdl, n_tdw, n_big, n_zero, ndone[0], nfault[0], nf_ok, cycle);
    $finish;
end
endmodule
`default_nettype wire
