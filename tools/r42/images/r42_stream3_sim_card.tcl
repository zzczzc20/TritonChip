# BENCH VARIANT of r42_stream3_sim_lat23_rdy.tcl with the memory stand-in calibrated to the U280 card under the gemv4
# image (doc/r42_gemv_decode.md, "The memory stand-in calibrated to the card"): a read answers after 28 cycles, in
# request order; the port takes a read every 2.0 cycles (16 reads in flight over the 33-cycle round trip the
# SmartConnect of the link allows); a read to another HBM pseudo-channel waits 16 cycles after the read before it.
# Use it to project a memory-bound kernel onto the card; within about 7 % of the card for the own-outlet layout.
# R42 stream: the R41 run-2 simulation image (r41_run2_sim.tcl, copied unchanged below) plus MTX_GEMV 2: the
# matrix-vector opcode m.mmv.dp.async and the matrix stream (tnca_tensor MTX_STREAM, profile core-r42-stream).
# R41 G4 run-2 candidate image, frozen 2026-10-29 (not linked; the lead starts the link). Four Role Contexts
# (profile core-vrf-sync-v5-x8-g2c4-dp) and G2's other cuts; G4's one-lane path (G4_DESIGN.md section 8:
# hybrid line LSU, pipelined line home, full-line stores without fill, pipelined outlets, striped HBM);
# section 9.6: the line-wide tensor transfer engine with the transposed-load line buffer (TENSOR_LINE 1),
# chained home fills (HOME_LINE_PIPE 2), 64 lines in flight per core and per home (LINE_SLOTS, HOME_MSHR_N
# 64), 512-bit outlets with 32 IDs (AXI_DATA_W 512, AXI_OUT_N 32) and one word-path LSU unit (LSU_INFLIGHT 1,
# for SLR0 packing); G2's FMA_IMPL 1 and shared MAC lane (MAC_DP 1, MAC_CUTS 29 = 0b11101) and K8's
# registered matrix operand capture (MTX_VRF_REG 1).
set TNCA_IMAGE_PARAMS [dict create AXI_DATA_W 512 AXI_ID_W 5 AXI_LINE_LUTRAM 1 BAR_EPOCH_W 38 BAR_N 8 BAR_W 3 AXI_OUT_N 32 CACHE_MAINTENANCE 1 CODE_LINK_STAGES 2 DCO_LOCAL_REPLICAS 1 DCO_REGISTERED_RANGES 1 DCO_REGISTER_WRITES 1 DCO_TLW_PIPE_STAGES 2 DISPATCH_STAGES 2 FE_NOBUBBLE 1 FPU_OVERLAP 1 HAS_ATOMICS 1 HAS_SFU 1 HAS_SYS_ATOMICS 0 HAS_TENSOR_XPOSE 2 LINK_STAGES 2 LSU_INFLIGHT 1 MEMORY_CONTROLS 1 MEM_HOME_STAGES 2 MEM_PORTS 3 MTX_ABUF 1 PHYS_ADDR_W 35 NOC_LINK_STAGES 2 NUCA_CACHE_DATA_PIPELINE 1 NUCA_REGISTER_VICTIM_RANK 1 NUCA_REGISTER_VICTIM_SELECT 1 NUCA_SHARED_DATA_READ 2 NUM_RCTX 4 RCTX_SWITCH 2 RCTX_W 2 PHYS_VREGS 256 PHYS_W 8 RPAIR 1 RSLICE 1 SETS 32 SET_W 5 USE_BANKED_VRF 1 VREGS_PER_RCTX 64 VRF_BYPASS 1 VRF_PREFETCH 1 WAYS 8 WAY_W 3 HYBRID_LSU 1 HOME_BACKGROUND_READS 1 HOME_LINE_WRITE_NOFILL 1 HOME_LINE_PIPE 3 HOME_HASH 1 HOME_MSHR_N 64 LINE_SLOTS 64 AXI_PIPELINED_ISSUE 1 TENSOR_LINE 1 FMA_IMPL 1 MAC_DP 1 MTX_GEMV 2 MAC_CUTS 29 MTX_VRF_REG 1 TB_AXI_LATENCY 28 TB_AXI_LATENCY_STEP 0 TB_AXI_JITTER 1 TB_AXI_AR_READY_ABOVE -1 TB_AXI_ORDERED 1 TB_AXI_GAP_X16 32 TB_AXI_CHANNEL_GAP_X16 256]
