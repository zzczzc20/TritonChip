17359 failing of 84644 listed endpoints (slack < 1.5 ns) at 5.6 ns; worst -1.469 ns

| kind | failing | worst slack |
|---|--:|--:|
| reg -> reg | 14931 | -1.263 |
| port -> reg | 1588 | -1.027 |
| reg -> port | 641 | -1.469 |
| port -> port | 199 | -1.043 |

Failing port groups:

| failing | worst slack | start | end |
|--:|--:|---|---|
| 608 | -0.657 | launch_valid | u_core/u_mtx |
| 360 | -1.127 | u_core/g_lsu_hybrid.u_lsu | l_in_flit[] |
| 262 | -0.734 | l_in_ready[] | u_core/u_txf |
| 217 | -0.551 | rst_n | u_core/u_txf |
| 205 | -0.627 | g_home_pipe.u_home_pipe | mem_req_wdata[] |
| 201 | -0.462 | rst_n | u_core/(core own) |
| 186 | -0.652 | l_in_ready[] | u_core/g_lsu_hybrid.u_lsu |
| 123 | -1.043 | host_addr[] | l_in_flit[] |
| 67 | -0.361 | tmu_wr_ready | g_home_pipe.u_home_pipe |
| 53 | -0.862 | host_wdata[] | l_in_flit[] |
| 31 | -0.389 | launch_valid | u_core/u_txf |
| 29 | -1.469 | g_home_pipe.u_home_pipe | mem_req_addr[] |
| 23 | -0.686 | host_be[] | l_in_flit[] |
| 21 | -0.735 | u_core/u_txf | l_in_flit[] |
| 18 | -0.458 | g_host_mux.u_host | host_rsp_data[] |
| 10 | -1.027 | imem_data[] | u_core/(core own) |
| 6 | -1.072 | g_home_pipe.u_home_pipe | mem_req_tag[] |
| 5 | -0.294 | l_out_flit[] | g_home_pipe.u_home_pipe |
| 1 | -0.498 | g_home_pipe.u_home_pipe | mem_req_valid |
| 1 | -0.100 | u_core/u_txf | core_idle |

Largest failing register families:

| failing | worst slack | start | end |
|--:|--:|---|---|
| 535 | -0.840 | u_core/slice_k_reg[] | u_core/u_bar/done_epoch_reg[][] |
| 512 | -0.925 | u_core/u_txf/t_unit_reg[] | u_core/u_txf/vw_data_reg[] |
| 512 | -0.670 | g_home_pipe.u_home_pipe/ms_state_reg[][] | g_home_pipe.u_home_pipe/s3_wdata_reg[] |
| 475 | -1.072 | u_core/g_vrf_banked.x_va_f_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 454 | -1.107 | u_core/g_vrf_banked.x_vb_f_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 394 | -0.639 | u_core/x_rctx_reg[]__0_rep | u_core/f_pc_reg[][] |
| 376 | -1.187 | u_cni/rsp_tag_reg[] | u_core/g_lsu_hybrid.u_lsu/slow/g_unit[].u/lane_rdata_reg[][] |
| 371 | -0.909 | u_core/u_txf/t_i1_reg[] | u_core/u_txf/sr_data_reg[] |
| 294 | -0.863 | g_home_pipe.u_home_pipe/fu_t_reg_rep[] | g_home_pipe.u_home_pipe/fu_amo_q_reg[] |
| 288 | -1.128 | u_core/x_fpctl_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 256 | -0.749 | u_core/x_rctx_reg[]__0_rep | u_core/pc_reg[][] |
| 253 | -1.248 | g_home_pipe.u_home_pipe/ms_state_reg[][] | g_home_pipe.u_home_pipe/ms_state_reg[][] |
| 246 | -1.154 | g_home_pipe.u_home_pipe/ms_state_reg[][] | g_home_pipe.u_home_pipe/d_bits_reg[] |
| 244 | -0.739 | u_core/x_sb_q_reg[] | u_core/u_mtx/g_mac[].g_oreg.o_c_reg[] |
| 240 | -0.570 | u_core/u_txf/vw_rctx_reg[] | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/vld_reg[][] |
| 224 | -1.031 | g_home_pipe.u_home_pipe/ms_state_reg[][] | g_home_pipe.u_home_pipe/v_bits_reg[] |
