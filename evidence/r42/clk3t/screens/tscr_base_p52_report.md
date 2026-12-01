11394 failing of 95945 listed endpoints (slack < 1.5 ns) at 5.2 ns; worst -0.805 ns

| kind | failing | worst slack |
|---|--:|--:|
| reg -> reg | 10618 | -0.805 |
| port -> port | 586 | -0.779 |
| port -> reg | 183 | -0.770 |
| reg -> port | 7 | -0.799 |

Failing port groups:

| failing | worst slack | start | end |
|--:|--:|---|---|
| 385 | -0.769 | host_wdata[] | l_in_flit[] |
| 156 | -0.779 | host_addr[] | l_in_flit[] |
| 127 | -0.193 | l_in_ready[] | u_core/u_txf |
| 44 | -0.195 | l_in_ready[] | u_core/g_lsu_hybrid.u_lsu |
| 43 | -0.763 | host_be[] | l_in_flit[] |
| 7 | -0.164 | l_out_flit[] | g_home_pipe.u_home_pipe |
| 4 | -0.252 | u_core/g_lsu_hybrid.u_lsu | l_in_flit[] |
| 3 | -0.770 | imem_data[] | u_core/(core own) |
| 2 | -0.002 | l_out_valid[] | g_home_pipe.u_home_pipe |
| 1 | -0.799 | g_home_pipe.u_home_pipe | cache_maint_ready |
| 1 | -0.689 | u_core/u_txf | core_idle |
| 1 | -0.034 | g_host_mux.u_host | host_rsp_data[] |
| 1 | -0.028 | host_we | l_in_flit[] |
| 1 | -0.006 | l_in_ready[] | host_ready |

Largest failing register families:

| failing | worst slack | start | end |
|--:|--:|---|---|
| 1100 | -0.805 | u_core/g_vrf_banked.x_vb_f_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 610 | -0.537 | u_core/u_txf/vw_rctx_reg[] | u_core/u_txf/vw_data_reg[] |
| 405 | -0.355 | u_core/x_func_reg[] | u_core/u_vfpu/g_sfu.u_sfu/g_slice[].u_serial/src_reg[][] |
| 230 | -0.480 | u_core/g_lsu_hybrid.u_lsu/fast/valid_reg[] | u_core/sb_s_reg[] |
| 196 | -0.592 | u_core/g_lsu_hybrid.u_lsu/fast/valid_reg[] | u_core/pc_reg[][] |
| 192 | -0.612 | u_core/g_vrf_banked.of_d1_reg[] | u_core/u_valu/q_pu_reg[]__0/DSP_OUTPUT_INST |
| 192 | -0.451 | u_core/w_class_reg[] | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/vld_reg[][] |
| 183 | -0.801 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] | u_core/w_vdata_reg[] |
| 180 | -0.656 | g_home_pipe.u_home_pipe/ms_state_reg[][] | g_home_pipe.u_home_pipe/d_bits_reg[] |
| 157 | -0.522 | u_cni/rsp_tag_reg[] | u_core/g_lsu_hybrid.u_lsu/slow/g_unit[].u/lane_rdata_reg[][] |
| 153 | -0.516 | g_home_pipe.u_home_pipe/s3_aop_reg[]_rep__11 | g_home_pipe.u_home_pipe/g_tag[].read_tag_reg[] |
| 145 | -0.805 | u_core/u_mtx/g_seq0.st_reg[] | u_core/w_vdata_reg[] |
| 144 | -0.647 | u_core/g_vrf_banked.of_d0_reg[] | u_core/u_valu/q_pu_reg[]__0/DSP_OUTPUT_INST |
| 144 | -0.604 | u_core/g_vrf_banked.of_d1_reg[] | u_core/u_valu/q_pu_reg[]/DSP_OUTPUT_INST |
| 144 | -0.272 | u_core/g_vrf_banked.of_d0_reg[] | u_core/u_valu/q_pu_reg[]/DSP_OUTPUT_INST |
| 140 | -0.598 | u_core/u_mtx/g_seq0.st_reg[] | u_core/u_mtx/g_mac[].g_oreg.o_c_reg[] |
