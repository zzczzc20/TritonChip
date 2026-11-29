6658 failing of 74448 listed endpoints (slack < 1.5 ns) at 5.6 ns; worst -0.574 ns

| kind | failing | worst slack |
|---|--:|--:|
| reg -> reg | 5982 | -0.574 |
| port -> port | 516 | -0.459 |
| port -> reg | 108 | -0.532 |
| reg -> port | 52 | -0.517 |

Failing port groups:

| failing | worst slack | start | end |
|--:|--:|---|---|
| 341 | -0.387 | host_wdata[] | l_in_flit[] |
| 130 | -0.459 | host_addr[] | l_in_flit[] |
| 80 | -0.108 | l_in_ready[] | u_core/u_txf |
| 45 | -0.400 | host_be[] | l_in_flit[] |
| 31 | -0.150 | g_home_pipe.u_home_pipe | l_in_flit[] |
| 22 | -0.094 | l_in_ready[] | u_core/g_lsu_hybrid.u_lsu |
| 18 | -0.371 | u_core/g_lsu_hybrid.u_lsu | l_in_flit[] |
| 4 | -0.532 | imem_data[] | u_core/(core own) |
| 2 | -0.315 | cache_maint_size[] | g_home_pipe.u_home_pipe |
| 1 | -0.517 | g_home_pipe.u_home_pipe | cache_maint_ready |
| 1 | -0.175 | u_core/u_txf | core_idle |
| 1 | -0.149 | u_cni | host_rsp_valid |

Largest failing register families:

| failing | worst slack | start | end |
|--:|--:|---|---|
| 757 | -0.563 | u_core/g_vrf_banked.x_vb_f_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 295 | -0.561 | g_home_pipe.u_home_pipe/fu_t_reg_rep[] | g_home_pipe.u_home_pipe/fu_amo_q_reg[] |
| 262 | -0.487 | u_core/x_sa_fw_c_reg | u_core/pc_reg[][] |
| 261 | -0.571 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] | u_core/w_vdata_reg[] |
| 222 | -0.566 | u_core/x_fpctl_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 209 | -0.392 | u_core/x_sa_fw_c_reg | u_core/sb_s_reg[] |
| 168 | -0.399 | u_core/x_sa_fw_c_reg | u_core/u_bar/done_epoch_reg[][] |
| 124 | -0.526 | u_core/u_mtx/g_seq0.r_row_reg[] | u_core/u_mtx/g_mac[].g_oreg.o_c_reg[] |
| 119 | -0.273 | u_core/x_sa_fw_c_reg | u_core/sb_v_reg[] |
| 117 | -0.530 | u_core/g_vrf_banked.x_va_f_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 101 | -0.452 | g_home_pipe.u_home_pipe/ms_state_reg[][] | g_home_pipe.u_home_pipe/v_bits_reg[] |
| 87 | -0.393 | g_home_pipe.u_home_pipe/ms_state_reg[][] | g_home_pipe.u_home_pipe/cl_bits_reg[] |
| 85 | -0.510 | g_home_pipe.u_home_pipe/m_index_reg[]_rep__1 | g_home_pipe.u_home_pipe/v_bits_reg[] |
| 78 | -0.045 | u_core/g_vrf_banked.of_d1_reg[] | u_core/u_valu/q_pu_reg[]__0/DSP_OUTPUT_INST |
| 77 | -0.566 | u_core/u_vfpu/g_fcvt[].g_2.g_ok.u_cvt/p0_and_6630_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 76 | -0.312 | g_home_pipe.u_home_pipe/wbq_addr_reg[][] | g_home_pipe.u_home_pipe/ms_state_reg[][] |
