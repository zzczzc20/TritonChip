4152 failing of 53966 listed endpoints (slack < 1.5 ns) at 6.2 ns; worst -0.841 ns

| kind | failing | worst slack |
|---|--:|--:|
| reg -> reg | 3226 | -0.640 |
| port -> reg | 511 | -0.595 |
| reg -> port | 224 | -0.841 |
| port -> port | 191 | -0.665 |

Failing port groups:

| failing | worst slack | start | end |
|--:|--:|---|---|
| 348 | -0.542 | l_in_ready[] | u_core/u_txf |
| 158 | -0.554 | u_core/g_lsu_hybrid.u_lsu | l_in_flit[] |
| 97 | -0.534 | host_addr[] | l_in_flit[] |
| 97 | -0.459 | l_in_ready[] | u_core/g_lsu_hybrid.u_lsu |
| 80 | -0.665 | host_wdata[] | l_in_flit[] |
| 49 | -0.130 | tmu_wr_ready | g_home_pipe.u_home_pipe |
| 29 | -0.841 | g_home_pipe.u_home_pipe | mem_req_addr[] |
| 24 | -0.446 | u_core/u_txf | l_in_flit[] |
| 14 | -0.402 | host_be[] | l_in_flit[] |
| 14 | -0.122 | launch_valid | u_core/u_mtx |
| 9 | -0.354 | g_host_mux.u_host | l_in_flit[] |
| 3 | -0.595 | imem_data[] | u_core/(core own) |
| 2 | -0.220 | g_home_pipe.u_home_pipe | mem_req_tag[] |
| 1 | -0.193 | g_home_pipe.u_home_pipe | mem_req_valid |
| 1 | -0.133 | u_core/g_lsu_hybrid.u_lsu | core_idle |

Largest failing register families:

| failing | worst slack | start | end |
|--:|--:|---|---|
| 505 | -0.482 | u_core/g_vrf_banked.x_vb_f_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 196 | -0.427 | u_core/g_lsu_hybrid.u_lsu/fast/valid_reg[] | u_core/pc_reg[][] |
| 176 | -0.375 | u_core/x_sa_fw_reg | u_core/sb_v_reg[] |
| 136 | -0.494 | g_home_pipe.u_home_pipe/ms_state_reg[][] | g_home_pipe.u_home_pipe/ms_state_reg[][] |
| 134 | -0.418 | u_core/g_vrf_banked.x_va_f_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 122 | -0.438 | u_core/x_sa_fw_reg | u_core/sb_s_reg[] |
| 90 | -0.186 | u_core/u_txf/t_ps_reg[] | u_core/u_txf/vw_data_reg[] |
| 81 | -0.501 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] | u_core/w_vdata_reg[] |
| 79 | -0.411 | g_home_pipe.u_home_pipe/ms_state_reg[][] | g_home_pipe.u_home_pipe/d_bits_reg[] |
| 78 | -0.246 | g_home_pipe.u_home_pipe/rq_v_reg[] | g_home_pipe.u_home_pipe/g_tag[].read_tag_reg[] |
| 65 | -0.369 | g_home_pipe.u_home_pipe/fu_t_reg_rep[] | g_home_pipe.u_home_pipe/fu_amo_q_reg[] |
| 64 | -0.474 | u_core/x_fpctl_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 64 | -0.445 | u_core/u_txf/t_ps_reg[] | u_core/u_txf/t_P0_reg[] |
| 64 | -0.339 | u_core/u_txf/t_ps_reg[] | u_core/u_txf/t_i2_reg[] |
| 64 | -0.292 | u_core/u_txf/t_ps_reg[] | u_core/u_txf/t_i1_reg[] |
| 61 | -0.526 | u_core/g_vrf_banked.pf_tag_reg[]_rep__3 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/s1_vld_reg[] |
