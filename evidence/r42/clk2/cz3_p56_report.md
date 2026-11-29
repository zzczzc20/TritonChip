7675 failing of 77155 listed endpoints (slack < 1.5 ns) at 5.6 ns; worst -0.483 ns

| kind | failing | worst slack |
|---|--:|--:|
| reg -> reg | 6200 | -0.483 |
| port -> reg | 933 | -0.466 |
| port -> port | 526 | -0.482 |
| reg -> port | 16 | -0.469 |

Failing port groups:

| failing | worst slack | start | end |
|--:|--:|---|---|
| 927 | -0.428 | l_in_ready[] | u_core/g_lsu_hybrid.u_lsu |
| 283 | -0.480 | host_wdata[] | l_in_flit[] |
| 207 | -0.482 | host_addr[] | l_in_flit[] |
| 35 | -0.344 | host_be[] | l_in_flit[] |
| 15 | -0.277 | u_core/g_lsu_hybrid.u_lsu | l_in_flit[] |
| 5 | -0.466 | imem_data[] | u_core/(core own) |
| 1 | -0.469 | u_core/u_vfpu | core_idle |
| 1 | -0.219 | cache_maint_size[] | g_home_pipe.u_home_pipe |
| 1 | -0.128 | mem_rsp_valid | cache_maint_ready |

Largest failing register families:

| failing | worst slack | start | end |
|--:|--:|---|---|
| 512 | -0.348 | u_core/x_major_reg[] | u_core/u_vfpu/g_sfu.u_sfu/g_slice[].u_serial/src_reg[][] |
| 457 | -0.445 | u_core/u_txf/t_i3_reg[] | u_core/u_txf/sr_data_reg[] |
| 422 | -0.479 | u_core/x_fpctl_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 417 | -0.448 | u_core/g_vrf_banked.x_vb_f_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 212 | -0.465 | g_home_pipe.u_home_pipe/fu_t_reg_rep[] | g_home_pipe.u_home_pipe/fu_amo_q_reg[] |
| 171 | -0.410 | u_core/x_major_reg[] | u_core/u_vfpu/acc_reg[][] |
| 136 | -0.483 | u_core/g_vrf_banked.of_d1_reg[] | u_core/w_vdata_reg[] |
| 122 | -0.181 | u_core/slice_k_reg[] | u_core/u_bar/done_epoch_reg[][] |
| 87 | -0.463 | u_core/u_vfpu/g_fcvt[].g_2.g_ok.u_cvt/p0_and_6630_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 84 | -0.268 | u_core/slice_k_reg[] | u_core/sb_s_reg[] |
| 80 | -0.471 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] | u_core/w_vdata_reg[] |
| 69 | -0.454 | u_core/w_sdata_m_reg[] | u_core/u_mtx/g_mac[].g_oreg.o_c_reg[] |
| 67 | -0.471 | u_core/g_vrf_banked.of_d0_reg[] | u_core/w_vdata_reg[] |
| 64 | -0.379 | u_core/u_txf/t_unit_reg[] | u_core/u_txf/t_i0_reg[] |
| 64 | -0.306 | u_core/u_txf/t_unit_reg[] | u_core/u_txf/g_line_port.xf_e_reg[][] |
| 64 | -0.154 | u_core/slice_k_reg[] | u_core/perf_issued_reg[] |
