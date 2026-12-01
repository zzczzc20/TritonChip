11370 failing of 90535 listed endpoints (slack < 1.5 ns) at 5.2 ns; worst -0.798 ns

| kind | failing | worst slack |
|---|--:|--:|
| reg -> reg | 10554 | -0.798 |
| port -> port | 574 | -0.793 |
| port -> reg | 222 | -0.791 |
| reg -> port | 20 | -0.580 |

Failing port groups:

| failing | worst slack | start | end |
|--:|--:|---|---|
| 371 | -0.774 | host_wdata[] | l_in_flit[] |
| 162 | -0.793 | host_addr[] | l_in_flit[] |
| 159 | -0.653 | l_in_ready[] | u_core/u_txf |
| 41 | -0.632 | host_be[] | l_in_flit[] |
| 22 | -0.091 | l_in_ready[] | u_core/g_lsu_hybrid.u_lsu |
| 20 | -0.189 | l_out_flit[] | g_home_pipe.u_home_pipe |
| 18 | -0.121 | cache_maint_valid | g_home_pipe.u_home_pipe |
| 12 | -0.331 | g_home_pipe.u_home_pipe | l_in_flit[] |
| 4 | -0.580 | u_core/u_txf | l_in_flit[] |
| 3 | -0.791 | imem_data[] | u_core/(core own) |
| 2 | -0.172 | u_core/g_lsu_hybrid.u_lsu | l_in_flit[] |
| 1 | -0.528 | u_core/u_txf | core_idle |
| 1 | -0.088 | g_home_pipe.u_home_pipe | cache_maint_ready |

Largest failing register families:

| failing | worst slack | start | end |
|--:|--:|---|---|
| 1030 | -0.797 | u_core/g_vrf_banked.x_vb_f_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 576 | -0.709 | u_core/u_txf/t_unit_reg[] | u_core/u_txf/vw_data_reg[] |
| 446 | -0.473 | u_core/u_txf/t_i0_reg[] | u_core/u_txf/sr_data_reg[] |
| 360 | -0.410 | u_core/x_func_reg[] | u_core/u_vfpu/g_sfu.u_sfu/g_slice[].u_serial/src_reg[][] |
| 272 | -0.429 | u_core/w_class_reg[] | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/vld_reg[][] |
| 256 | -0.703 | u_core/sb_v_reg[] | u_core/pc_reg[][] |
| 254 | -0.656 | u_core/tp_base_reg[][] | u_core/sb_v_reg[] |
| 228 | -0.461 | g_home_pipe.u_home_pipe/ms_state_reg[][] | g_home_pipe.u_home_pipe/s3_wdata_reg[] |
| 204 | -0.786 | u_core/w_sdata_m_reg[] | u_core/w_vdata_reg[] |
| 190 | -0.432 | g_home_pipe.u_home_pipe/rq_v_reg[] | g_home_pipe.u_home_pipe/g_tag[].read_tag_reg[] |
| 173 | -0.534 | u_core/u_mtx/g_seq0.mm_reg[] | u_core/u_mtx/g_mac[].g_oreg.o_a_reg[] |
| 170 | -0.711 | u_core/w_sdata_m_reg[] | u_core/u_mtx/g_mac[].g_oreg.o_c_reg[] |
| 157 | -0.356 | u_core/tp_base_reg[][] | u_core/sb_s_reg[] |
| 151 | -0.758 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] | u_core/w_vdata_reg[] |
| 150 | -0.317 | u_core/u_txf/t_i0_reg[] | u_core/u_txf/sr_next_reg[] |
| 139 | -0.776 | u_core/x_fpctl_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
