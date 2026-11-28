9048 failing of 86236 listed endpoints (slack < 1.5 ns) at 5.6 ns; worst -1.455 ns

| kind | failing | worst slack |
|---|--:|--:|
| reg -> reg | 7090 | -1.183 |
| port -> reg | 1244 | -1.072 |
| reg -> port | 649 | -1.455 |
| port -> port | 65 | -0.785 |

Failing port groups:

| failing | worst slack | start | end |
|--:|--:|---|---|
| 767 | -0.778 | tmu_wr_ready | g_home_pipe.u_home_pipe |
| 510 | -1.066 | u_core/g_lsu_hybrid.u_lsu | l_in_flit[] |
| 158 | -0.279 | l_in_ready[] | u_core/u_txf |
| 128 | -0.541 | launch_valid | u_core/u_mtx |
| 97 | -0.466 | g_home_pipe.u_home_pipe | l_in_flit[] |
| 96 | -0.412 | launch_valid | u_core/u_txf |
| 66 | -0.393 | rst_n | u_core/g_lsu_hybrid.u_lsu |
| 33 | -0.755 | host_wdata[] | l_in_flit[] |
| 29 | -1.455 | g_home_pipe.u_home_pipe | mem_req_addr[] |
| 21 | -0.785 | host_addr[] | l_in_flit[] |
| 14 | -0.391 | l_in_ready[] | u_core/g_lsu_hybrid.u_lsu |
| 11 | -0.529 | host_be[] | l_in_flit[] |
| 8 | -0.289 | launch_valid | u_core/(core own) |
| 6 | -0.498 | g_home_pipe.u_home_pipe | mem_req_tag[] |
| 5 | -0.265 | g_home_pipe.u_home_pipe | mem_req_wdata[] |
| 3 | -1.072 | imem_data[] | u_core/(core own) |
| 2 | -0.201 | cache_maint_size[] | g_home_pipe.u_home_pipe |
| 2 | -0.078 | rst_n | u_core/(core own) |
| 1 | -0.408 | g_home_pipe.u_home_pipe | mem_req_valid |
| 1 | -0.390 | u_core/u_txf | core_idle |

Largest failing register families:

| failing | worst slack | start | end |
|--:|--:|---|---|
| 579 | -0.930 | u_core/w_sdata_reg[] | u_core/u_bar/done_epoch_reg[][] |
| 315 | -0.486 | u_core/u_txf/t_unit_reg[] | u_core/u_txf/g_rqreg.rq_d_reg[] |
| 226 | -0.467 | u_core/w_sdata_reg[] | u_core/pc_reg[][] |
| 200 | -0.853 | g_home_pipe.u_home_pipe/fu_t_reg_rep[]_rep__0 | g_home_pipe.u_home_pipe/dbyp_line_reg[] |
| 195 | -0.435 | u_core/g_vrf_banked.x_va_f_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_na.g_c0.pq_reg[] |
| 192 | -0.840 | g_home_pipe.u_home_pipe/rq_v_reg[] | g_home_pipe.u_home_pipe/g_tag[].read_tag_reg[] |
| 176 | -0.889 | u_core/w_sdata_reg[] | u_core/w_vdata_reg[] |
| 169 | -0.724 | u_core/w_sdata_reg[] | u_core/u_mtx/g_mac[].g_oreg.o_c_reg[] |
| 156 | -0.284 | u_core/u_txf/vw_rctx_reg[] | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/vld_reg[][] |
| 155 | -0.985 | u_core/g_vrf_banked.x_vb_f_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 155 | -0.709 | u_core/g_vrf_banked.x_vb_f_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_na.g_c0.pq_reg[] |
| 142 | -0.478 | u_core/x_rctx_reg[]__0_rep__2 | u_core/u_bar/slp_epoch_reg[][] |
| 138 | -0.254 | u_core/x_rctx_reg[]__0_rep__2 | u_core/f_pc_reg[][] |
| 134 | -0.646 | u_core/w_sdata_reg[] | u_core/u_mtx/g_mac[].g_oreg.o_a_reg[] |
| 88 | -0.607 | u_core/x_major_reg[] | u_core/u_vfpu/acc_reg[][] |
| 81 | -0.420 | u_core/x_rctx_reg[]__0_rep__2 | u_core/f_detail_reg[][] |
