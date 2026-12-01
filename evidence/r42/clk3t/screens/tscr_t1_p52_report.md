13557 failing of 85889 listed endpoints (slack < 1.5 ns) at 5.2 ns; worst -0.810 ns

| kind | failing | worst slack |
|---|--:|--:|
| reg -> reg | 11910 | -0.810 |
| port -> reg | 1001 | -0.724 |
| port -> port | 440 | -0.801 |
| reg -> port | 206 | -0.798 |

Failing port groups:

| failing | worst slack | start | end |
|--:|--:|---|---|
| 635 | -0.526 | l_in_ready[] | u_core/g_lsu_hybrid.u_lsu |
| 260 | -0.444 | l_in_ready[] | u_core/u_txf |
| 257 | -0.781 | host_wdata[] | l_in_flit[] |
| 148 | -0.801 | host_addr[] | l_in_flit[] |
| 129 | -0.798 | u_core/u_txf | l_in_flit[] |
| 96 | -0.430 | cache_maint_valid | g_home_pipe.u_home_pipe |
| 63 | -0.443 | g_home_pipe.u_home_pipe | l_in_flit[] |
| 35 | -0.616 | host_be[] | l_in_flit[] |
| 11 | -0.636 | u_core/g_lsu_hybrid.u_lsu | l_in_flit[] |
| 5 | -0.724 | imem_data[] | u_core/(core own) |
| 5 | -0.156 | l_out_flit[] | g_home_pipe.u_home_pipe |
| 1 | -0.496 | u_core/u_txf | core_idle |
| 1 | -0.127 | u_cni | host_rsp_data[] |
| 1 | -0.067 | g_home_pipe.u_home_pipe | cache_maint_ready |

Largest failing register families:

| failing | worst slack | start | end |
|--:|--:|---|---|
| 1052 | -0.810 | u_core/g_vrf_banked.x_vb_f_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 881 | -0.660 | u_core/u_txf/t_ps_reg[] | u_core/u_txf/vw_data_reg[] |
| 876 | -0.763 | u_core/w_en_reg | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/vld_reg[][] |
| 512 | -0.643 | u_core/u_txf/ls_v_reg[] | u_core/u_txf/sr_data_reg[] |
| 411 | -0.804 | u_core/x_sa_q_c_reg[] | u_core/f_pc_reg[][] |
| 351 | -0.551 | u_core/u_txf/ls_v_reg[] | u_core/u_txf/g_rqreg.rq_d_reg[] |
| 233 | -0.315 | u_core/u_txf/ls_v_reg[] | u_core/u_txf/sr_next_reg[] |
| 231 | -0.509 | u_core/x_sa_q_c_reg[] | u_core/sb_s_reg[] |
| 229 | -0.743 | u_core/u_mtx/g_seq0.r_k_reg[] | u_core/u_mtx/g_mac[].g_oreg.o_a_reg[] |
| 186 | -0.802 | u_cni/g_std.rsp_tag_reg[]_replica | u_core/g_lsu_hybrid.u_lsu/slow/g_unit[].u/lane_rdata_reg[][] |
| 152 | -0.549 | u_core/x_rctx_reg[]__0 | u_core/u_bar/done_epoch_reg[][] |
| 150 | -0.412 | u_core/x_sa_q_c_reg[] | u_core/pc_reg[][] |
| 146 | -0.803 | u_core/x_sa_q_c_reg[] | u_core/f_detail_reg[][] |
| 144 | -0.180 | u_core/g_vrf_banked.of_d1_reg[] | u_core/u_valu/q_pu_reg[]/DSP_OUTPUT_INST |
| 140 | -0.418 | u_core/x_sa_q_c_reg[] | u_core/sb_v_reg[] |
| 136 | -0.806 | u_core/g_vrf_banked.x_va_f_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
