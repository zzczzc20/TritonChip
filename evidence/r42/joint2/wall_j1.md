| unit | base: failing / >5.6 / >5.9 / worst | joint: failing / >5.6 / >5.9 / worst |
|---|---|---|
| (tile own) | 593 / 527 / 30 / -0.80 | 626 / 480 / 0 / -0.70 |
| u_core/(core own) | 1381 / 575 / 138 / -0.81 | 1103 / 144 / 0 / -0.63 |
| u_core/u_vfpu | 2598 / 1262 / 142 / -0.81 | 963 / 58 / 0 / -0.52 |
| u_core/g_vrf_banked.u_vrf | 519 / 227 / 23 / -0.80 | 332 / 34 / 0 / -0.48 |
| g_home_pipe.u_home_pipe | 1847 / 139 / 15 / -0.80 | 804 / 26 / 0 / -0.54 |
| u_core/u_mtx | 543 / 16 / 0 / -0.60 | 593 / 19 / 0 / -0.54 |
| u_core/g_lsu_hybrid.u_lsu | 851 / 174 / 13 / -0.77 | 3423 / 18 / 0 / -0.55 |
| u_core/u_txf | 2148 / 372 / 7 / -0.79 | 970 / 16 / 0 / -0.58 |
| u_core/u_prf | 0 / 0 / 0 / +0.63 | 0 / 0 / 0 / +0.60 |
| u_core/u_mul | 0 / 0 / 0 / +0.39 | 1 / 0 / 0 / -0.03 |
| u_core/u_bar | 0 / 0 / 0 / +0.17 | 91 / 0 / 0 / -0.37 |
| g_host_mux.u_host | 0 / 0 / 0 / +1.18 | - |
| u_core/u_valu | 850 / 202 / 0 / -0.67 | 271 / 0 / 0 / -0.39 |
| u_core/u_srf | 64 / 8 / 0 / -0.46 | 9 / 0 / 0 / -0.17 |

Top families of joint: endpoints with a path above 5.6 ns (slack < -0.4)

| endpoints | worst slack | levels | logic share | start | end |
|--:|--:|--:|--:|---|---|
| 257 | -0.700 | 3 | 51% | host_wdata[] | l_in_flit[] |
| 186 | -0.698 | 5 | 30% | host_addr[] | l_in_flit[] |
| 34 | -0.657 | 3 | 48% | host_be[] | l_in_flit[] |
| 31 | -0.516 | 13 | 22% | u_core/u_vfpu/acc_reg[][] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 24 | -0.521 | 14 | 24% | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] | u_core/w_vdata_reg[] |
| 20 | -0.536 | 15 | 25% | g_home_pipe.u_home_pipe/wbq_addr_reg[][] | g_home_pipe.u_home_pipe/g_mreg.o_addr_reg[] |
| 18 | -0.477 | 18 | 29% | u_core/r_rctx_reg[]__1_rep | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/s1_vld_reg[] |
| 16 | -0.456 | 14 | 28% | u_core/u_mtx/g_seq0.kk_reg[] | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/s1_byp_mask_reg[] |
| 14 | -0.525 | 15 | 18% | u_core/x_valu_imm_reg | u_core/w_vdata_reg[] |
| 10 | -0.497 | 11 | 17% | u_core/w_sdata_m_reg[] | u_core/w_vdata_reg[] |
| 9 | -0.554 | 9 | 16% | u_core/u_valu/q_gt_reg[] | u_core/w_sdata_reg[] |
| 9 | -0.504 | 13 | 19% | u_core/x_imm_reg[] | u_core/w_vdata_reg[] |
| 9 | -0.535 | 2 | 5% | u_core/u_mtx/g_seq0.direct_w_reg | u_core/u_mtx/u_acc/g_vwr_pre.woh_q_reg[] |
| 8 | -0.529 | 14 | 26% | u_core/u_txf/ls_v_reg[] | u_core/u_txf/cm_cnt_reg[][] |
| 8 | -0.527 | 10 | 17% | u_core/u_mtx/g_seq0.r_k_reg[] | u_core/u_mtx/g_mac[].g_oreg.o_a_reg[] |
| 8 | -0.487 | 20 | 30% | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] |
| 7 | -0.584 | 9 | 15% | u_core/u_valu/q_gt_reg[] | u_core/w_sdata_l_reg[] |
| 7 | -0.579 | 9 | 16% | u_core/g_vrf_banked.x_vb_q_reg[] | u_core/w_vdata_reg[] |
| 7 | -0.532 | 8 | 14% | u_core/u_valu/q_gt_reg[] | u_core/w_vdata_reg[] |
| 7 | -0.517 | 8 | 14% | u_core/x_func_reg[] | u_core/w_vdata_reg[] |
| 6 | -0.513 | 9 | 16% | u_core/u_valu/q_gt_reg[] | u_core/w_s_data_reg[] |
| 5 | -0.510 | 9 | 16% | u_core/u_valu/q_gt_reg[] | u_core/w_sdata_c_reg[] |
| 5 | -0.509 | 12 | 16% | u_core/x_imm_reg[] | u_core/w_sdata_c_reg[] |
| 5 | -0.477 | 12 | 17% | u_core/x_imm_reg[] | u_core/w_sdata_v_reg[] |
| 5 | -0.478 | 10 | 18% | u_core/g_vrf_banked.x_vb_f_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 4 | -0.519 | 11 | 16% | u_core/x_imm_reg[] | u_core/w_sdata_m_reg[] |
| 4 | -0.503 | 9 | 16% | u_core/u_valu/q_gt_reg[] | u_core/w_sdata_m_reg[] |
| 4 | -0.484 | 12 | 17% | u_core/x_imm_reg[] | u_core/w_sdata_l_reg[] |
| 4 | -0.525 | 7 | 21% | l_in_ready[] | u_core/g_lsu_hybrid.u_lsu/slow/g_unit[].u/r_aop_reg[] |
| 3 | -0.633 | 14 | 35% | imem_data[] | u_core/dsb_v_reg[] |
