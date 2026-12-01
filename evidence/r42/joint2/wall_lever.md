| unit | jI: failing / >5.6 / >5.9 / worst | jIf: failing / >5.6 / >5.9 / worst | jIs: failing / >5.6 / >5.9 / worst |
|---|---|---|---|
| g_home_pipe.u_home_pipe | 1502 / 59 / 0 / -0.58 | 946 / 63 / 0 / -0.54 | 2439 / 588 / 8 / -0.78 |
| u_core/(core own) | 1613 / 409 / 0 / -0.66 | 2618 / 215 / 0 / -0.62 | 2536 / 585 / 55 / -0.82 |
| (tile own) | 639 / 456 / 0 / -0.69 | 688 / 503 / 0 / -0.69 | 698 / 524 / 38 / -0.85 |
| u_core/u_vfpu | 868 / 96 / 0 / -0.59 | 1230 / 143 / 0 / -0.58 | 1583 / 511 / 22 / -0.80 |
| u_core/u_mtx | 972 / 149 / 0 / -0.60 | 358 / 21 / 0 / -0.53 | 953 / 331 / 21 / -0.77 |
| u_core/g_lsu_hybrid.u_lsu | 688 / 71 / 0 / -0.58 | 2034 / 221 / 0 / -0.65 | 1001 / 186 / 8 / -0.76 |
| u_core/g_vrf_banked.u_vrf | 294 / 66 / 0 / -0.56 | 384 / 54 / 0 / -0.54 | 350 / 111 / 0 / -0.68 |
| u_core/u_valu | 1020 / 85 / 0 / -0.61 | 1 / 1 / 0 / -0.42 | 610 / 95 / 3 / -0.78 |
| u_core/u_txf | 1133 / 143 / 0 / -0.62 | 1253 / 98 / 0 / -0.54 | 1204 / 44 / 3 / -0.75 |
| g_host_mux.u_host | - | 0 / 0 / 0 / +1.49 | - |
| u_core/u_mul | 0 / 0 / 0 / +0.14 | 146 / 0 / 0 / -0.10 | 48 / 0 / 0 / -0.05 |
| u_core/u_srf | 200 / 8 / 0 / -0.47 | 16 / 0 / 0 / -0.04 | 48 / 0 / 0 / -0.14 |
| u_core/u_bar | 25 / 0 / 0 / -0.20 | 0 / 0 / 0 / +0.19 | 161 / 0 / 0 / -0.33 |
| u_core/u_prf | 0 / 0 / 0 / +1.23 | 0 / 0 / 0 / +0.94 | 0 / 0 / 0 / +0.93 |
| u_cni | 0 / 0 / 0 / +1.32 | - | - |

Top families of jIs: endpoints with a path above 5.6 ns (slack < -0.4)

| endpoints | worst slack | levels | logic share | start | end |
|--:|--:|--:|--:|---|---|
| 381 | -0.777 | 13 | 23% | u_core/u_vfpu/acc_reg[][] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 278 | -0.855 | 3 | 48% | host_wdata[] | l_in_flit[] |
| 208 | -0.751 | 9 | 13% | u_core/u_mtx/g_seq0.mm_reg[] | u_core/u_mtx/g_mac[].g_oreg.o_c_reg[] |
| 195 | -0.815 | 5 | 29% | host_addr[] | l_in_flit[] |
| 109 | -0.770 | 11 | 15% | u_core/u_mtx/g_seq0.mm_reg[] | u_core/u_mtx/g_mac[].g_oreg.o_a_reg[] |
| 77 | -0.737 | 14 | 23% | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] | u_core/w_vdata_reg[] |
| 61 | -0.722 | 9 | 17% | g_home_pipe.u_home_pipe/a_rq_reg[] | g_home_pipe.u_home_pipe/v_bits_reg[] |
| 54 | -0.670 | 10 | 17% | g_home_pipe.u_home_pipe/a_rq_reg[] | g_home_pipe.u_home_pipe/d_bits_reg[] |
| 51 | -0.748 | 15 | 18% | u_core/x_imm_reg[] | u_core/w_vdata_reg[] |
| 51 | -0.562 | 12 | 19% | u_core/x_sa_fw_c_reg | u_core/sb_s_reg[] |
| 45 | -0.763 | 6 | 11% | u_cni/g_rstd.rsp_tag_reg[]_replica | u_core/g_lsu_hybrid.u_lsu/slow/g_unit[].u/lane_rdata_reg[][] |
| 45 | -0.681 | 16 | 26% | u_core/u_txf/t_flat_reg[] | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/s1_vld_reg[] |
| 42 | -0.724 | 10 | 20% | g_home_pipe.u_home_pipe/fu_ms_reg[] | g_home_pipe.u_home_pipe/v_bits_reg[] |
| 38 | -0.751 | 8 | 14% | u_core/u_valu/q_gt_reg[] | u_core/w_vdata_reg[] |
| 36 | -0.606 | 7 | 14% | u_core/x_pm_neg_reg | u_core/u_valu/q_add_reg[][] |
| 33 | -0.799 | 13 | 22% | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] | u_core/u_vfpu/acc_reg[][] |
| 32 | -0.753 | 10 | 15% | u_core/u_mtx/g_seq0.mm_reg[] | u_core/w_vdata_reg[] |
| 32 | -0.559 | 14 | 25% | u_core/u_txf/t_flat_reg[] | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/s1_byp_mask_reg[] |
| 31 | -0.811 | 3 | 50% | host_be[] | l_in_flit[] |
| 31 | -0.532 | 10 | 22% | l_in_ready[] | u_core/u_txf/t_i0_reg[] |
| 28 | -0.757 | 10 | 36% | g_home_pipe.u_home_pipe/data_mem_uram_reg_uram_2 | g_home_pipe.u_home_pipe/s3_amo_q_reg[] |
| 26 | -0.636 | 11 | 18% | u_core/u_vfpu/red_busy_reg_replica_7 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 26 | -0.782 | 14 | 25% | g_home_pipe.u_home_pipe/wbq_addr_reg[][] | g_home_pipe.u_home_pipe/g_mreg.o_addr_reg[] |
| 24 | -0.647 | 11 | 21% | g_home_pipe.u_home_pipe/fu_ms_reg[] | g_home_pipe.u_home_pipe/d_bits_reg[] |
| 23 | -0.818 | 9 | 14% | u_core/u_valu/q_gt_reg[] | u_core/w_sdata_reg[] |
| 22 | -0.776 | 5 | 10% | u_core/x_pm_neg_reg | u_core/u_valu/q_gt_reg[] |
| 21 | -0.722 | 9 | 14% | u_core/u_valu/q_gt_reg[] | u_core/w_sdata_l_reg[] |
| 21 | -0.582 | 13 | 24% | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_x1.u_ab/mul_q_reg | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 20 | -0.724 | 9 | 15% | u_core/u_valu/q_gt_reg[] | u_core/w_sdata_m_reg[] |
| 19 | -0.762 | 15 | 18% | u_core/x_valu_imm_reg | u_core/w_vdata_reg[] |
