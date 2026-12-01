94848 listed endpoints (slack < 1.5 ns), 8064 failing, worst -0.672 ns, longest path 5.87 ns at 5.2 ns

### pattern u_vfpu/g_fma\[\d+\]\.g_fx\.g_ok\.u_fma_x/g_c1\.q_reg

| endpoints | failing | worst slack | levels | start | end |
|--:|--:|--:|--:|---|---|
| 334 | 188 | -0.525 | 14 | ore/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_x1.u_ab/g_mf.mb_f_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 204 | 103 | -0.505 | 11 | u_core/u_vfpu/red_busy_reg_replica_1 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 368 | 122 | -0.501 | 20 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] |
| 732 | 363 | -0.495 | 13 | u_core/u_vfpu/acc_reg[][] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 112 | 46 | -0.486 | 14 | ore/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_x1.u_ab/g_mf.ma_f_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 135 | 54 | -0.466 | 13 | u_core/u_vfpu/red_busy_reg_replica | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 356 | 134 | -0.457 | 10 | u_core/u_vfpu/red_mod_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 56 | 33 | -0.457 | 12 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_x1.u_ab/add_q_reg | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 33 | 1 | -0.026 | 13 | u_core/u_vfpu/red_busy_reg_replica_10 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 1 | 0 | +0.878 | 0 | g_rst_core.rc_q_reg_replica_20 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 1 | 0 | +1.199 | 4 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_x1.u_ab/a_fz_q_reg | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 6 | 0 | +1.291 | 0 | g_rst_core.rc_q_reg_replica_2 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 2 | 0 | +1.401 | 3 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_x1.u_ab/mul_q_reg | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |

### pattern u_cvt/p0_|cvt_q_reg|dly_v_reg

| endpoints | failing | worst slack | levels | start | end |
|--:|--:|--:|--:|---|---|
| 118 | 3 | -0.373 | 4 | u_core/x_mod_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 136 | 12 | -0.300 | 5 | u_core/x_func_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 147 | 8 | -0.169 | 10 | u_core/g_vrf_banked.x_va_f_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 4 | 2 | -0.112 | 4 | u_core/x_major_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 202 | 0 | +0.005 | 1 | u_core/u_vfpu/cvt_int_reg | u_core/u_vfpu/dly_v_reg[][] |
| 6 | 0 | +0.005 | 5 | u_core/g_vrf_banked.x_vb_f_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 23 | 0 | +0.037 | 0 | g_rst_core.rc_q_reg_replica_15 | u_core/u_vfpu/dly_v_reg[][] |
| 62 | 0 | +0.053 | 5 | u_core/u_vfpu/g_fcvt[].g_l.g_ok.u_cvt/p0_dst_reg[] | u_core/u_vfpu/cvt_q_reg[][] |
| 8 | 0 | +0.286 | 6 | u_core/u_vfpu/cvt_xl_reg[][] | u_core/u_vfpu/g_fcvt[].g_l.g_ok.u_cvt/p0_ne_4594_reg |
| 10 | 0 | +0.369 | 6 | u_core/u_vfpu/cvt_xl_reg[][] | u_core/u_vfpu/g_fcvt[].g_l.g_ok.u_cvt/p0_ne_4591_reg |
| 44 | 0 | +0.389 | 11 | u_core/u_vfpu/g_cvt_area.g_c[].g_2l.u_cvt_int/g_reg.q_neg_reg | u_core/u_vfpu/dly_v_reg[][] |
| 10 | 0 | +0.401 | 6 | u_core/u_vfpu/cvt_xl_reg[][] | u_core/u_vfpu/g_fcvt[].g_l.g_ok.u_cvt/p0_sticky__3_reg |
| 32 | 0 | +0.530 | 9 | u_core/u_vfpu/g_cvt_area.g_c[].g_2l.u_cvt_int/g_reg.q_lz_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 15 | 0 | +0.547 | 11 | _core/u_vfpu/g_cvt_area.g_c[].g_2l.u_cvt_int/g_reg.q_guard_reg | u_core/u_vfpu/dly_v_reg[][] |

### pattern g_c3\.q_reg

| endpoints | failing | worst slack | levels | start | end |
|--:|--:|--:|--:|---|---|
| 61 | 60 | -0.541 | 14 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] | u_core/w_vdata_reg[] |
| 368 | 122 | -0.501 | 20 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] |
| 174 | 22 | -0.405 | 12 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] | u_core/u_vfpu/acc_reg[][] |
| 365 | 47 | -0.349 | 20 | u_core/u_mtx/g_mac[].g_lane.u_mac/g_c3.q_reg[] | u_core/u_mtx/g_mac[].g_lane.u_mac/g_c4.q_reg[] |
| 564 | 23 | -0.180 | 10 | u_core/u_mtx/g_mac[].g_lane.u_mac/g_c2.q_reg[] | u_core/u_mtx/g_mac[].g_lane.u_mac/g_c3.q_reg[] |
| 54 | 0 | +0.091 | 11 | u_core/u_mtx/g_mac[].g_lane.u_mac/g_c1.kq_reg[]_srl4_srlopt | u_core/u_mtx/g_mac[].g_lane.u_mac/g_c3.q_reg[] |
| 662 | 0 | +0.184 | 13 | u_core/u_mtx/g_mac[].g_lane.u_mac/g_c2.kq_reg[] | u_core/u_mtx/g_mac[].g_lane.u_mac/g_c3.q_reg[] |
| 10 | 0 | +0.565 | 0 | g_rst_core.rc_q_reg_replica_15 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] |
| 2 | 0 | +0.571 | 0 | g_rst_core.rc_q_reg_replica_21 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] |
| 1 | 0 | +1.126 | 0 | g_rst_core.rc_q_reg_replica_20 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] |
| 8 | 0 | +1.431 | 0 | g_rst_core.rc_q_reg_replica_2 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] |

### pattern x_v[abc]_f_reg|of_d[012]_reg|ma_r|mb_r

| endpoints | failing | worst slack | levels | start | end |
|--:|--:|--:|--:|---|---|
| 147 | 8 | -0.169 | 10 | u_core/g_vrf_banked.x_va_f_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 46 | 1 | -0.169 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_6 | u_core/g_vrf_banked.x_va_f_reg[] |
| 6 | 0 | +0.005 | 5 | u_core/g_vrf_banked.x_vb_f_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 57 | 0 | +0.200 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_5 | u_core/g_vrf_banked.x_vb_f_reg[] |
| 56 | 0 | +0.311 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_7 | u_core/g_vrf_banked.x_va_f_reg[] |
| 60 | 0 | +0.313 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_5 | u_core/g_vrf_banked.x_va_f_reg[] |
| 23 | 0 | +0.440 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_0 | u_core/g_vrf_banked.x_va_f_reg[] |
| 100 | 0 | +0.443 | 1 | u_core/g_vrf_banked.of_acc_q_reg[] | u_core/g_vrf_banked.of_d0_reg[] |
| 80 | 0 | +0.466 | 1 | u_core/g_vrf_banked.of_acc_q_reg[] | u_core/g_vrf_banked.of_d1_reg[] |
| 25 | 0 | +0.495 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/s1_vld_reg[] | u_core/g_vrf_banked.x_vb_f_reg[] |
| 29 | 0 | +0.508 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/s1_vld_reg[] | u_core/g_vrf_banked.x_va_f_reg[] |
| 34 | 0 | +0.557 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_3 | u_core/g_vrf_banked.x_vb_f_reg[] |
| 15 | 0 | +0.569 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_0 | u_core/g_vrf_banked.x_vb_f_reg[] |
| 23 | 0 | +0.615 | 3 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/s1_sel_reg[] | u_core/g_vrf_banked.x_va_f_reg[] |

