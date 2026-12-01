94520 listed endpoints (slack < 1.5 ns), 8644 failing, worst -0.689 ns, longest path 5.89 ns at 5.2 ns

### pattern u_vfpu/g_fma\[\d+\]\.g_fx\.g_ok\.u_fma_x/g_c1\.q_reg

| endpoints | failing | worst slack | levels | start | end |
|--:|--:|--:|--:|---|---|
| 817 | 369 | -0.490 | 13 | u_core/u_vfpu/acc_reg[][] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 367 | 80 | -0.475 | 20 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] |
| 631 | 224 | -0.462 | 10 | u_core/u_vfpu/red_mod_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 130 | 63 | -0.382 | 13 | u_core/u_vfpu/red_busy_reg_replica_2 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 9 | 3 | -0.233 | 8 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_x1.u_ab/add_q_reg | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 202 | 16 | -0.147 | 15 | vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_x1.u_ab/raw/DSP_A_B_DATA_INST | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 1 | 0 | +0.453 | 12 | u_core/u_vfpu/red_busy_reg_replica_15 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 2 | 0 | +1.327 | 10 | u_core/u_vfpu_i_755_psdsp | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |

### pattern u_cvt/p0_|cvt_q_reg|dly_v_reg

| endpoints | failing | worst slack | levels | start | end |
|--:|--:|--:|--:|---|---|
| 320 | 22 | -0.228 | 5 | u_core/x_func_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 12 | 0 | +0.099 | 4 | u_core/x_major_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 79 | 0 | +0.175 | 4 | u_core/x_mod_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 55 | 0 | +0.227 | 10 | u_core/g_vrf_banked.x_va_f_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 124 | 0 | +0.357 | 1 | u_core/u_vfpu/cvt_int_reg | u_core/u_vfpu/dly_v_reg[][] |
| 5 | 0 | +0.519 | 3 | u_core/u_vfpu/cvt_xl_reg[][] | u_core/u_vfpu/g_fcvt[].g_l.g_ok.u_cvt/p0_concat_6583_reg[] |
| 46 | 0 | +0.534 | 5 | u_core/u_vfpu/cvt_xl_reg[][] | u_core/u_vfpu/g_fcvt[].g_l.g_ok.u_cvt/p0_kept__1_reg[] |
| 8 | 0 | +0.570 | 5 | u_core/u_vfpu/cvt_xl_reg[][] | _core/u_vfpu/g_fcvt[].g_l.g_ok.u_cvt/p0_one_hot_sel_6570_reg[] |
| 10 | 0 | +0.650 | 6 | u_core/u_vfpu/cvt_xl_reg[][] | u_core/u_vfpu/g_fcvt[].g_l.g_ok.u_cvt/p0_ne_4594_reg |
| 30 | 0 | +0.715 | 5 | u_core/u_vfpu/cvt_xl_reg[][] | _core/u_vfpu/g_fcvt[].g_l.g_ok.u_cvt/p0_one_hot_sel_6364_reg[] |
| 53 | 0 | +0.721 | 6 | u_core/u_vfpu/cvt_xl_reg[][] | u_core/u_vfpu/g_fcvt[].g_l.g_ok.u_cvt/p0_unb__4_squeezed_reg[] |
| 9 | 0 | +0.784 | 6 | u_core/u_vfpu/cvt_xl_reg[][] | u_core/u_vfpu/g_fcvt[].g_l.g_ok.u_cvt/p0_sticky__3_reg |
| 27 | 0 | +0.793 | 9 | u_core/u_vfpu/g_cvt_area.g_c[].g_2l.u_cvt_int/g_reg.q_lz_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 10 | 0 | +0.799 | 5 | u_core/u_vfpu/cvt_xl_reg[][] | u_core/u_vfpu/g_fcvt[].g_l.g_ok.u_cvt/p0_kept_reg[] |

### pattern g_c3\.q_reg

| endpoints | failing | worst slack | levels | start | end |
|--:|--:|--:|--:|---|---|
| 126 | 94 | -0.497 | 14 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] | u_core/w_vdata_reg[] |
| 367 | 80 | -0.475 | 20 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] |
| 231 | 48 | -0.457 | 14 | u_core/u_vfpu/g_fma[].g_fx.g_ok.u_fma_x/g_c3.q_reg[] | u_core/u_vfpu/acc_reg[][] |
| 366 | 50 | -0.436 | 20 | u_core/u_mtx/g_mac[].g_lane.u_mac/g_c3.q_reg[] | u_core/u_mtx/g_mac[].g_lane.u_mac/g_c4.q_reg[] |
| 633 | 4 | -0.083 | 10 | u_core/u_mtx/g_mac[].g_lane.u_mac/g_c2.q_reg[] | u_core/u_mtx/g_mac[].g_lane.u_mac/g_c3.q_reg[] |
| 620 | 0 | +0.128 | 12 | u_core/u_mtx/g_mac[].g_lane.u_mac/g_c2.kq_reg[] | u_core/u_mtx/g_mac[].g_lane.u_mac/g_c3.q_reg[] |

### pattern x_v[abc]_f_reg|of_d[012]_reg|ma_r|mb_r

| endpoints | failing | worst slack | levels | start | end |
|--:|--:|--:|--:|---|---|
| 57 | 8 | -0.257 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_2 | u_core/g_vrf_banked.x_vb_f_reg[] |
| 61 | 2 | -0.139 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_2 | u_core/g_vrf_banked.x_va_f_reg[] |
| 54 | 0 | +0.148 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_4 | u_core/g_vrf_banked.x_va_f_reg[] |
| 60 | 0 | +0.159 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_1 | u_core/g_vrf_banked.x_vb_f_reg[] |
| 63 | 0 | +0.218 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_1 | u_core/g_vrf_banked.x_va_f_reg[] |
| 55 | 0 | +0.227 | 10 | u_core/g_vrf_banked.x_va_f_reg[] | u_core/u_vfpu/dly_v_reg[][] |
| 48 | 0 | +0.314 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_4 | u_core/g_vrf_banked.x_vb_f_reg[] |
| 52 | 0 | +0.323 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_7 | u_core/g_vrf_banked.x_va_f_reg[] |
| 62 | 0 | +0.416 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_3 | u_core/g_vrf_banked.x_va_f_reg[] |
| 60 | 0 | +0.418 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_6 | u_core/g_vrf_banked.x_va_f_reg[] |
| 12 | 0 | +0.442 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/s1_vld_reg[] | u_core/g_vrf_banked.x_vb_f_reg[] |
| 61 | 0 | +0.471 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_3 | u_core/g_vrf_banked.x_vb_f_reg[] |
| 9 | 0 | +0.483 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/s1_byp_mask_reg[] | u_core/g_vrf_banked.x_vb_f_reg[] |
| 61 | 0 | +0.529 | 4 | u_core/g_vrf_banked.u_vrf/g_bank[].u_bank/mem_reg_0 | u_core/g_vrf_banked.x_va_f_reg[] |

