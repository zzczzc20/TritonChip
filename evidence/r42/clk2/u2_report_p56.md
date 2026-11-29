| unit | endpoints < 1.5 | failing at 5.60 | path > 6.2 | path > 6.67 | worst slack | baseline failing / > 6.2 / > 6.67 |
|---|--:|--:|--:|--:|--:|---|
| u_core/u_vfpu | 5349 | 1309 | 0 | 0 | -0.405 | 1976 / 1505 / 563 |
| u_core/u_bar | 1646 | 50 | 0 | 0 | -0.405 | 1469 / 688 / 66 |
| g_home_pipe.u_home_pipe | 10065 | 852 | 0 | 0 | -0.404 | 7190 / 3715 / 595 |
| u_core/(core own) | 6410 | 579 | 0 | 0 | -0.395 | 4311 / 1279 / 203 |
| u_core/u_txf | 6892 | 993 | 0 | 0 | -0.393 | 3318 / 731 / 120 |
| u_core/g_lsu_hybrid.u_lsu | 12246 | 171 | 0 | 0 | -0.392 | 3305 / 843 / 478 |
| u_core/g_vrf_banked.u_vrf | 7255 | 248 | 0 | 0 | -0.385 | 4060 / 1105 / 86 |
| u_core/u_mtx | 4598 | 14 | 0 | 0 | -0.303 | 4342 / 1476 / 336 |
| u_core/u_valu | 2912 | 41 | 0 | 0 | -0.204 | 573 / 307 / 103 |
| u_core/u_srf | 1862 | 0 | 0 | 0 | 0.007 | 176 / 80 / 8 |
| g_host_mux.u_host | 4 | 0 | 0 | 0 | 0.159 | 4 / 4 / 0 |
| u_core/u_mul | 483 | 0 | 0 | 0 | 0.463 | 479 / 0 / 0 |
| **tile** | 59722 | 4257 | 0 | 0 | | |

### matrix engine: failing families

| failing | of | worst slack | levels | start -> end |
|--:|--:|--:|--:|---|
| 14 | 336 | -0.303 | 20 | g_c3.q_reg[] -> g_c4.q_reg[] |

### vector FPU: failing families

| failing | of | worst slack | levels | start -> end |
|--:|--:|--:|--:|---|
| 512 | 955 | -0.405 | 17 | g_vrf_banked.x_vb_f_reg[] -> g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 404 | 915 | -0.405 | 16 | g_vrf_banked.x_va_f_reg[] -> g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 86 | 146 | -0.400 | 23 | g_fcvt[].g_2.g_ok.u_cvt/p0_and_6630_reg[] -> dly_v_reg[][] |
| 63 | 128 | -0.356 | 13 | g_vrf_banked.x_va_f_reg[] -> g_fcvt[].g_2.g_ok.u_cvt/p0_capped__3_squeezed_reg[] |
| 59 | 128 | -0.405 | 13 | g_vrf_banked.x_va_f_reg[] -> g_fcvt[].g_2.g_ok.u_cvt/p0_capped__2_squeezed_reg[] |
| 54 | 67 | -0.396 | 23 | g_fcvt[].g_2.g_ok.u_cvt/p0_concat_5853_reg[] -> dly_v_reg[][] |
| 37 | 175 | -0.320 | 12 | g_vrf_banked.x_va_f_reg[] -> g_fcvt[].g_2.g_ok.u_cvt/p0_capped__1_squeezed_reg[] |
| 26 | 48 | -0.253 | 13 | x_fpctl_reg[] -> g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 22 | 38 | -0.251 | 12 | red_busy_reg -> g_fma[].g_fx.g_ok.u_fma_x/g_c1.q_reg[] |
| 13 | 13 | -0.387 | 21 | g_fcvt[].g_2.g_ok.u_cvt/p0_one_hot_sel_6506_reg -> dly_v_reg[][] |
| 9 | 14 | -0.145 | 21 | g_fcvt[].g_2.g_ok.u_cvt/p0_one_hot_sel_6620_reg[] -> dly_v_reg[][] |
| 7 | 64 | -0.318 | 12 | g_vrf_banked.x_va_f_reg[] -> g_fcvt[].g_2.g_ok.u_cvt/p0_capped_squeezed_reg[] |

### transfer engine: failing families

| failing | of | worst slack | levels | start -> end |
|--:|--:|--:|--:|---|
| 64 | 64 | -0.146 | 2 | st_reg[] -> t_s3_reg[] |
| 64 | 64 | -0.085 | 2 | st_reg[] -> t_s0_reg[] |
| 64 | 64 | -0.085 | 2 | st_reg[] -> t_s1_reg[] |
| 64 | 64 | -0.085 | 2 | st_reg[] -> t_s2_reg[] |
| 53 | 112 | -0.393 | 12 | t_unit_reg[] -> st_prev_reg[] |
| 51 | 64 | -0.192 | 14 | t_unit_reg[] -> t_P1_reg[] |
| 51 | 64 | -0.141 | 2 | st_reg[] -> t_e4_reg[] |
| 44 | 64 | -0.148 | 2 | st_reg[] -> t_e0_reg[] |
| 43 | 64 | -0.141 | 2 | st_reg[] -> t_e1_reg[] |
| 42 | 64 | -0.141 | 2 | st_reg[] -> t_e3_reg[] |
| 39 | 63 | -0.284 | 14 | t_unit_reg[] -> t_i0_reg[] |
| 38 | 64 | -0.134 | 2 | st_reg[] -> t_e2_reg[] |

### barrier: failing families

| failing | of | worst slack | levels | start -> end |
|--:|--:|--:|--:|---|
| 16 | 608 | -0.136 | 15 | w_sdata_reg[] -> done_epoch_reg[][] |
| 15 | 118 | -0.164 | 13 | w_sdata_reg[] -> n_ops_reg[][] |
| 12 | 94 | -0.311 | 12 | w_sdata_reg[] -> n_arrive_reg[][] |
| 5 | 6 | -0.405 | 14 | w_sdata_reg[] -> fault_bar_reg[] |
| 1 | 1 | -0.371 | 14 | w_sdata_reg[] -> fault_reg |
| 1 | 8 | -0.082 | 13 | w_sdata_reg[] -> err_reg[] |
