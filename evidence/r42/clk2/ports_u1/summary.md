Paths from a register to a tile output port (2468 outputs reached), arrival with output delay 0, grouped by start unit and port bus; arrival above 3 ns:

| arrival (ns) | levels | bits | start unit | port |
|--:|--:|--:|---|---|
| 10.20 | 17 | 718 | u_core/u_txf | l_in_flit[] |
| 7.10 | 17 | 29 | g_home_pipe.u_home_pipe | mem_req_addr[] |
| 5.21 | 3 | 2 | u_core/g_lsu_hybrid.u_lsu | l_in_flit[] |
| 4.93 | 13 | 6 | g_home_pipe.u_home_pipe | mem_req_tag[] |
| 4.92 | 17 | 1 | u_core/u_txf | l_in_valid[] |
| 4.06 | 1 | 524 | g_home_pipe.u_home_pipe | l_in_flit[] |
| 3.39 | 9 | 1 | g_home_pipe.u_home_pipe | mem_req_valid |
| 3.15 | 5 | 1 | g_home_pipe.u_home_pipe | cache_maint_ready |
| 3.11 | 2 | 1 | u_cni | host_rsp_valid |
| 3.06 | 7 | 1 | u_core/u_txf | core_idle |

Paths from a tile input port to a register (50000 endpoints listed, the 50,000 worst), arrival with input delay 0 (latest 10 groups):

| arrival (ns) | endpoints | port | end unit |
|--:|--:|---|---|
| 6.81 | 3171 | launch_valid | u_core/(core own) |
| 6.74 | 2704 | launch_valid | u_core/u_mtx |
| 5.42 | 6745 | rst_n | u_core/u_txf |
| 5.16 | 3253 | launch_valid | u_core/u_txf |
| 4.77 | 121 | imem_data[] | u_core/(core own) |
| 4.41 | 256 | l_out_flit[] | g_home_pipe.u_home_pipe |
| 4.40 | 3996 | l_in_ready[] | u_core/u_txf |
| 4.07 | 1842 | l_in_ready[] | u_core/g_lsu_hybrid.u_lsu |
| 4.03 | 8395 | tmu_wr_ready | g_home_pipe.u_home_pipe |
| 3.75 | 4087 | rst_n | u_core/g_lsu_hybrid.u_lsu |
