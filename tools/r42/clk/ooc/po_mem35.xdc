# the LSU request leaves the tile: 2.5 ns port delay plus about 1.0 ns for the core memory mux and the NI flit assembly behind the unit
set_output_delay -clock clk 3.5 [get_ports {o_mem_req_*}]
