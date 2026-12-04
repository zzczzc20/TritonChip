# The link's path from a memory outlet to HBM, in simulation

What a memory outlet of the U280 images talks to is not the bench's memory stand-in but a SmartConnect, a
register slice and the HBM core, all built by the link. These files simulate that path from the link's own
netlists with the Vivado simulator (`doc/r42_gemv_decode.md`, "The memory stand-in calibrated to the card").

- `tb_sc.sv`: the SmartConnect of one outlet alone, with a read generator like `tnca_line_axi` (`rdgen`, in
  `tb_hmss.sv`) and a responder that answers in order after `+D` cycles of the HBM clock. `+W` reads in
  flight, `+N` lines. Prints lines a kernel cycle and the round trip.
- `scgen.tcl`: one SmartConnect as the link builds it, with chosen `NUM_READ_OUTSTANDING` and
  `NUM_READ_THREADS` of the kernel's interface; writes a functional netlist whose top is `NAME_top`.
- `tb_hmss.sv`, `prep.py`: the whole HBM subsystem of a link (`ulp_hmss_0_0`). It builds, but the HBM core
  does not finish its initialisation in a practical time; kept for whoever finds the way to shorten it.

```sh
H=<link>/vivado/vpl/prj/prj.gen/my_rm/bd/ulp/ip/ulp_hmss_0_0
xvlog --relax $H/bd_0/ip/ip_3/bd_85ad_interconnect1_12_0_sim_netlist.v      # the linked SmartConnect
xvlog --relax -sv tb_hmss.sv tb_sc.sv && xvlog --relax $XILINX_VIVADO/data/verilog/src/glbl.v
xelab tb_sc glbl -L work -L unisims_ver -L secureip -L xpm --relax -s sc    # needs gcc on the host
xsim sc -R --testplusarg MODE=1 --testplusarg W=32 --testplusarg N=3000 --testplusarg D=90

vivado -mode batch -source scgen.tcl -tclargs sca 32 1                      # 32 reads outstanding declared
xvlog --relax sca/sca_netlist.v && xvlog --relax -sv -d DUT=sca_top tb_sc.sv && xelab tb_sc glbl ... -s sca
```

One `xsim` run at a time in a folder: the plusargs go through a script file under `xsim.dir`.
