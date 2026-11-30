Round 1 of the sim gates (thor), run on the RTL of R42-clk3t `2aaf68b3` .. `db19a28f` (before bit 27, the adapter's bound pipe and the mesh links' own reset copy). Kept as run, including the survivors of the first mutant
runs (`mut.log`, `mut2.log`: `boxf9`, `boxsel`, `lanemask` survived a bench version that did not reach them and led to the generator changes of `tb_txf_clk3t.v`; `admut.log`: `rspdata` is an equivalent mutant).
- `lock1/summary.txt`: 150 of 150 txf lockstep configurations cycle-identical (bits 24-26).
- `adapter/summary.txt`: adapter matrix with FREE_WR 1 against the delivered build in lockstep.
- `mesh/summary.txt`: tb_mesh, 60 of 60 PASS, trace hashes equal across the reset options.
- `geom/geom_final.log`: `tools/r40/image_geometry_tests.py` (board-top RTL, host protocol) at the final image parameters (sim form), CLKFIX2 16327: PASS in 25 min 40 s (the reference for the bits-on run).
- `c3t_core-*.gz`: cycle lines of `make core-run2` (88 runs) and `core-r42` (136 runs), base tree `955e0666` against the branch at defaults: all PASS, 0 differing.
