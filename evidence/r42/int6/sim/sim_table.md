| point | tol | C5 status | cand status | C5 max_rel_err | cand max_rel_err | C5 cycles | cand cycles | C5/cand | C5 source | flag |
|---|---|---|---|---|---|---|---|---|---|---|
| model.fp8_layer_decode/xl/fp8-b1-p16-layers1-h128 | 0.02 | pass | pass | 0.0008460236886632825 | 0.0008460236886632825 | 245423 | 137364 | 1.7867 | this gate (run) |  |
| model.fp8_layer_prefill/xl/fp8-b1-s16-layers1-h128 | 0.02 | compile-failure | pass | - | 0.0007537688442211055 | - | 264844 | - | this gate (run) | C5 compile-failure: torch._inductor.exc.InductorError: UnsupportedError: [UNSUPPORTED] tt.expand_dims of somet |
| model.fp8_layer_prefill/xl/fp8-b1-s16-layers1-nq4-kv2-h128 | 0.02 | - | pass | - | 0.0007552870090634441 | - | 298940 | - | - |  |
| model.gpt2_block/tiny/fp16-d64-h4-b1-s16 | 0.05 | pass (recorded) | pass | 0.00028864731984040254 | 0.00028864731984040254 | 143773 | 111662 | 1.2876 | recorded: sdpa head arm = tiny merged table (evidence/r42/sdpa/sim/table_tiny_small.md) |  |
| model.llama_decode/tiny/fp16-b1-p16 | 0.05 | pass (recorded) | pass | 0.0002503395080566406 | 0.00025419890880584717 | 166814 | 169413 | 0.9847 | recorded: sdpa head arm = tiny merged table | err differs |
| model.llama_prefill/tiny/fp16-b1-s16 | 0.05 | pass (recorded) | pass | 0.0002256929874420166 | 0.0002256929874420166 | 308660 | 206757 | 1.4929 | recorded: sdpa head arm = tiny merged table |  |
| op.attention_decode/small/fp16-b1-h4-l256-d32 | 0.02 | pass (recorded) | pass | 9.641051292419434e-05 | 0.0002969503402709961 | 251296 | 118386 | 2.1227 | recorded: int5 merged arm / sdpa head arm | err differs |
| op.attention_decode/tiny/fp16-b1-h2-l16-d16 | 0.02 | pass | pass | 0.0002162456512451172 | 0.0004126429557800293 | 7263 | 6690 | 1.0857 | this gate (run) | err differs |
| op.attention_prefill/small/fp16-b1-h4-s64-d32 | 0.02 | pass (recorded) | pass | 0.00030923458085006274 | 0.00043023275760664995 | 579755 | 212439 | 2.7290 | recorded: sdpa head arm | err differs |
| op.attention_prefill/tiny/fp16-b1-h2-s16-d16 | 0.02 | pass | pass | 0.0002356018538251215 | 0.0004580165973911657 | 21993 | 8332 | 2.6396 | this gate (run) | err differs |
| op.fp8_linear/xl/fp8-m16-k256-n128 | 0.004 | pass | pass | 0.0 | 0.0 | 36989 | 23841 | 1.5515 | this gate (run) |  |
| op.fp8_linear/xl/fp8-m17-k128-n128 | 0.004 | pass | pass | 0.00012518778167250875 | 0.00012518778167250875 | 50573 | 28264 | 1.7893 | this gate (run) |  |
| op.gemv/small/fp16-k256-n512 | 0.02 | pass (recorded) | pass | 0.00031526882425602515 | 0.00031526882425602515 | 105362 | 105390 | 0.9997 | recorded: int5 merged arm |  |
| op.layernorm/small/fp16-r64-d256 | 0.02 | pass (recorded) | pass | 0.00035006346220914494 | 0.00035006346220914494 | 71852 | 71852 | 1.0000 | recorded: int5 merged arm |  |
| op.linear/small/fp16-m64-k256-n256 | 0.02 | pass | pass | 0.00022531546934391724 | 0.00022531546934391724 | 236731 | 236806 | 0.9997 | this gate (run) |  |
| op.matmul/small/fp16-m64-k128-n128 | 0.02 | pass | pass | 0.00033043937777909856 | 0.00033043937777909856 | 55212 | 55223 | 0.9998 | this gate (run) |  |
| op.rmsnorm/small/fp16-r64-d256 | 0.02 | pass (recorded) | pass | 0.00025110738356150627 | 0.00025110738356150627 | 45856 | 45856 | 1.0000 | recorded: int5 merged arm |  |
| op.softmax/small/fp16-r64-c512 | 0.02 | pass (recorded) | pass | 0.00012123584747314453 | 0.00012123584747314453 | 170219 | 170219 | 1.0000 | recorded: int5 merged arm |  |

points with both arms: 16; geometric mean C5/cand cycles = 1.3709
