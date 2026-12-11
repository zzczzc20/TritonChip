| point | status ctl/cand | launches ctl/cand | kernels ctl/cand | text bytes ctl/cand | change | decision-key count diffs (ctl -> cand) |
|---|---|---|---|---|---|---|
| model.fp8_decoder_decode/xl/fp8-b1-p2048-layers28 | pass/pass | 618/674 (changed) | 50/52 | 111680/97872 | changed | gemm_pipeline_refused 49->51 |
| model.fp8_decoder_prefill/xl/fp8-b1-s2048-layers4 | pass/pass | 82/322 (changed) | 22/67 | 156600/236280 | changed | gemm_pipeline_refused 21->34; rctx_spmd_fallback 1->0; schedule_fallback 2->1 |
| model.fp8_decoder_prefill/xl/fp8-b1-s512-layers28 | pass/pass | 562/898 (changed) | 22/31 | 156816/132296 | changed | gemm_pipeline_refused 21->22; rctx_spmd_fallback 1->0; schedule_fallback 2->1 |
| model.fp8_layer_decode/xl/fp8-b1-p2048-layers1 | pass/pass | 22/24 (changed) | 15/17 | 63832/49912 | changed | gemm_pipeline_refused 15->17 |
| model.fp8_layer_prefill/xl/fp8-b1-s512-layers1 | pass/pass | 23/35 (changed) | 17/26 | 124536/111248 | changed | gemm_pipeline_refused 17->18 |
| model.gpt2_block/large/fp16-d1024-h16-b1-s512 | pass/pass | 17/26 (changed) | 17/23 | 89696/85952 | changed | gemm_pipeline_refused 13->11; opt_loops_refused 1->0; rctx_spmd_fallback 1->0; schedule_fallback 1->0 |
| model.gpt2_block/medium/fp16-d160-h5-b1-s64 | pass/pass | 13/9 (changed) | 13/9 | 68064/49608 | changed | gemm_pipeline_refused 9->3; opt_loops_refused 1->0; rctx_spmd_fallback 1->0; schedule_fallback 1->0 |
| model.gpt2_block/small/fp16-d128-h4-b1-s64 | pass/pass | 13/9 (changed) | 13/9 | 64200/46824 | changed | gemm_pipeline_refused 9->3; opt_loops_refused 1->0; rctx_spmd_fallback 1->0; schedule_fallback 1->0 |
| model.gpt2_block/tiny/fp16-d64-h4-b1-s16 | pass/pass | 13/9 (changed) | 12/9 | 42240/33976 | changed | gemm_pipeline_refused 8->5; opt_loops_refused 1->0; rctx_spmd_fallback 1->0; schedule_fallback 1->0 |
| model.llama_decode/hbm/fp16-b1-p512 | pass/pass | 84/92 (changed) | 32/34 | 67232/64928 | changed | gemm_pipeline_refused 24->26 |
| model.llama_decode/large/fp16-b1-p512 | pass/pass | 337/369 (changed) | 44/46 | 85784/83504 | changed | gemm_pipeline_refused 36->38 |
| model.llama_decode/medium/fp16-b1-p256 | pass/pass | 84/92 (changed) | 32/35 | 62280/60688 | changed | gemm_pipeline_refused 24->27 |
| model.llama_decode/small/fp16-b1-p128 | pass/pass | 84/92 (changed) | 32/35 | 55120/53040 | changed | gemm_pipeline_refused 24->27 |
| model.llama_decode/tiny/fp16-b1-p16 | pass/pass | 42/46 (changed) | 24/27 | 38616/41176 | changed | gemm_pipeline_refused 16->19 |
| model.llama_prefill/hbm/fp16-b1-s512 | pass/pass | 94/142 (changed) | 27/36 | 121784/111560 | changed | gemm_pipeline_refused 21->22; rctx_spmd_fallback 1->0; schedule_fallback 1->0 |
| model.llama_prefill/large/fp16-b1-s512 | pass/pass | 418/610 (changed) | 29/38 | 127536/117368 | changed | gemm_pipeline_refused 23->24; rctx_spmd_fallback 1->0; schedule_fallback 1->0 |
| model.llama_prefill/medium/fp16-b1-s64 | pass/pass | 78/74 (changed) | 25/24 | 109232/80360 | changed | gemm_pipeline_refused 19->16; rctx_spmd_fallback 1->0; schedule_fallback 1->0 |
| model.llama_prefill/small/fp16-b1-s64 | pass/pass | 78/74 (changed) | 25/24 | 96624/69296 | changed | gemm_pipeline_refused 19->16; rctx_spmd_fallback 1->0; schedule_fallback 1->0 |
| model.llama_prefill/tiny/fp16-b1-s16 | pass/pass | 40/38 (changed) | 20/20 | 61960/42432 | changed | rctx_spmd_fallback 1->0; schedule_fallback 1->0 |
| model.mlp/large/fp16-t512-d2048 | pass/pass | 4/4 | 4/4 | 27720/27960 | changed |  |
| model.mlp/medium/fp16-t128-d128 | pass/pass | 2/2 | 2/2 | 21712/21952 | changed |  |
| model.mlp/small/fp16-t64-d128 | pass/pass | 2/2 | 2/2 | 21728/21968 | changed |  |
| model.mlp/tiny/fp16-t16-d64 | pass/pass | 2/2 | 2/2 | 13864/14104 | changed |  |
| model.resnet_block/large/fp32-n8-c64-hw56 | pass/pass | 4/4 | 3/3 | 45056/45056 | unchanged |  |
| model.resnet_block/medium/fp32-n1-c24-hw16 | pass/pass | 4/4 | 3/3 | 35168/35168 | unchanged |  |
| model.resnet_block/small/fp32-n1-c16-hw16 | pass/pass | 4/4 | 3/3 | 34944/34944 | unchanged |  |
| model.resnet_block/tiny/fp32-n1-c8-hw8 | pass/pass | 4/4 | 3/3 | 36304/36304 | unchanged |  |
| op.add/hbm/fp16-n67108864 | pass/pass | 1/1 | 1/1 | 1128/1128 | unchanged |  |
| op.add/large/fp16-n16777216 | pass/pass | 1/1 | 1/1 | 1128/1128 | unchanged |  |
| op.add/medium/fp16-n49152 | pass/pass | 1/1 | 1/1 | 1128/1128 | unchanged |  |
| op.add/small/fp16-n16384 | pass/pass | 1/1 | 1/1 | 1128/1128 | unchanged |  |
| op.add/tiny/fp16-n1000 | pass/pass | 1/1 | 1/1 | 1016/1016 | unchanged |  |
| op.add/tiny/fp32-n256 | pass/pass | 1/1 | 1/1 | 344/344 | unchanged |  |
| op.argmax/large/fp16-r64-v128256 | pass/pass | 1/1 | 1/1 | 2712/2712 | unchanged |  |
| op.argmax/medium/fp16-r32-v4096 | pass/pass | 1/1 | 1/1 | 2704/2704 | unchanged |  |
| op.argmax/small/fp16-r8-v2048 | pass/pass | 1/1 | 1/1 | 2704/2704 | unchanged |  |
| op.argmax/tiny/fp16-r2-v256 | pass/pass | 1/1 | 1/1 | 2704/2704 | unchanged |  |
| op.argmax/xl/fp16-r16-v151936 | pass/pass | 1/1 | 1/1 | 2712/2712 | unchanged |  |
| op.attention_decode/large/fp16-b1-h32-l2048-d64 | pass/pass | 3/7 (changed) | 3/7 | 9264/14792 | changed | gemm_pipeline_refused 3->5 |
| op.attention_decode/medium/fp16-b1-h8-l256-d32 | pass/pass | 3/7 (changed) | 3/7 | 8992/12168 | changed | gemm_pipeline_refused 3->5 |
| op.attention_decode/small/fp16-b1-h4-l256-d32 | pass/pass | 3/7 (changed) | 3/7 | 8992/11704 | changed | gemm_pipeline_refused 3->5 |
| op.attention_decode/tiny/fp16-b1-h2-l16-d16 | pass/pass | 3/7 (changed) | 3/6 | 2016/7040 | changed | gemm_pipeline_refused 3->6 |
| op.attention_decode/xl/fp16-b1-h16-kv8-l2048-d128 | pass/pass | 3/5 (changed) | 3/5 | 9328/6392 | changed | gemm_pipeline_refused 3->5 |
| op.attention_decode/xl/fp16-b1-h16-kv8-l4096-d128 | pass/pass | 3/5 (changed) | 3/5 | 9328/6392 | changed | gemm_pipeline_refused 3->5 |
| op.attention_decode/xl/fp16-b1-h16-kv8-l8192-d128 | pass/pass | 3/5 (changed) | 3/5 | 9352/6400 | changed | gemm_pipeline_refused 3->5 |
| op.attention_prefill/large/fp16-b1-h32-s512-d64 | pass/pass | 7/16 (changed) | 7/13 | 37768/36304 | changed | gemm_pipeline_refused 7->5 |
| op.attention_prefill/medium/fp16-b1-h4-s96-d32 | pass/pass | 7/3 (changed) | 7/3 | 32152/10120 | changed | gemm_pipeline_refused 7->1 |
| op.attention_prefill/small/fp16-b1-h4-s64-d32 | pass/pass | 7/3 (changed) | 7/3 | 25312/9728 | changed | gemm_pipeline_refused 7->1 |
| op.attention_prefill/tiny/fp16-b1-h2-s16-d16 | pass/pass | 7/3 (changed) | 6/3 | 15400/8040 | changed | gemm_pipeline_refused 6->3 |
| op.attention_prefill/xl/fp16-b1-h16-kv8-s1024-d128 | pass/pass | 7/34 (changed) | 7/26 | 40152/71960 | changed | gemm_pipeline_refused 7->10 |
| op.attention_prefill/xl/fp16-b1-h16-kv8-s2048-d128 | pass/pass | 7/66 (changed) | 7/50 | 40504/141848 | changed | gemm_pipeline_refused 7->18 |
| op.bmm/large/fp16-b32-m512-k64-n512 | pass/pass | 1/1 | 1/1 | 3024/3144 | changed |  |
| op.bmm/medium/fp16-b16-m64-k32-n64 | pass/pass | 1/1 | 1/1 | 3024/3144 | changed |  |
| op.bmm/small/fp16-b8-m64-k32-n64 | pass/pass | 1/1 | 1/1 | 3024/3144 | changed |  |
| op.bmm/tiny/fp16-b2-m16-k16-n16 | pass/pass | 1/1 | 1/1 | 2592/2712 | changed |  |
| op.conv2d/large/fp32-n8-cin64-h56-w56-cout64 | pass/pass | 2/2 | 2/2 | 11416/11416 | unchanged |  |
| op.conv2d/medium/fp32-n1-cin24-h16-w16-cout24 | pass/pass | 2/2 | 2/2 | 10904/10904 | unchanged |  |
| op.conv2d/small/fp32-n1-cin16-h16-w16-cout16 | pass/pass | 2/2 | 2/2 | 10792/10792 | unchanged |  |
| op.conv2d/tiny/fp32-n1-cin4-h8-w8-cout8 | pass/pass | 2/2 | 2/2 | 11472/11472 | unchanged |  |
| op.copy/hbm/fp16-n67108864 | pass/pass | 1/1 | 1/1 | 800/800 | unchanged |  |
| op.cumsum/medium/fp32-r128-c256 | pass/pass | 1/1 | 1/1 | 592/592 | unchanged |  |
| op.cumsum/small/fp32-r64-c256 | pass/pass | 1/1 | 1/1 | 592/592 | unchanged |  |
| op.cumsum/tiny/fp32-r4-c64 | pass/pass | 1/1 | 1/1 | 592/592 | unchanged |  |
| op.embedding/hbm/fp16-v65536-d2048-t8192 | pass/pass | 1/1 | 1/1 | 2048/2048 | unchanged |  |
| op.embedding/large/fp16-v128256-d2048-t512 | pass/pass | 1/1 | 1/1 | 2064/2064 | unchanged |  |
| op.embedding/medium/fp16-v1024-d128-t256 | pass/pass | 1/1 | 1/1 | 2048/2048 | unchanged |  |
| op.embedding/small/fp16-v1024-d128-t64 | pass/pass | 1/1 | 1/1 | 2048/2048 | unchanged |  |
| op.embedding/tiny/fp16-v256-d64-t16 | pass/pass | 1/1 | 1/1 | 3112/3112 | unchanged |  |
| op.embedding/xl/fp16-v151936-d2048-t2048 | pass/pass | 1/1 | 1/1 | 2064/2064 | unchanged |  |
| op.fp8_act_quant/xl/fp8-m2048-k2048 | pass/pass | 1/1 | 1/1 | 1624/1624 | unchanged |  |
| op.fp8_act_quant/xl/fp8-m2048-k6144 | pass/pass | 1/1 | 1/1 | 1624/1624 | unchanged |  |
| op.fp8_linear/xl/fp8-m1-k2048-n12288 | pass/pass | 1/1 | 1/1 | 39920/29544 | changed |  |
| op.fp8_linear/xl/fp8-m1-k2048-n151936 | pass/pass | 1/1 | 1/1 | 39920/29544 | changed |  |
| op.fp8_linear/xl/fp8-m1-k2048-n4096 | pass/pass | 1/1 | 1/1 | 39920/29544 | changed |  |
| op.fp8_linear/xl/fp8-m1-k6144-n2048 | pass/pass | 1/1 | 1/1 | 39920/29544 | changed |  |
| op.fp8_linear/xl/fp8-m16-k2048-n12288 | pass/pass | 1/1 | 1/1 | 63640/50072 | changed |  |
| op.fp8_linear/xl/fp8-m16-k2048-n151936 | pass/pass | 1/1 | 1/1 | 63640/50072 | changed |  |
| op.fp8_linear/xl/fp8-m16-k6144-n2048 | pass/pass | 1/1 | 1/1 | 63640/50072 | changed |  |
| op.fp8_linear/xl/fp8-m2048-k2048-n12288 | pass/pass | 1/1 | 1/1 | 63688/50072 | changed |  |
| op.fp8_linear/xl/fp8-m2048-k2048-n2048 | pass/pass | 1/1 | 1/1 | 63688/50072 | changed |  |
| op.fp8_linear/xl/fp8-m2048-k2048-n4096 | pass/pass | 1/1 | 1/1 | 63688/50072 | changed |  |
| op.fp8_linear/xl/fp8-m2048-k6144-n2048 | pass/pass | 1/1 | 1/1 | 63688/50072 | changed |  |
| op.fp8_linear/xl/fp8-m512-k2048-n12288 | pass/pass | 1/1 | 1/1 | 63688/50072 | changed |  |
| op.fp8_linear/xl/fp8-m512-k6144-n2048 | pass/pass | 1/1 | 1/1 | 63688/50072 | changed |  |
| op.gelu_tanh/large/fp16-n16777216 | pass/pass | 1/1 | 1/1 | 4584/4584 | unchanged |  |
| op.gelu_tanh/medium/fp16-n65536 | pass/pass | 1/1 | 1/1 | 4584/4584 | unchanged |  |
| op.gelu_tanh/small/fp16-n16384 | pass/pass | 1/1 | 1/1 | 4584/4584 | unchanged |  |
| op.gelu_tanh/tiny/fp16-n256 | pass/pass | 1/1 | 1/1 | 936/936 | unchanged |  |
| op.gemv/hbm/fp16-k4096-n11008 | pass/pass | 1/1 | 1/1 | 3976/4088 | changed |  |
| op.gemv/large/fp16-k2048-n8192 | pass/pass | 1/1 | 1/1 | 3736/3856 | changed |  |
| op.gemv/medium/fp16-k320-n448 | pass/pass | 1/1 | 1/1 | 3976/4088 | changed |  |
| op.gemv/small/fp16-k256-n512 | pass/pass | 1/1 | 1/1 | 3720/3840 | changed |  |
| op.gemv/tiny/fp16-k64-n64 | pass/pass | 1/1 | 1/1 | 2840/2960 | changed |  |
| op.gemv/xl/fp16-k2048-n151936 | pass/pass | 1/1 | 1/1 | 4000/4112 | changed |  |
| op.layernorm/large/fp16-r512-d2048 | pass/pass | 1/1 | 1/1 | 14928/14928 | unchanged |  |
| op.layernorm/medium/fp16-r128-d512 | pass/pass | 1/1 | 1/1 | 1528/1528 | unchanged |  |
| op.layernorm/small/fp16-r64-d256 | pass/pass | 1/1 | 1/1 | 1528/1528 | unchanged |  |
| op.layernorm/tiny/fp16-r4-d64 | pass/pass | 1/1 | 1/1 | 1048/1048 | unchanged |  |
| op.linear/hbm/fp16-m512-k4096-n11008 | pass/pass | 2/2 | 2/2 | 8984/9104 | changed |  |
| op.linear/large/fp16-m512-k2048-n8192 | pass/pass | 2/2 | 2/2 | 7200/7320 | changed |  |
| op.linear/medium/fp16-m128-k320-n256 | pass/pass | 1/1 | 1/1 | 4704/4824 | changed |  |
| op.linear/small/fp16-m64-k256-n256 | pass/pass | 1/1 | 1/1 | 4704/4824 | changed |  |
| op.linear/tiny/fp16-m16-k64-n64 | pass/pass | 1/1 | 1/1 | 3912/4032 | changed |  |
| op.linear/xl/fp16-m2048-k2048-n6144-bias0 | pass/pass | 2/2 | 2/2 | 7784/7904 | changed |  |
| op.matmul/hbm/fp16-m4096-k4096-n4096 | pass/pass | 1/1 | 1/1 | 4056/4176 | changed |  |
| op.matmul/large/fp16-m2048-k2048-n2048 | pass/pass | 1/1 | 1/1 | 3928/4048 | changed |  |
| op.matmul/large/fp32-m2048-k2048-n2048 | pass/pass | 1/1 | 1/1 | 7680/7800 | changed |  |
| op.matmul/medium/fp16-m128-k192-n128 | pass/pass | 1/1 | 1/1 | 3784/3904 | changed |  |
| op.matmul/medium/fp32-m128-k192-n128 | pass/pass | 1/1 | 1/1 | 7192/7312 | changed |  |
| op.matmul/small/fp16-m64-k128-n128 | pass/pass | 1/1 | 1/1 | 3784/3904 | changed |  |
| op.matmul/small/fp32-m64-k128-n128 | pass/pass | 1/1 | 1/1 | 7200/7320 | changed |  |
| op.matmul/tiny/fp16-m16-k32-n16 | pass/pass | 1/1 | 1/1 | 2752/2872 | changed |  |
| op.matmul/tiny/fp32-m16-k32-n16 | pass/pass | 1/1 | 1/1 | 7064/7184 | changed |  |
| op.rmsnorm/hbm/fp16-r8192-d4096 | pass/pass | 1/1 | 1/1 | 1000/1000 | unchanged |  |
| op.rmsnorm/large/fp16-r512-d2048 | pass/pass | 1/1 | 1/1 | 1000/1000 | unchanged |  |
| op.rmsnorm/medium/fp16-r128-d512 | pass/pass | 1/1 | 1/1 | 1000/1000 | unchanged |  |
| op.rmsnorm/small/fp16-r64-d256 | pass/pass | 1/1 | 1/1 | 1000/1000 | unchanged |  |
| op.rmsnorm/tiny/fp16-r4-d64 | pass/pass | 1/1 | 1/1 | 800/800 | unchanged |  |
| op.rmsnorm_residual/xl/fp16-r2048-d2048 | pass/pass | 1/1 | 1/1 | 2024/2024 | unchanged |  |
| op.rope/large/fp16-b1-h32-s512-d64 | pass/pass | 3/3 | 3/3 | 5664/5664 | unchanged |  |
| op.rope/medium/fp16-b1-h8-s128-d32 | pass/pass | 3/3 | 3/3 | 5664/5664 | unchanged |  |
| op.rope/small/fp16-b1-h4-s64-d32 | pass/pass | 3/3 | 3/3 | 5664/5664 | unchanged |  |
| op.rope/tiny/fp16-b1-h2-s16-d16 | pass/pass | 3/3 | 3/3 | 2168/2168 | unchanged |  |
| op.rope/xl/fp16-b1-h16-s2048-d128 | pass/pass | 3/3 | 3/3 | 5696/5696 | unchanged |  |
| op.silu/hbm/fp16-n67108864 | pass/pass | 1/1 | 1/1 | 2832/2832 | unchanged |  |
| op.silu/large/fp16-n16777216 | pass/pass | 1/1 | 1/1 | 2832/2832 | unchanged |  |
| op.silu/medium/fp16-n65536 | pass/pass | 1/1 | 1/1 | 2832/2832 | unchanged |  |
| op.silu/small/fp16-n16384 | pass/pass | 1/1 | 1/1 | 2832/2832 | unchanged |  |
| op.silu/tiny/fp16-n256 | pass/pass | 1/1 | 1/1 | 624/624 | unchanged |  |
| op.softmax/hbm/fp16-r4096-c8192 | pass/pass | 1/1 | 1/1 | 2360/2360 | unchanged |  |
| op.softmax/large/fp16-r4096-c4096 | pass/pass | 1/1 | 1/1 | 2336/2336 | unchanged |  |
| op.softmax/medium/fp16-r80-c512 | pass/pass | 1/1 | 1/1 | 2352/2352 | unchanged |  |
| op.softmax/small/fp16-r64-c512 | pass/pass | 1/1 | 1/1 | 2352/2352 | unchanged |  |
| op.softmax/tiny/fp16-r4-c64 | pass/pass | 1/1 | 1/1 | 1168/1168 | unchanged |  |
| op.softmax/tiny/fp32-r3-c37 | pass/pass | 1/1 | 1/1 | 944/944 | unchanged |  |
| op.swiglu/large/fp16-n16777216 | pass/pass | 1/1 | 1/1 | 3240/3240 | unchanged |  |
| op.swiglu/medium/fp16-n49152 | pass/pass | 1/1 | 1/1 | 3240/3240 | unchanged |  |
| op.swiglu/small/fp16-n16384 | pass/pass | 1/1 | 1/1 | 3240/3240 | unchanged |  |
| op.swiglu/tiny/fp16-n256 | pass/pass | 1/1 | 1/1 | 712/712 | unchanged |  |
| op.swiglu/xl/fp16-r2048-i6144 | pass/pass | 1/1 | 1/1 | 3240/3240 | unchanged |  |
| op.transpose/hbm/fp32-r8192-c8192 | pass/pass | 1/1 | 1/1 | 2272/2272 | unchanged |  |
| op.transpose/large/fp32-r4096-c4096 | pass/pass | 1/1 | 1/1 | 2272/2272 | unchanged |  |
| op.transpose/medium/fp32-r160-c256 | pass/pass | 1/1 | 1/1 | 3760/3760 | unchanged |  |
| op.transpose/small/fp32-r128-c256 | pass/pass | 1/1 | 1/1 | 3760/3760 | unchanged |  |
| op.transpose/tiny/fp32-r32-c32 | pass/pass | 1/1 | 1/1 | 3744/3744 | unchanged |  |
