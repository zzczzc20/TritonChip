| point | status | kernels (ctl/new) | launches (ctl/new) | changed kernels (text/structure) |
|---|---|---|---|---|
| model.fp8_decoder_decode/xl/fp8-b1-p2048-layers28 | changed | 50/52 | 618/674 (launch count changed) | 65/6 |
| model.fp8_decoder_prefill/xl/fp8-b1-s2048-layers4 | changed | 22/67 | 82/322 (launch count changed) | 75/4 |
| model.fp8_decoder_prefill/xl/fp8-b1-s512-layers28 | changed | 22/31 | 562/898 (launch count changed) | 39/4 |
| model.fp8_layer_decode/xl/fp8-b1-p2048-layers1 | changed | 15/17 | 22/24 (launch count changed) | 24/2 |
| model.fp8_layer_prefill/xl/fp8-b1-s512-layers1 | changed | 17/26 | 23/35 (launch count changed) | 27/4 |
| model.gpt2_block/large/fp16-d1024-h16-b1-s512 | changed | 17/23 | 17/26 (launch count changed) | 33/2 |
| model.gpt2_block/medium/fp16-d160-h5-b1-s64 | changed | 13/9 | 13/9 (launch count changed) | 19/0 |
| model.gpt2_block/small/fp16-d128-h4-b1-s64 | changed | 13/9 | 13/9 (launch count changed) | 19/0 |
| model.gpt2_block/tiny/fp16-d64-h4-b1-s16 | changed | 12/9 | 13/9 (launch count changed) | 17/1 |
| model.llama_decode/hbm/fp16-b1-p512 | changed | 32/34 | 84/92 (launch count changed) | 54/2 |
| model.llama_decode/large/fp16-b1-p512 | changed | 44/46 | 337/369 (launch count changed) | 66/3 |
| model.llama_decode/medium/fp16-b1-p256 | changed | 32/35 | 84/92 (launch count changed) | 52/5 |
| model.llama_decode/small/fp16-b1-p128 | changed | 32/35 | 84/92 (launch count changed) | 52/5 |
| model.llama_decode/tiny/fp16-b1-p16 | changed | 24/27 | 42/46 (launch count changed) | 49/0 |
| model.llama_prefill/hbm/fp16-b1-s512 | changed | 27/36 | 94/142 (launch count changed) | 46/3 |
| model.llama_prefill/large/fp16-b1-s512 | changed | 29/38 | 418/610 (launch count changed) | 48/3 |
| model.llama_prefill/medium/fp16-b1-s64 | changed | 25/24 | 78/74 (launch count changed) | 30/7 |
| model.llama_prefill/small/fp16-b1-s64 | changed | 25/24 | 78/74 (launch count changed) | 30/7 |
| model.llama_prefill/tiny/fp16-b1-s16 | changed | 20/20 | 40/38 (launch count changed) | 15/1 |
| model.mlp/large/fp16-t512-d2048 | changed | 4/4 | 4/4 | 2/0 |
| model.mlp/medium/fp16-t128-d128 | changed | 2/2 | 2/2 | 2/0 |
| model.mlp/small/fp16-t64-d128 | changed | 2/2 | 2/2 | 2/0 |
| model.mlp/tiny/fp16-t16-d64 | changed | 2/2 | 2/2 | 2/0 |
| model.resnet_block/large/fp32-n8-c64-hw56 | unchanged | 3/3 | 4/4 | 0/0 |
| model.resnet_block/medium/fp32-n1-c24-hw16 | unchanged | 3/3 | 4/4 | 0/0 |
| model.resnet_block/small/fp32-n1-c16-hw16 | unchanged | 3/3 | 4/4 | 0/0 |
| model.resnet_block/tiny/fp32-n1-c8-hw8 | unchanged | 3/3 | 4/4 | 0/0 |
| op.add/hbm/fp16-n67108864 | unchanged | 1/1 | 1/1 | 0/0 |
| op.add/large/fp16-n16777216 | unchanged | 1/1 | 1/1 | 0/0 |
| op.add/medium/fp16-n49152 | unchanged | 1/1 | 1/1 | 0/0 |
| op.add/small/fp16-n16384 | unchanged | 1/1 | 1/1 | 0/0 |
| op.add/tiny/fp16-n1000 | unchanged | 1/1 | 1/1 | 0/0 |
| op.add/tiny/fp32-n256 | unchanged | 1/1 | 1/1 | 0/0 |
| op.argmax/large/fp16-r64-v128256 | unchanged | 1/1 | 1/1 | 0/0 |
| op.argmax/medium/fp16-r32-v4096 | unchanged | 1/1 | 1/1 | 0/0 |
| op.argmax/small/fp16-r8-v2048 | unchanged | 1/1 | 1/1 | 0/0 |
| op.argmax/tiny/fp16-r2-v256 | unchanged | 1/1 | 1/1 | 0/0 |
| op.argmax/xl/fp16-r16-v151936 | unchanged | 1/1 | 1/1 | 0/0 |
| op.attention_decode/large/fp16-b1-h32-l2048-d64 | changed | 3/7 | 3/7 (launch count changed) | 10/0 |
| op.attention_decode/medium/fp16-b1-h8-l256-d32 | changed | 3/7 | 3/7 (launch count changed) | 10/0 |
| op.attention_decode/small/fp16-b1-h4-l256-d32 | changed | 3/7 | 3/7 (launch count changed) | 10/0 |
| op.attention_decode/tiny/fp16-b1-h2-l16-d16 | changed | 3/6 | 3/7 (launch count changed) | 9/0 |
| op.attention_decode/xl/fp16-b1-h16-kv8-l2048-d128 | changed | 3/5 | 3/5 (launch count changed) | 7/1 |
| op.attention_decode/xl/fp16-b1-h16-kv8-l4096-d128 | changed | 3/5 | 3/5 (launch count changed) | 7/1 |
| op.attention_decode/xl/fp16-b1-h16-kv8-l8192-d128 | changed | 3/5 | 3/5 (launch count changed) | 7/1 |
| op.attention_prefill/large/fp16-b1-h32-s512-d64 | changed | 7/13 | 7/16 (launch count changed) | 18/2 |
| op.attention_prefill/medium/fp16-b1-h4-s96-d32 | changed | 7/3 | 7/3 (launch count changed) | 9/1 |
| op.attention_prefill/small/fp16-b1-h4-s64-d32 | changed | 7/3 | 7/3 (launch count changed) | 9/1 |
| op.attention_prefill/tiny/fp16-b1-h2-s16-d16 | changed | 6/3 | 7/3 (launch count changed) | 8/1 |
| op.attention_prefill/xl/fp16-b1-h16-kv8-s1024-d128 | changed | 7/26 | 7/34 (launch count changed) | 32/1 |
| op.attention_prefill/xl/fp16-b1-h16-kv8-s2048-d128 | changed | 7/50 | 7/66 (launch count changed) | 56/1 |
| op.bmm/large/fp16-b32-m512-k64-n512 | changed | 1/1 | 1/1 | 1/0 |
| op.bmm/medium/fp16-b16-m64-k32-n64 | changed | 1/1 | 1/1 | 1/0 |
| op.bmm/small/fp16-b8-m64-k32-n64 | changed | 1/1 | 1/1 | 1/0 |
| op.bmm/tiny/fp16-b2-m16-k16-n16 | changed | 1/1 | 1/1 | 1/0 |
| op.conv2d/large/fp32-n8-cin64-h56-w56-cout64 | unchanged | 2/2 | 2/2 | 0/0 |
| op.conv2d/medium/fp32-n1-cin24-h16-w16-cout24 | unchanged | 2/2 | 2/2 | 0/0 |
| op.conv2d/small/fp32-n1-cin16-h16-w16-cout16 | unchanged | 2/2 | 2/2 | 0/0 |
| op.conv2d/tiny/fp32-n1-cin4-h8-w8-cout8 | unchanged | 2/2 | 2/2 | 0/0 |
| op.copy/hbm/fp16-n67108864 | unchanged | 1/1 | 1/1 | 0/0 |
| op.cumsum/medium/fp32-r128-c256 | unchanged | 1/1 | 1/1 | 0/0 |
| op.cumsum/small/fp32-r64-c256 | unchanged | 1/1 | 1/1 | 0/0 |
| op.cumsum/tiny/fp32-r4-c64 | unchanged | 1/1 | 1/1 | 0/0 |
| op.embedding/hbm/fp16-v65536-d2048-t8192 | unchanged | 1/1 | 1/1 | 0/0 |
| op.embedding/large/fp16-v128256-d2048-t512 | unchanged | 1/1 | 1/1 | 0/0 |
| op.embedding/medium/fp16-v1024-d128-t256 | unchanged | 1/1 | 1/1 | 0/0 |
| op.embedding/small/fp16-v1024-d128-t64 | unchanged | 1/1 | 1/1 | 0/0 |
| op.embedding/tiny/fp16-v256-d64-t16 | unchanged | 1/1 | 1/1 | 0/0 |
| op.embedding/xl/fp16-v151936-d2048-t2048 | unchanged | 1/1 | 1/1 | 0/0 |
| op.fp8_act_quant/xl/fp8-m2048-k2048 | unchanged | 1/1 | 1/1 | 0/0 |
| op.fp8_act_quant/xl/fp8-m2048-k6144 | unchanged | 1/1 | 1/1 | 0/0 |
| op.fp8_linear/xl/fp8-m1-k2048-n12288 | changed | 1/1 | 1/1 | 1/1 |
| op.fp8_linear/xl/fp8-m1-k2048-n151936 | changed | 1/1 | 1/1 | 1/1 |
| op.fp8_linear/xl/fp8-m1-k2048-n4096 | changed | 1/1 | 1/1 | 1/1 |
| op.fp8_linear/xl/fp8-m1-k6144-n2048 | changed | 1/1 | 1/1 | 1/1 |
| op.fp8_linear/xl/fp8-m16-k2048-n12288 | changed | 1/1 | 1/1 | 1/1 |
| op.fp8_linear/xl/fp8-m16-k2048-n151936 | changed | 1/1 | 1/1 | 1/1 |
| op.fp8_linear/xl/fp8-m16-k6144-n2048 | changed | 1/1 | 1/1 | 1/1 |
| op.fp8_linear/xl/fp8-m2048-k2048-n12288 | changed | 1/1 | 1/1 | 1/1 |
| op.fp8_linear/xl/fp8-m2048-k2048-n2048 | changed | 1/1 | 1/1 | 1/1 |
| op.fp8_linear/xl/fp8-m2048-k2048-n4096 | changed | 1/1 | 1/1 | 1/1 |
| op.fp8_linear/xl/fp8-m2048-k6144-n2048 | changed | 1/1 | 1/1 | 1/1 |
| op.fp8_linear/xl/fp8-m512-k2048-n12288 | changed | 1/1 | 1/1 | 1/1 |
| op.fp8_linear/xl/fp8-m512-k6144-n2048 | changed | 1/1 | 1/1 | 1/1 |
| op.gelu_tanh/large/fp16-n16777216 | unchanged | 1/1 | 1/1 | 0/0 |
| op.gelu_tanh/medium/fp16-n65536 | unchanged | 1/1 | 1/1 | 0/0 |
| op.gelu_tanh/small/fp16-n16384 | unchanged | 1/1 | 1/1 | 0/0 |
| op.gelu_tanh/tiny/fp16-n256 | unchanged | 1/1 | 1/1 | 0/0 |
| op.gemv/hbm/fp16-k4096-n11008 | changed | 1/1 | 1/1 | 1/0 |
| op.gemv/large/fp16-k2048-n8192 | changed | 1/1 | 1/1 | 1/0 |
| op.gemv/medium/fp16-k320-n448 | changed | 1/1 | 1/1 | 1/0 |
| op.gemv/small/fp16-k256-n512 | changed | 1/1 | 1/1 | 1/0 |
| op.gemv/tiny/fp16-k64-n64 | changed | 1/1 | 1/1 | 1/0 |
| op.gemv/xl/fp16-k2048-n151936 | changed | 1/1 | 1/1 | 1/0 |
| op.layernorm/large/fp16-r512-d2048 | unchanged | 1/1 | 1/1 | 0/0 |
| op.layernorm/medium/fp16-r128-d512 | unchanged | 1/1 | 1/1 | 0/0 |
| op.layernorm/small/fp16-r64-d256 | unchanged | 1/1 | 1/1 | 0/0 |
| op.layernorm/tiny/fp16-r4-d64 | unchanged | 1/1 | 1/1 | 0/0 |
| op.linear/hbm/fp16-m512-k4096-n11008 | changed | 2/2 | 2/2 | 1/0 |
| op.linear/large/fp16-m512-k2048-n8192 | changed | 2/2 | 2/2 | 1/0 |
| op.linear/medium/fp16-m128-k320-n256 | changed | 1/1 | 1/1 | 1/0 |
| op.linear/small/fp16-m64-k256-n256 | changed | 1/1 | 1/1 | 1/0 |
| op.linear/tiny/fp16-m16-k64-n64 | changed | 1/1 | 1/1 | 1/0 |
| op.linear/xl/fp16-m2048-k2048-n6144-bias0 | changed | 2/2 | 2/2 | 1/0 |
| op.matmul/hbm/fp16-m4096-k4096-n4096 | changed | 1/1 | 1/1 | 1/0 |
| op.matmul/large/fp16-m2048-k2048-n2048 | changed | 1/1 | 1/1 | 1/0 |
| op.matmul/large/fp32-m2048-k2048-n2048 | changed | 1/1 | 1/1 | 1/0 |
| op.matmul/medium/fp16-m128-k192-n128 | changed | 1/1 | 1/1 | 1/0 |
| op.matmul/medium/fp32-m128-k192-n128 | changed | 1/1 | 1/1 | 1/0 |
| op.matmul/small/fp16-m64-k128-n128 | changed | 1/1 | 1/1 | 1/0 |
| op.matmul/small/fp32-m64-k128-n128 | changed | 1/1 | 1/1 | 1/0 |
| op.matmul/tiny/fp16-m16-k32-n16 | changed | 1/1 | 1/1 | 1/0 |
| op.matmul/tiny/fp32-m16-k32-n16 | changed | 1/1 | 1/1 | 1/0 |
| op.rmsnorm/hbm/fp16-r8192-d4096 | unchanged | 1/1 | 1/1 | 0/0 |
| op.rmsnorm/large/fp16-r512-d2048 | unchanged | 1/1 | 1/1 | 0/0 |
| op.rmsnorm/medium/fp16-r128-d512 | unchanged | 1/1 | 1/1 | 0/0 |
| op.rmsnorm/small/fp16-r64-d256 | unchanged | 1/1 | 1/1 | 0/0 |
| op.rmsnorm/tiny/fp16-r4-d64 | unchanged | 1/1 | 1/1 | 0/0 |
| op.rmsnorm_residual/xl/fp16-r2048-d2048 | unchanged | 1/1 | 1/1 | 0/0 |
| op.rope/large/fp16-b1-h32-s512-d64 | unchanged | 3/3 | 3/3 | 0/0 |
| op.rope/medium/fp16-b1-h8-s128-d32 | unchanged | 3/3 | 3/3 | 0/0 |
| op.rope/small/fp16-b1-h4-s64-d32 | unchanged | 3/3 | 3/3 | 0/0 |
| op.rope/tiny/fp16-b1-h2-s16-d16 | unchanged | 3/3 | 3/3 | 0/0 |
| op.rope/xl/fp16-b1-h16-s2048-d128 | unchanged | 3/3 | 3/3 | 0/0 |
| op.silu/hbm/fp16-n67108864 | unchanged | 1/1 | 1/1 | 0/0 |
| op.silu/large/fp16-n16777216 | unchanged | 1/1 | 1/1 | 0/0 |
| op.silu/medium/fp16-n65536 | unchanged | 1/1 | 1/1 | 0/0 |
| op.silu/small/fp16-n16384 | unchanged | 1/1 | 1/1 | 0/0 |
| op.silu/tiny/fp16-n256 | unchanged | 1/1 | 1/1 | 0/0 |
| op.softmax/hbm/fp16-r4096-c8192 | unchanged | 1/1 | 1/1 | 0/0 |
| op.softmax/large/fp16-r4096-c4096 | unchanged | 1/1 | 1/1 | 0/0 |
| op.softmax/medium/fp16-r80-c512 | unchanged | 1/1 | 1/1 | 0/0 |
| op.softmax/small/fp16-r64-c512 | unchanged | 1/1 | 1/1 | 0/0 |
| op.softmax/tiny/fp16-r4-c64 | unchanged | 1/1 | 1/1 | 0/0 |
| op.softmax/tiny/fp32-r3-c37 | unchanged | 1/1 | 1/1 | 0/0 |
| op.swiglu/large/fp16-n16777216 | unchanged | 1/1 | 1/1 | 0/0 |
| op.swiglu/medium/fp16-n49152 | unchanged | 1/1 | 1/1 | 0/0 |
| op.swiglu/small/fp16-n16384 | unchanged | 1/1 | 1/1 | 0/0 |
| op.swiglu/tiny/fp16-n256 | unchanged | 1/1 | 1/1 | 0/0 |
| op.swiglu/xl/fp16-r2048-i6144 | unchanged | 1/1 | 1/1 | 0/0 |
| op.transpose/hbm/fp32-r8192-c8192 | unchanged | 1/1 | 1/1 | 0/0 |
| op.transpose/large/fp32-r4096-c4096 | unchanged | 1/1 | 1/1 | 0/0 |
| op.transpose/medium/fp32-r160-c256 | unchanged | 1/1 | 1/1 | 0/0 |
| op.transpose/small/fp32-r128-c256 | unchanged | 1/1 | 1/1 | 0/0 |
| op.transpose/tiny/fp32-r32-c32 | unchanged | 1/1 | 1/1 | 0/0 |
