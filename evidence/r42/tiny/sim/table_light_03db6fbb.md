| point | head cyc | cand cyc | head/cand | status head/cand | max_rel_err equal |
|---|---|---|---|---|---|
| model.gpt2_block/tiny/fp16-d64-h4-b1-s16 | 173811 | None | - | pass/None | False |
| model.llama_decode/tiny/fp16-b1-p16 | 177017 | None | - | pass/None | False |
| op.add/tiny/fp16-n1000 | 2370 | 2370 | 1.000 | pass/pass | True |
| op.add/tiny/fp32-n256 | 825 | 825 | 1.000 | pass/pass | True |
| op.argmax/tiny/fp16-r2-v256 | 1996 | 1986 | 1.005 | pass/pass | True |
| op.attention_decode/tiny/fp16-b1-h2-l16-d16 | 9181 | 8932 | 1.028 | pass/pass | True |
| op.attention_prefill/tiny/fp16-b1-h2-s16-d16 | 23363 | 23475 | 0.995 | pass/pass | True |
| op.bmm/tiny/fp16-b2-m16-k16-n16 | 1864 | 1838 | 1.014 | pass/pass | True |
| op.cumsum/tiny/fp32-r4-c64 | 1075 | 1063 | 1.011 | pass/pass | True |
| op.embedding/tiny/fp16-v256-d64-t16 | 4248 | 4248 | 1.000 | pass/pass | True |
| op.gelu_tanh/tiny/fp16-n256 | 1972 | 1825 | 1.081 | pass/pass | True |
| op.gemv/tiny/fp16-k64-n64 | 4760 | 4820 | 0.988 | pass/pass | True |
| op.layernorm/tiny/fp16-r4-d64 | 2043 | 1683 | 1.214 | pass/pass | True |
| op.linear/tiny/fp16-m16-k64-n64 | 5575 | 5554 | 1.004 | pass/pass | True |
| op.matmul/tiny/fp16-m16-k32-n16 | 1007 | 993 | 1.014 | pass/pass | True |
| op.matmul/tiny/fp32-m16-k32-n16 | 3184 | 3170 | 1.004 | pass/pass | True |
| op.rmsnorm/tiny/fp16-r4-d64 | 1406 | 1217 | 1.155 | pass/pass | True |
| op.rope/tiny/fp16-b1-h2-s16-d16 | 3863 | 3863 | 1.000 | pass/pass | True |
| op.silu/tiny/fp16-n256 | 1462 | 1417 | 1.032 | pass/pass | True |
| op.softmax/tiny/fp16-r4-c64 | 2465 | 2400 | 1.027 | pass/pass | True |
| op.softmax/tiny/fp32-r3-c37 | 1340 | 1276 | 1.050 | pass/pass | True |
| op.swiglu/tiny/fp16-n256 | 1660 | 1611 | 1.030 | pass/pass | True |
| op.transpose/tiny/fp32-r32-c32 | 2268 | 2256 | 1.005 | pass/pass | True |

points compared 21 of 23; geomean head/cand 1.0300; slower by more than 2 %: none; numerics differ (max_rel_err): none
