| point | head cyc | cand cyc | head/cand | status head/cand | max_rel_err equal |
|---|---|---|---|---|---|
| model.gpt2_block/tiny/fp16-d64-h4-b1-s16 | 151487 | 143773 | 1.054 | pass/pass | True |
| model.llama_decode/tiny/fp16-b1-p16 | 170431 | 166814 | 1.022 | pass/pass | True |
| model.llama_prefill/tiny/fp16-b1-s16 | 465864 | 308660 | 1.509 | pass/pass | True |
| model.mlp/tiny/fp16-t16-d64 | 61050 | 60196 | 1.014 | pass/pass | True |
| model.resnet_block/tiny/fp32-n1-c8-hw8 | 113361 | 113315 | 1.000 | pass/pass | True |
| op.add/tiny/fp16-n1000 | 2337 | 2337 | 1.000 | pass/pass | True |
| op.add/tiny/fp32-n256 | 802 | 802 | 1.000 | pass/pass | True |
| op.argmax/tiny/fp16-r2-v256 | 1994 | 1984 | 1.005 | pass/pass | True |
| op.attention_decode/tiny/fp16-b1-h2-l16-d16 | 7455 | 7263 | 1.026 | pass/pass | True |
| op.attention_prefill/tiny/fp16-b1-h2-s16-d16 | 22514 | 21993 | 1.024 | pass/pass | True |
| op.bmm/tiny/fp16-b2-m16-k16-n16 | 1864 | 1838 | 1.014 | pass/pass | True |
| op.conv2d/tiny/fp32-n1-cin4-h8-w8-cout8 | 45237 | 45086 | 1.003 | pass/pass | True |
| op.cumsum/tiny/fp32-r4-c64 | 1048 | 1036 | 1.012 | pass/pass | True |
| op.embedding/tiny/fp16-v256-d64-t16 | 4156 | 4156 | 1.000 | pass/pass | True |
| op.gelu_tanh/tiny/fp16-n256 | 1764 | 1696 | 1.040 | pass/pass | True |
| op.gemv/tiny/fp16-k64-n64 | 4760 | 4820 | 0.988 | pass/pass | True |
| op.layernorm/tiny/fp16-r4-d64 | 1791 | 1582 | 1.132 | pass/pass | True |
| op.linear/tiny/fp16-m16-k64-n64 | 5575 | 5554 | 1.004 | pass/pass | True |
| op.matmul/tiny/fp16-m16-k32-n16 | 1007 | 993 | 1.014 | pass/pass | True |
| op.matmul/tiny/fp32-m16-k32-n16 | 3024 | 3010 | 1.005 | pass/pass | True |
| op.rmsnorm/tiny/fp16-r4-d64 | 1409 | 1077 | 1.308 | pass/pass | True |
| op.rope/tiny/fp16-b1-h2-s16-d16 | 3724 | 3724 | 1.000 | pass/pass | True |
| op.silu/tiny/fp16-n256 | 1561 | 1533 | 1.018 | pass/pass | True |
| op.softmax/tiny/fp16-r4-c64 | 2579 | 1836 | 1.405 | pass/pass | True |
| op.softmax/tiny/fp32-r3-c37 | 1279 | 1291 | 0.991 | pass/pass | True |
| op.swiglu/tiny/fp16-n256 | 1775 | 1747 | 1.016 | pass/pass | True |
| op.transpose/tiny/fp32-r32-c32 | 2208 | 2196 | 1.005 | pass/pass | True |

points compared 27 of 27; geomean head/cand 1.0530; slower by more than 2 %: none; numerics differ (max_rel_err): none
