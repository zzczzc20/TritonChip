| point | status base/cand | base cycles | cand cycles | base/cand | max_rel_err base | max_rel_err cand | tol |
|---|---|---|---|---|---|---|---|
| model.gpt2_block/tiny/fp16-d64-h4-b1-s16 | pass/pass | 143773 | 111654 | 1.288 | 0.00028864731984040254 | 0.00028864731984040254 | 0.05 |
| model.llama_decode/tiny/fp16-b1-p16 | pass/pass | 166814 | 169290 | 0.985 | 0.0002503395080566406 | 0.00025419890880584717 | 0.05 |
| model.llama_prefill/tiny/fp16-b1-s16 | pass/pass | 308660 | 206618 | 1.494 | 0.0002256929874420166 | 0.0002256929874420166 | 0.05 |
| op.attention_decode/small/fp16-b1-h4-l256-d32 | pass/pass | 251296 | 118274 | 2.125 | 9.641051292419434e-05 | 0.0002969503402709961 | 0.02 |
| op.attention_decode/tiny/fp16-b1-h2-l16-d16 | pass/pass | 7263 | 6690 | 1.086 | 0.0002162456512451172 | 0.0004126429557800293 | 0.02 |
| op.attention_prefill/small/fp16-b1-h4-s64-d32 | pass/pass | 579755 | 212219 | 2.732 | 0.00030923458085006274 | 0.00043023275760664995 | 0.02 |
| op.attention_prefill/tiny/fp16-b1-h2-s16-d16 | pass/pass | 21993 | 8332 | 2.640 | 0.0002356018538251215 | 0.0004580165973911657 | 0.02 |

points compared 7; geomean base/cand 1.6372; slower by more than 2 %: none
