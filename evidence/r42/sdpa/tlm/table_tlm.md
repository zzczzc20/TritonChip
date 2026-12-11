# TLM (SystemC/TLM model; the nt worker's tnca-chip build, 3 cores) -- head (unchanged R42 7a6b137b) vs candidate (afb41f7d). domain: model.
# Family status (evidence/r42/dse/REPORT.md, model/board on the validation set): usable gpt2_block 1.06, llama_decode 0.86, llama_prefill 0.96; attention_decode 0.81 (borderline, model too fast); attention_prefill 1.35 (NOT usable, model too slow); proxies (tools/r42/sdpa/proxy_points.py) are not registered points; "-repeatkv" proxies use archbench.xl.GQA (K/V repeated before the attention, as the xl points and the models do).

## configuration dse_base (the validated old-image model of the DSE report; no transposed-tile penalty)
| point | head cycles | cand cycles | head/cand | launches head/cand | max_rel_err head | max_rel_err cand |
|---|---|---|---|---|---|---|
| model.gpt2_block/medium/fp16-d160-h5-b1-s64 | 1269613 | 982374 | 1.292 | 13/9 | 0.0002688096589436818 | 0.00027087261679138914 |
| model.gpt2_block/small/fp16-d128-h4-b1-s64 | 938472 | 709837 | 1.322 | 13/9 | 0.000271834996531019 | 0.000271834996531019 |
| model.llama_decode/medium/fp16-b1-p256 | 1963602 | 1935179 | 1.015 | 84/92 | 0.0006031990051269531 | 0.0006031990051269531 |
| model.llama_decode/small/fp16-b1-p128 | 1075390 | 1009833 | 1.065 | 84/92 | 0.0004534125328063965 | 0.0003879070281982422 |
| model.llama_prefill/small/fp16-b1-s64 | 3820242 | 2721462 | 1.404 | 78/74 | 0.00038501620292663574 | 0.00040528178215026855 |
| op.attention_decode/medium/fp16-b1-h8-l256-d32 | 237269 | 181598 | 1.307 | 3/7 | 9.641051292419434e-05 | 0.0002969503402709961 |
| op.attention_decode/small/fp16-b1-h4-l1024-d64 | 946707 | 529349 | 1.788 | 3/7 | 5.958974361419678e-05 | 8.58306884765625e-05 |
| op.attention_decode/small/fp16-b1-h4-l256-d32 | 118054 | 98553 | 1.198 | 3/7 | 9.641051292419434e-05 | 0.0002969503402709961 |
| op.attention_decode/small/fp16-b1-h8-kv4-l2048-d128 | 7052042 | 1612093 | 4.374 | 3/7 | 5.041062831878662e-05 | 0.00019372999668121338 |
| op.attention_decode/small/fp16-b1-h8-kv4-l2048-d128-repeatkv | 7052042 | 6822495 | 1.034 | 3/5 | 5.041062831878662e-05 | 0.00019372999668121338 |
| op.attention_decode/small/fp16-b1-h8-l2048-d64 | 3755680 | 1930124 | 1.946 | 3/7 | 3.0450522899627686e-05 | 8.536875247955322e-05 |
| op.attention_prefill/medium/fp16-b1-h4-s96-d32 | 1003393 | 251292 | 3.993 | 7/3 | 0.00021713849933745582 | 0.0004895752815812721 |
| op.attention_prefill/small/fp16-b1-h2-s256-d64 | 4382373 | 875600 | 5.005 | 7/8 | 0.00026005779133464295 | 0.0003741103307234332 |
| op.attention_prefill/small/fp16-b1-h2-s512-d64 | 17143541 | 2793062 | 6.138 | 7/16 | 0.0003292816628943769 | 0.00048810206445356827 |
| op.attention_prefill/small/fp16-b1-h4-kv2-s512-d128 | 49745749 | 9086215 | 5.475 | 7/20 | 0.00033032312831272084 | 0.0005252905532243816 |
| op.attention_prefill/small/fp16-b1-h4-kv2-s512-d128-repeatkv | 49812827 | 9311889 | 5.349 | 7/18 | 0.00033032312831272084 | 0.0005252905532243816 |
| op.attention_prefill/small/fp16-b1-h4-s64-d32 | 314066 | 113043 | 2.778 | 7/3 | 0.00030923458085006274 | 0.00043023275760664995 |

real points: op.attention_prefill/large head 271,318,644 -> 43,796,142 (6.195x; board head 196,803,432); op.attention_decode/large 14,797,386 -> 7,719,417 (1.917x; board 20,463,367); op.attention_decode/xl l2048 14,007,943 -> 13,626,695 (1.028x; board 20,846,850), l8192 candidate 53,946,338 (head not run; board 82,269,908). model.llama_decode/large and the xl prefill: capacity-exceeded / not finished in the model.

first version of the decode form (padded template for every decode product, before tnca::skinny_bmm): llama_decode small 1107242 (0.971), medium 2222935 (0.883)

## configuration l2 (link-2-like: line engine, half rows, 135 MHz; runs NN 1.7x and NT 2.75x faster than the board: the nt worker)
| point | head cycles | cand cycles | head/cand | launches head/cand | max_rel_err head | max_rel_err cand |
|---|---|---|---|---|---|---|
| model.gpt2_block/small/fp16-d128-h4-b1-s64 | 706321 | 515696 | 1.370 | 13/9 | 0.000271834996531019 | 0.000271834996531019 |
| model.llama_decode/medium/fp16-b1-p256 | 1587490 | 1556191 | 1.020 | 84/92 | 0.0006031990051269531 | 0.0006031990051269531 |
| model.llama_decode/small/fp16-b1-p128 | 820035 | 757891 | 1.082 | 84/92 | 0.0004534125328063965 | 0.0003879070281982422 |
| model.llama_prefill/small/fp16-b1-s64 | 2958554 | 1955454 | 1.513 | 78/74 | 0.00038501620292663574 | 0.00040528178215026855 |
| op.attention_decode/small/fp16-b1-h4-l256-d32 | 120891 | 58206 | 2.077 | 3/7 | 9.641051292419434e-05 | 0.0002969503402709961 |
| op.attention_decode/small/fp16-b1-h8-kv4-l2048-d128 | 7744606 | 800802 | 9.671 | 3/7 | 5.041062831878662e-05 | 0.00019372999668121338 |
| op.attention_decode/small/fp16-b1-h8-l2048-d64 | 4118059 | 1027857 | 4.006 | 3/7 | 3.0450522899627686e-05 | 8.536875247955322e-05 |
| op.attention_prefill/small/fp16-b1-h2-s512-d64 | 13846079 | 1746298 | 7.929 | 7/16 | 0.0003292816628943769 | 0.00048810206445356827 |
| op.attention_prefill/small/fp16-b1-h4-s64-d32 | 245429 | 75234 | 3.262 | 7/3 | 0.00030923458085006274 | 0.00043023275760664995 |
