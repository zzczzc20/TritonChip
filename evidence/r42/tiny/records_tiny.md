| point | launches | R42 cyc | R41 cyc | cyc ratio | time ratio | bound (term) | eta | min..max launch | floor share | makespan/serial |
|---|---|---|---|---|---|---|---|---|---|---|
| op.add/tiny/fp32-n256 | 1 | 580 | 781 | 1.35 | 1.82 | 384 (mem_bytes) | 0.662 | 580..580 | 0.34 | 1.0 |
| op.transpose/tiny/fp32-r32-c32 | 1 | 852 | 2083 | 2.44 | 3.30 | 1024 (mem_bytes) | 1.202 | 852..852 | 0.23 | 1.0 |
| op.silu/tiny/fp16-n256 | 1 | 886 | 1149 | 1.30 | 1.75 | 128 (mem_bytes) | 0.144 | 922..922 | 0.23 | 1.0 |
| op.cumsum/tiny/fp32-r4-c64 | 1 | 1004 | 2579 | 2.57 | 3.47 | 256 (mem_bytes) | 0.255 | 1004..1004 | 0.20 | 1.0 |
| op.add/tiny/fp16-n1000 | 1 | 1020 | 2208 | 2.16 | 2.92 | 750 (mem_bytes) | 0.735 | 1061..1061 | 0.20 | 1.0 |
| op.swiglu/tiny/fp16-n256 | 1 | 1065 | 1287 | 1.21 | 1.63 | 192 (mem_bytes) | 0.180 | 1107..1107 | 0.19 | 1.0 |
| op.gelu_tanh/tiny/fp16-n256 | 1 | 1154 | 1407 | 1.22 | 1.65 | 128 (mem_bytes) | 0.111 | 1191..1191 | 0.17 | 1.0 |
| op.bmm/tiny/fp16-b2-m16-k16-n16 | 1 | 1360 | 1527 | 1.12 | 1.52 | 384 (mem_bytes) | 0.282 | 1375..1375 | 0.15 | 1.0 |
| op.matmul/tiny/fp16-m16-k32-n16 | 1 | 1441 | 1992 | 1.38 | 1.87 | 320 (mem_bytes) | 0.222 | 1487..1487 | 0.14 | 1.0 |
| op.rmsnorm/tiny/fp16-r4-d64 | 1 | 1450 | 2825 | 1.95 | 2.63 | 144 (mem_bytes) | 0.099 | 1444..1444 | 0.14 | 1.0 |
| op.softmax/tiny/fp16-r4-c64 | 1 | 1709 | 2615 | 1.53 | 2.07 | 128 (mem_bytes) | 0.075 | 1744..1744 | 0.12 | 1.0 |
| op.softmax/tiny/fp32-r3-c37 | 1 | 1957 | 1936 | 0.99 | 1.34 | 111 (mem_bytes) | 0.057 | 2097..2097 | 0.10 | 1.0 |
| op.argmax/tiny/fp16-r2-v256 | 1 | 2224 | 3093 | 1.39 | 1.88 | 130 (mem_bytes) | 0.058 | 2272..2272 | 0.09 | 1.0 |
| op.layernorm/tiny/fp16-r4-d64 | 1 | 2254 | 3582 | 1.59 | 2.15 | 160 (mem_bytes) | 0.071 | 2256..2256 | 0.09 | 1.0 |
| op.embedding/tiny/fp16-v256-d64-t16 | 1 | 2486 | 19537 | 7.86 | 10.61 | 528 (mem_bytes) | 0.212 | 2500..2500 | 0.08 | 1.0 |
| op.matmul/tiny/fp32-m16-k32-n16 | 1 | 3174 | 4945 | 1.56 | 2.10 | 640 (mem_bytes) | 0.202 | 3167..3167 | 0.06 | 1.0 |
| op.gemv/tiny/fp16-k64-n64 | 1 | 3418 | 5246 | 1.53 | 2.07 | 1056 (mem_bytes) | 0.309 | 3425..3425 | 0.06 | 1.0 |
| op.linear/tiny/fp16-m16-k64-n64 | 1 | 3650 | 4898 | 1.34 | 1.81 | 2080 (fp_lane) | 0.570 | 3650..3650 | 0.05 | 1.0 |
| op.rope/tiny/fp16-b1-h2-s16-d16 | 3 | 3990 | 4276 | 1.07 | 1.45 | 384 (mem_bytes) | 0.096 | 914..2192 | 0.15 | 71.7 |
| op.attention_decode/tiny/fp16-b1-h2-l16-d16 | 3 | 6723 | 9982 | 1.48 | 2.00 | 272 (mem_bytes) | 0.040 | 582..4205 | 0.09 | 91.1 |
| op.attention_prefill/tiny/fp16-b1-h2-s16-d16 | 7 | 12430 | 23742 | 1.91 | 2.58 | 512 (mem_bytes) | 0.041 | 506..3809 | 0.11 | 170.7 |
| model.mlp/tiny/fp16-t16-d64 | 2 | 35738 | 45059 | 1.26 | 1.70 | 16512 (fp_lane) | 0.462 | 8903..26835 | 0.01 | 12.5 |
| op.conv2d/tiny/fp32-n1-cin4-h8-w8-cout8 | 3 | 60230 | 74786 | 1.24 | 1.68 | 528 (mem_bytes) | 0.009 | 2406..55218 | 0.01 | 16.3 |
| model.gpt2_block/tiny/fp16-d64-h4-b1-s16 | 13 | 85434 | 127042 | 1.49 | 2.01 | 25265 (fp_lane) | 0.296 | 2370..26588 | 0.03 | 67.5 |
| model.llama_decode/tiny/fp16-b1-p16 | 42 | 135302 | 275826 | 2.04 | 2.75 | 23233 (mem_bytes) | 0.172 | 200..11778 | 0.06 | 143.8 |
| model.resnet_block/tiny/fp32-n1-c8-hw8 | 5 | 144538 | 171290 | 1.19 | 1.60 | 1936 (fp_lane) | 0.013 | 3840..67451 | 0.01 | 15.3 |
| model.llama_prefill/tiny/fp16-b1-s16 | 40 | 268670 | 394979 | 1.47 | 1.98 | 38498 (fp_lane) | 0.143 | 948..25266 | 0.03 | 81.0 |

geomean cycles ratio 1.578, geomean device-time ratio 2.131, median R42 cycles 2254, smallest launch in the 113 points 200 cycles
