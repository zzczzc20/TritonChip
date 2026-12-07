for_5:
    s.cmp.ge     s17, s12, s3
    br.nz        s17, endfor_6
    s.mul        s17, s12, s8
    w.def        w0, #56, #8                     // v56..v63
    mb.arm       s18, b0, #0, #3                 // 0 arrival(s), 3 operation(s)
    s.mov        s19, s13                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s20, s17                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h w0, d0, s19, s18
    w.def        w1, #48, #8                     // v48..v55
    s.mov        s19, s17                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s20, s15                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h w1, d1, s19, s18
    w.def        w2, #40, #8                     // v40..v47
    s.mov        s19, s17                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s20, s16                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h w2, d1, s19, s18
    mb.wait      s18
gemm_pipe:
    mb.arm       s17, b1, #0, #2                 // 0 arrival(s), 2 operation(s)
    s.movz       s19, #1
    m.mma.dp.async.k16.f16 a0, v56, v48, s17
    m.mma.dp.async.k16.f16 a1, v56, v40, s17
    s.add        s12, s12, s5
    s.cmp.ge     s19, s12, s3
    br.nz        s19, gemm_pipe_drain0
    s.mul        s19, s12, s8
    w.def        w3, #32, #8                     // v32..v39
    mb.arm       s20, b0, #0, #3                 // 0 arrival(s), 3 operation(s)
    s.movz       s21, #1
    s.mov        s21, s13                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s22, s19                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h w3, d0, s21, s20
    w.def        w4, #24, #8                     // v24..v31
    s.mov        s21, s19                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s22, s15                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h w4, d1, s21, s20
    w.def        w5, #16, #8                     // v16..v23
    s.mov        s21, s19                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s22, s16                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h w5, d1, s21, s20
    mb.wait      s20
    mb.wait      s17
    mb.arm       s19, b1, #0, #2                 // 0 arrival(s), 2 operation(s)
    m.mma.dp.async.k16.f16 a0, v32, v24, s19
    m.mma.dp.async.k16.f16 a1, v32, v16, s19
    s.add        s12, s12, s5
    s.cmp.ge     s21, s12, s3
    br.nz        s21, gemm_pipe_drain1
    s.mul        s21, s12, s8
    w.def        w0, #56, #8                     // v56..v63
    mb.arm       s22, b0, #0, #3                 // 0 arrival(s), 3 operation(s)
    s.movz       s23, #1
    s.mov        s24, s13                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s25, s21                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h w0, d0, s24, s22
    w.def        w1, #48, #8                     // v48..v55
    s.mov        s24, s21                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s25, s15                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h w1, d1, s24, s22
    w.def        w2, #40, #8                     // v40..v47
    s.mov        s24, s21                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s25, s16                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h w2, d1, s24, s22
    mb.wait      s22
    mb.wait      s19
    br.nz        s23, gemm_pipe
gemm_pipe_drain0:
    s.movz       s8, #1
    mb.wait      s17
    br.nz        s8, endfor_6
gemm_pipe_drain1:
    mb.wait      s19
endfor_6:
