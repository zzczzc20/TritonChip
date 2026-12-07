for_5:
    s.cmp.ge     s19, s15, s13
    br.nz        s19, endfor_6
    s.mul        s19, s15, s11
    w.def        w0, #56, #8                     // v56..v63
    mb.arm       s20, b0, #0, #3                 // 0 arrival(s), 3 operation(s)
    s.mov        s21, s14                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s22, s19                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h w0, d0, s21, s20
    w.def        w1, #48, #8                     // v48..v55
    s.mov        s21, s17                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s22, s19                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h.t w1, d1, s21, s20
    w.def        w2, #40, #8                     // v40..v47
    s.mov        s21, s18                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s22, s19                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h.t w2, d1, s21, s20
    mb.wait      s20
gemm_pipe:
    mb.arm       s19, b1, #0, #2                 // 0 arrival(s), 2 operation(s)
    s.movz       s21, #1
    m.mma.dp.async.k16.f16 a0, v56, v48, s19
    m.mma.dp.async.k16.f16 a1, v56, v40, s19
    s.add        s15, s15, s6
    s.cmp.ge     s21, s15, s13
    br.nz        s21, gemm_pipe_drain0
    s.mul        s21, s15, s11
    w.def        w3, #32, #8                     // v32..v39
    mb.arm       s22, b0, #0, #3                 // 0 arrival(s), 3 operation(s)
    s.movz       s23, #1
    s.mov        s23, s14                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s24, s21                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h w3, d0, s23, s22
    w.def        w4, #24, #8                     // v24..v31
    s.mov        s23, s17                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s24, s21                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h.t w4, d1, s23, s22
    w.def        w5, #16, #8                     // v16..v23
    s.mov        s23, s18                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s24, s21                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h.t w5, d1, s23, s22
    mb.wait      s22
    mb.wait      s19
    mb.arm       s21, b1, #0, #2                 // 0 arrival(s), 2 operation(s)
    m.mma.dp.async.k16.f16 a0, v32, v24, s21
    m.mma.dp.async.k16.f16 a1, v32, v16, s21
    s.add        s15, s15, s6
    s.cmp.ge     s23, s15, s13
    br.nz        s23, gemm_pipe_drain1
    s.mul        s23, s15, s11
    w.def        w0, #56, #8                     // v56..v63
    mb.arm       s24, b0, #0, #3                 // 0 arrival(s), 3 operation(s)
    s.movz       s25, #1
    s.mov        s26, s14                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s27, s23                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h w0, d0, s26, s24
    w.def        w1, #48, #8                     // v48..v55
    s.mov        s26, s17                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s27, s23                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h.t w1, d1, s26, s24
    w.def        w2, #40, #8                     // v40..v47
    s.mov        s26, s18                        // coordinates must be consecutive (ISA sec 9E)
    s.mov        s27, s23                        // coordinates must be consecutive (ISA sec 9E)
    t.ld.async.h.t w2, d1, s26, s24
    mb.wait      s24
    mb.wait      s21
    br.nz        s25, gemm_pipe
gemm_pipe_drain0:
    s.movz       s11, #1
    mb.wait      s19
    br.nz        s11, endfor_6
gemm_pipe_drain1:
    mb.wait      s21
endfor_6:
