"""Inductor's Triton convolution template, re-written onto the tensor transfer engine (R42 conv).

Upstream's `convolution2d` template (torch/_inductor/kernel/conv.py) gives a program BLOCK_M consecutive
*output pixels* `nhw = pid * BLOCK_M + arange`, recovers (n, oh, ow) from them with `%` and `//` on the tile's
rows, and loads the A tile (BLOCK_M pixels x BLOCK_K input channels of one filter tap) through a pointer with
per-element index arithmetic and a mask for the padding. `tnca_cc` cannot describe that pointer as a tensor
transfer, so it emits one gather per tile row with per-row address and mask arithmetic: a 16x16x16 step of the
compiled kernel is ~1,380 vector instructions around the 528 of the dot, against ~600 for the `mm` template,
whose tiles are `t.ld.async` transfers (evidence/r42/conv/PROGRESS.md). Upstream's lowering also copies the
activation to channels-last (and the weight to [Cout, KH, KW, Cin]) first, one pointwise kernel each.

The transfer engine does what an implicit-GEMM convolution needs (ISA sec 9D.3, 9E): rank 1-5 descriptors,
signed coordinates that may point anywhere, and zero for every out-of-bounds element. This template computes
the transposed product, acc[cout, ow] += w[cout, cin] @ x[cin, ow], so that every operand is a tile the
engine moves as it lies in memory:
  * x: a rank-4 descriptor over the NCHW activation as it is (no layout copy), box [1, BLOCK_K, 1, BLOCK_M] at
    (n, c0, oh*stride_h + kh*dilation_h - pad_h, ow0 + kw*dilation_w - pad_w): BLOCK_K rows, each a run of
    BLOCK_M consecutive columns. The padding, the tail of the row and the channels past Cin are the
    descriptor's out-of-bounds zeros; no mask is computed.
  * w: a rank-4 descriptor over [KH, KW, Cout, Cin] (Cin contiguous), box [1, 1, BLOCK_N, BLOCK_K]. This
    layout is the one weight copy the lowering makes.
  * acc rows are runs of the output's contiguous dimension, so the epilogue stores a row per vector store.
A program takes BLOCK_N output channels and BLOCK_M lanes. Row tiling (the general case): the lanes are
BLOCK_M consecutive output columns of ONE output row (n, oh come from the program id with scalar arithmetic).
Flat tiling (stride 1, output as wide as the input, width not a multiple of BLOCK_M): the lanes are BLOCK_M
consecutive output pixels of the image plane in row-major order, across row ends, so a tile is never cut by
a row end (a 8-wide or 56-wide image fills every lane). A tap is then one constant shift of the flat input
index, the box reads the image plane as one dimension (rows above and below the image fall outside it and
are zeros), and the lanes whose tap wrapped across a row end are dropped from the accumulation by a lane
select. The store is the template's own masked epilogue, with Inductor's epilogue fusion (bias, batch norm,
activation, residual) as for upstream's template.

Accumulation order is upstream's (taps in (kh, kw) order, each a K loop over input channels in increasing
order, binary32), and out-of-bounds elements are zeros as upstream's masked loads are, so the result equals
the upstream template's.

Conditions (any other convolution takes upstream's lowering unchanged): a 2-D, ungrouped, non-transposed
convolution of one floating-point dtype on a TNCA device type, stride 1 along the width (the box is BLOCK_M
consecutive columns), more than a 1x1 kernel (1x1 is a matmul; upstream already lowers it so). Switch:
TNCA_CONV_ROWTILE=0 keeps upstream's lowering everywhere.
"""
import os

_registered = False

SOURCE = r"""
{{def_kernel("X", "W")}}
    # Tensor dimensions
    BATCH : tl.constexpr = {{size("X", 0)}}
    IN_C : tl.constexpr = {{size("X", 1)}}
    IN_H : tl.constexpr = {{size("X", 2)}}
    IN_W : tl.constexpr = {{size("X", 3)}}
    OUT_C : tl.constexpr = {{size(None, 1)}}
    OUT_H : tl.constexpr = {{size(None, 2)}}
    OUT_W : tl.constexpr = {{size(None, 3)}}

    # Strides, in elements (X: W contiguous; W is [KH, KW, Cout, Cin], Cin contiguous)
    stride_xn : tl.constexpr = {{stride("X", 0)}}
    stride_xc : tl.constexpr = {{stride("X", 1)}}
    stride_xh : tl.constexpr = {{stride("X", 2)}}
    stride_xw : tl.constexpr = {{stride("X", 3)}}
    stride_wo : tl.constexpr = {{stride("W", 0)}}
    stride_wc : tl.constexpr = {{stride("W", 1)}}
    stride_wh : tl.constexpr = {{stride("W", 2)}}
    stride_ww : tl.constexpr = {{stride("W", 3)}}

{% if FLAT %}
    # Flat tiling (stride 1 and OUT_W == IN_W): a program takes BLOCK_M consecutive output pixels in
    # row-major order, across row ends. A tap is then one constant shift of the flat input index,
    # (kh*dilation_h - pad_h)*IN_W + (kw*dilation_w - pad_w), so the box is BLOCK_M consecutive elements of the
    # image plane read as one dimension; rows above and below the image fall outside that dimension (zeros),
    # and the lanes that wrap across a row end are dropped from the accumulation by a lane select.
    TILES = (OUT_H * OUT_W + BLOCK_M - 1) // BLOCK_M
    pid_m = tl.program_id(0).to(INDEX_DTYPE)
    idx_t = pid_m % TILES
    on = pid_m // TILES
    m0 = idx_t * BLOCK_M
    oc0 = tl.program_id(1).to(INDEX_DTYPE) * BLOCK_N
    idx_m = m0 + tl.arange(0, BLOCK_M)
    idx_y_c = oc0 + tl.arange(0, BLOCK_N)
    ow = idx_m % OUT_W

    x_desc = tl.make_tensor_descriptor(
        X, shape=[BATCH, IN_C, IN_H * IN_W], strides=[stride_xn, stride_xc, stride_xw],
        block_shape=[1, BLOCK_K, BLOCK_M])
    w_desc = tl.make_tensor_descriptor(
        W, shape=[KERNEL_H, KERNEL_W, OUT_C, IN_C], strides=[stride_wh, stride_ww, stride_wo, stride_wc],
        block_shape=[1, 1, BLOCK_N, BLOCK_K])

    # The tile is the transposed product: acc[cout, lane] += w[cout, cin] @ x[cin, lane]. A row of the
    # activation box is a run of BLOCK_M consecutive lanes (contiguous in NCHW), a row of the weight box is a
    # run of input channels, and a row of acc is a run of the output's contiguous dimension.
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)

    BLOCK_K_COUNT = (IN_C + BLOCK_K - 1) // BLOCK_K
    for ijk in range(KERNEL_H * KERNEL_W * BLOCK_K_COUNT):
        k = (ijk % BLOCK_K_COUNT) * BLOCK_K
        ij = ijk // BLOCK_K_COUNT
        i = ij // KERNEL_W
        j = ij % KERNEL_W

        matrix_w = tl.reshape(w_desc.load([i, j, oc0, k]), [BLOCK_N, BLOCK_K])
        matrix_x = tl.reshape(
            x_desc.load([on, k, m0 + (i * DILATION_H - PADDING_H) * IN_W + (j * DILATION_W - PADDING_W)]),
            [BLOCK_K, BLOCK_M])
{% if KERNEL_W > 1 %}
        # a lane whose tap wrapped across a row end read a pixel of the neighbouring row: it contributes zero
        col = ow + (j * DILATION_W - PADDING_W)
        acc += tl.where(((col >= 0) & (col < IN_W))[None, :], tl.dot(matrix_w, matrix_x, allow_tf32=ALLOW_TF32), 0.0)
{% else %}
        acc += tl.dot(matrix_w, matrix_x, allow_tf32=ALLOW_TF32)
{% endif %}

    mask = (idx_y_c < OUT_C)[:, None] & (idx_m < OUT_H * OUT_W)[None, :]
    idx_n = on
    idx_c = idx_y_c[:, None]
    idx_h = 0
    idx_w = idx_m[None, :]
{% else %}
    # One program: BLOCK_M consecutive output columns of one output row (n, oh), BLOCK_N output channels.
    OUT_W_BLOCKS = (OUT_W + BLOCK_M - 1) // BLOCK_M
    pid_m = tl.program_id(0).to(INDEX_DTYPE)
    idx_wb = pid_m % OUT_W_BLOCKS
    nh = pid_m // OUT_W_BLOCKS
    oh = nh % OUT_H
    on = nh // OUT_H
    ow0 = idx_wb * BLOCK_M
    oc0 = tl.program_id(1).to(INDEX_DTYPE) * BLOCK_N
    idx_y_w = ow0 + tl.arange(0, BLOCK_M)
    idx_y_c = oc0 + tl.arange(0, BLOCK_N)

    x_desc = tl.make_tensor_descriptor(
        X, shape=[BATCH, IN_C, IN_H, IN_W], strides=[stride_xn, stride_xc, stride_xh, stride_xw],
        block_shape=[1, BLOCK_K, 1, BLOCK_M])
    w_desc = tl.make_tensor_descriptor(
        W, shape=[KERNEL_H, KERNEL_W, OUT_C, IN_C], strides=[stride_wh, stride_ww, stride_wo, stride_wc],
        block_shape=[1, 1, BLOCK_N, BLOCK_K])

    # The tile is the transposed product: acc[cout, ow] += w[cout, cin] @ x[cin, ow]. A row of the activation
    # box is a run of consecutive output columns (contiguous in NCHW), a row of the weight box is a run of
    # input channels, and a row of acc is a run of the output's contiguous dimension.
    acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)

    BLOCK_K_COUNT = (IN_C + BLOCK_K - 1) // BLOCK_K
    for ijk in range(KERNEL_H * KERNEL_W * BLOCK_K_COUNT):
        k = (ijk % BLOCK_K_COUNT) * BLOCK_K
        ij = ijk // BLOCK_K_COUNT
        i = ij // KERNEL_W
        j = ij % KERNEL_W

        matrix_w = tl.reshape(w_desc.load([i, j, oc0, k]), [BLOCK_N, BLOCK_K])
        matrix_x = tl.reshape(
            x_desc.load([on, k, oh * STRIDE_H + i * DILATION_H - PADDING_H, ow0 + j * DILATION_W - PADDING_W]),
            [BLOCK_K, BLOCK_M])
        acc += tl.dot(matrix_w, matrix_x, allow_tf32=ALLOW_TF32)

    mask = (idx_y_c < OUT_C)[:, None] & (idx_y_w < OUT_W)[None, :]
    idx_n = on
    idx_c = idx_y_c[:, None]
    idx_h = oh
    idx_w = idx_y_w[None, :]
{% endif %}

    # inductor generates a suffix
    {{store_output(("idx_n", "idx_c", "idx_h", "idx_w"), "acc", "mask", val_shape=("BLOCK_N", "BLOCK_M"))}}
"""

# The weight's stride order for dims [Cout, Cin, KH, KW]: Cin contiguous, then Cout, then KW, then KH, i.e. the
# array [KH, KW, Cout, Cin].
WEIGHT_STRIDE_ORDER = [1, 0, 3, 2]
# The activation: NCHW (W contiguous, then H, then C, then N).
ACTIVATION_STRIDE_ORDER = [3, 2, 1, 0]


def _supported(x, weight, stride, padding, dilation, transposed, output_padding, groups):
    import torch
    from torch._inductor import ir
    from torch._inductor.utils import is_ones, is_zeros
    from torch._inductor.virtualized import V
    from .inductor import TNCA_DEVICE_TYPES
    if os.environ.get('TNCA_CONV_ROWTILE', '1') == '0' or transposed or groups != 1:
        return False
    if ir.get_device_type(x) not in TNCA_DEVICE_TYPES or ir.get_device_type(weight) not in TNCA_DEVICE_TYPES:
        return False
    if len(x.get_size()) != 4 or len(weight.get_size()) != 4:
        return False
    if x.get_dtype() != weight.get_dtype() or x.get_dtype() not in (torch.float32, torch.float16, torch.bfloat16):
        return False
    if not (len(stride) == len(padding) == len(dilation) == 2) or any(output_padding):
        return False
    if stride[1] != 1 or min(stride) < 1 or min(dilation) < 1 or min(padding) < 0:
        return False
    sv = V.graph.sizevars
    try:
        n, c, h, w = [sv.guard_int(d) for d in x.get_size()]
        o, ci, kh, kw = [sv.guard_int(d) for d in weight.get_size()]
    except Exception:                                        # noqa: BLE001  (symbolic shapes)
        return False
    if ci != c or min(n, c, h, w, o, kh, kw) < 1:
        return False
    if is_ones([kh, kw]) and is_ones(stride) and is_zeros(padding) and is_ones(dilation):
        return False                                         # a matmul: upstream's conv_1x1_as_mm
    oh = (h + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1
    ow = (w + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
    return oh >= 1 and ow >= 1


def register():
    """Lower the supported convolutions through the descriptor template (idempotent)."""
    global _registered
    if _registered:
        return
    import torch
    import torch._inductor.lowering as L
    import torch._inductor.kernel.conv as conv
    from torch._inductor import ir
    from torch._inductor.select_algorithm import SymbolicGridFn, TritonTemplate, autotune_select_algorithm
    from torch._inductor.utils import sympy_product
    from torch._inductor.virtualized import V

    @SymbolicGridFn
    def conv2d_row_grid(n, c, h, w, meta, *, cdiv):
        if meta["FLAT"]:
            return (n * cdiv(h * w, meta["BLOCK_M"]), cdiv(c, meta["BLOCK_N"]), 1)
        return (n * h * cdiv(w, meta["BLOCK_M"]), cdiv(c, meta["BLOCK_N"]), 1)

    template = TritonTemplate(name="convolution2d_descriptor", grid=conv2d_row_grid, source=SOURCE)
    aten = torch.ops.aten
    upstream = L.lowerings[aten.convolution]

    def convolution(x, weight, bias, stride, padding, dilation, transposed, output_padding, groups):
        stride, padding, dilation = tuple(stride), tuple(padding), tuple(dilation)
        output_padding = tuple(output_padding)
        if not _supported(x, weight, stride, padding, dilation, transposed, output_padding, groups):
            return upstream(x, weight, bias, stride, padding, dilation, transposed, output_padding, groups)
        sv = V.graph.sizevars
        stride, padding, dilation = (tuple(sv.guard_int_seq(v)) for v in (stride, padding, dilation))
        out_chan, in_chan, kh, kw = sv.guard_int_seq(weight.get_size())
        x.realize()
        weight.realize()
        # The activation as it is (NCHW: a box row is a run of consecutive columns), the weight as a
        # [KH, KW, Cout, Cin] array (Cin contiguous: a box row is a run of input channels). No copy of the
        # activation is made when it is NCHW already.
        x = ir.ExternKernel.require_stride_order(x, ACTIVATION_STRIDE_ORDER)
        weight = ir.ExternKernel.require_stride_order(weight, WEIGHT_STRIDE_ORDER)
        layout = conv.conv_layout(x, weight, None, stride=stride, padding=padding, dilation=dilation,
                                  transposed=False, output_padding=(0, 0), groups=1)
        choices = []
        device_type = ir.get_device_type(x)
        n_, c_, h_, w_ = (sv.guard_int(d) for d in x.get_size())
        ow_ = (w_ + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1
        for cfg in V.choices.get_conv_configs(device_type)(
                sympy_product([x.get_size()[0], *x.get_size()[2:]]), out_chan, in_chan,
                dtype_size=x.get_dtype().itemsize):
            block_m = cfg.kwargs['BLOCK_M']
            # Flat tiling where a row of the output is not a whole number of tiles (a tile would be cut by the
            # row end) and the shift of a tap is one constant: stride 1, output as wide as the input.
            flat = (stride == (1, 1) and ow_ == w_ and w_ % block_m != 0)
            template.maybe_append_choice(
                choices, input_nodes=(x, weight), layout=layout,
                KERNEL_H=kh, KERNEL_W=kw, STRIDE_H=stride[0], STRIDE_W=stride[1],
                PADDING_H=padding[0], PADDING_W=padding[1], DILATION_H=dilation[0], DILATION_W=dilation[1],
                ALLOW_TF32=torch.backends.cudnn.fp32_precision == "tf32", FLAT=flat,
                num_stages=cfg.num_stages, num_warps=cfg.num_warps, **cfg.kwargs)
        node, _ = autotune_select_algorithm("convolution", choices, [x, weight], layout)
        if bias is not None:
            node = L.lowerings[aten.add](node, L.lowerings[aten.view](bias, [out_chan, 1, 1]))
        return node

    # every key the upstream lowering is registered under (the overload packet and its overloads)
    for key, fn in list(L.lowerings.items()):
        if fn is upstream:
            L.lowerings[key] = convolution
    _registered = True
