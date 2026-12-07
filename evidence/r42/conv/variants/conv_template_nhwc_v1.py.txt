"""Inductor's Triton convolution template, re-written onto the tensor transfer engine (R42 conv).

Upstream's `convolution2d` template (torch/_inductor/kernel/conv.py) gives a program BLOCK_M consecutive
*output pixels* `nhw = pid * BLOCK_M + arange`, recovers (n, oh, ow) from them with `%` and `//` on the tile's
rows, and loads the A tile (BLOCK_M pixels x BLOCK_K input channels of one filter tap) through a pointer with
per-element index arithmetic and a mask for the padding. `tnca_cc` cannot describe that pointer as a tensor
transfer, so it emits one gather per tile row with per-row address and mask arithmetic: a 16x16x16 step of the
compiled kernel is ~1,380 vector instructions around the 528 of the dot, against ~600 for the `mm` template,
whose tiles are `t.ld.async` transfers (evidence/r42/conv/PROGRESS.md).

The transfer engine does what an implicit-GEMM convolution needs (ISA sec 9D.3, 9E): rank 1-5 descriptors,
signed coordinates that may point anywhere, and zero for every out-of-bounds element. So this template reads
the input through a rank-4 descriptor over the NHWC activation, box [1, 1, BLOCK_M, BLOCK_K] at coordinates
(n, oh*stride_h + kh*dilation_h - pad_h, ow0 + kw*dilation_w - pad_w, c0): one transfer is the A tile of a tap,
the padding and the tail of the row are the descriptor's out-of-bounds zeros, and no mask is computed. The
weight is read through a rank-4 descriptor over [KH, KW, Cin, Cout] (Cout contiguous), box [1, 1, BLOCK_K,
BLOCK_N]. A program takes BLOCK_M consecutive output columns of ONE output row (n, oh come from the program id
with scalar arithmetic), BLOCK_N output channels; the store is the template's own masked epilogue.

Accumulation order is upstream's (taps in (kh, kw) order, each a K loop over input channels in increasing
order, binary32), and out-of-bounds elements are zeros as upstream's masked loads are, so the result equals
the upstream template's.

Conditions (any other convolution takes upstream's lowering unchanged): a 2-D, ungrouped, non-transposed
convolution of one floating-point dtype on a TNCA device type, stride 1 along the width (the box is BLOCK_M
consecutive pixels), more than a 1x1 kernel (1x1 is a matmul; upstream already lowers it so). Switch:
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

    # Strides, in elements
    stride_xn : tl.constexpr = {{stride("X", 0)}}
    stride_xc : tl.constexpr = {{stride("X", 1)}}
    stride_xh : tl.constexpr = {{stride("X", 2)}}
    stride_xw : tl.constexpr = {{stride("X", 3)}}
    stride_wo : tl.constexpr = {{stride("W", 0)}}
    stride_wc : tl.constexpr = {{stride("W", 1)}}
    stride_wh : tl.constexpr = {{stride("W", 2)}}
    stride_ww : tl.constexpr = {{stride("W", 3)}}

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
        X, shape=[BATCH, IN_H, IN_W, IN_C], strides=[stride_xn, stride_xh, stride_xw, stride_xc],
        block_shape=[1, 1, BLOCK_M, BLOCK_K])
    w_desc = tl.make_tensor_descriptor(
        W, shape=[KERNEL_H, KERNEL_W, IN_C, OUT_C], strides=[stride_wh, stride_ww, stride_wc, stride_wo],
        block_shape=[1, 1, BLOCK_K, BLOCK_N])

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    BLOCK_K_COUNT = (IN_C + BLOCK_K - 1) // BLOCK_K
    for ijk in range(KERNEL_H * KERNEL_W * BLOCK_K_COUNT):
        k = (ijk % BLOCK_K_COUNT) * BLOCK_K
        ij = ijk // BLOCK_K_COUNT
        i = ij // KERNEL_W
        j = ij % KERNEL_W

        matrix_x = tl.reshape(
            x_desc.load([on, oh * STRIDE_H + i * DILATION_H - PADDING_H, ow0 + j * DILATION_W - PADDING_W, k]),
            [BLOCK_M, BLOCK_K])
        matrix_w = tl.reshape(w_desc.load([i, j, k, oc0]), [BLOCK_K, BLOCK_N])
        acc += tl.dot(matrix_x, matrix_w, allow_tf32=ALLOW_TF32)

    mask = (idx_y_w < OUT_W)[:, None] & (idx_y_c < OUT_C)[None, :]
    idx_n = (idx_y_w * 0 + on)[:, None]
    idx_c = idx_y_c[None, :]
    idx_h = (idx_y_w * 0 + oh)[:, None]
    idx_w = idx_y_w[:, None]

    # inductor generates a suffix
    {{store_output(("idx_n", "idx_c", "idx_h", "idx_w"), "acc", "mask", val_shape=("BLOCK_M", "BLOCK_N"))}}
"""

# The weight's stride order for dims [Cout, Cin, KH, KW]: Cout contiguous, then Cin, then KW, then KH, i.e. the
# matrix [KH, KW, Cin, Cout].
WEIGHT_STRIDE_ORDER = [0, 1, 3, 2]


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
        # The activation channels-last (Cin contiguous: a box row is Cin elements), the weight as a
        # [KH, KW, Cin, Cout] matrix (Cout contiguous): one tap's B tile is rows of Cout, which the transfer
        # engine moves as a tile. In the channels-last [Cout, KH, KW, Cin] layout it would be a transposed
        # tile, which fp32 does not have.
        x = ir.ExternKernel.require_channels_last(x)
        weight = ir.ExternKernel.require_stride_order(weight, WEIGHT_STRIDE_ORDER)
        layout = conv.conv_layout(x, weight, None, stride=stride, padding=padding, dilation=dilation,
                                  transposed=False, output_padding=(0, 0), groups=1)
        choices = []
        device_type = ir.get_device_type(x)
        for cfg in V.choices.get_conv_configs(device_type)(
                sympy_product([x.get_size()[0], *x.get_size()[2:]]), out_chan, in_chan,
                dtype_size=x.get_dtype().itemsize):
            template.maybe_append_choice(
                choices, input_nodes=(x, weight), layout=layout,
                KERNEL_H=kh, KERNEL_W=kw, STRIDE_H=stride[0], STRIDE_W=stride[1],
                PADDING_H=padding[0], PADDING_W=padding[1], DILATION_H=dilation[0], DILATION_W=dilation[1],
                ALLOW_TF32=torch.backends.cudnn.fp32_precision == "tf32",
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
