"""A matrix-vector product on the matrix unit: y[N] = W[N][K] . x[K].

Decode is one token per step, so every linear layer is a matrix-vector
product and each weight byte is used once. `m.mma.dp.async` takes 16 rows of
activations; with one real row it spends fifteen of sixteen row cycles on
padding and takes at most four weight bytes a cycle. `m.mmv.dp.async`
(capability `matrix_mv`) holds the activation group instead and reads a fresh
register of weights every row cycle.

The weights reach it PACKED, so that what a command reads is whole 64-byte
lines in memory order and the line-wide transfer engine moves them:

    Wp[nb][s][j * 16 + n] = W[nb * 16 + n][s * G + j]

`nb` is a block of 16 outputs (one accumulator row), `s` a group of G
consecutive k, and one (nb, s) is one 64-byte line: 16 outputs x G elements in
the layout of an m.mma.dp B register. `pack_weights` builds it on the host,
once per weight; the product's value does not depend on the packing, only the
order of the bytes in memory does.

One command covers 16 output blocks (256 outputs) and `groups` k groups: a box
of 16 x groups lines, one t.ld.async, 16 * groups registers. The activations
are loaded a register at a time (64 bytes: eight commands' worth for two E4M3
groups) and each command names its chunk of that register.
"""
import math

from .diagnostics import Diagnostic

LINE = 64
ROWS = 16              # accumulator rows = output blocks per command
LANES = 16             # outputs per block
WINDOWS = 3            # weight windows (and activation registers) in rotation
DTYPE_CODE = {'f16': 0, 'bf16': 1, 'e4m3': 7, 'e5m2': 8}      # ISA sec 9D.3
ELEMENT_BYTES = {'f16': 2, 'bf16': 2, 'e4m3': 1, 'e5m2': 1}
_DMA_DTYPE = {'e4m3': 'f8E4M3FN', 'e5m2': 'f8E5M2', 'f16': 'f16', 'bf16': 'bf16'}


def group_of(dtype):
    """Elements per rounding step (ISA sec 9C.4), for x and W of one format."""
    return 4 if dtype == 'e4m3' else 2


class GemvPlan:
    def __init__(self, n, k, dtype, groups):
        g = group_of(dtype)
        e = ELEMENT_BYTES[dtype]
        if g * LANES * e != LINE:
            raise Diagnostic(f'a {dtype} group of {g} over {LANES} outputs is not one line',
                             because='the packed layout puts one k group of one output block in one 64-byte line',
                             source='tnca_cc.gemv')
        self.n, self.k, self.dtype, self.groups = n, k, dtype, groups
        self.group = g
        self.element_bytes = e
        self.k_per_command = groups * g
        self.chunk_bytes = self.k_per_command * e            # x bytes one command reads
        self.commands_per_x = min(16, LINE // self.chunk_bytes)
        self.k_per_x = self.commands_per_x * self.k_per_command
        self.outputs_per_command = ROWS * LANES
        if n % self.outputs_per_command or k % self.k_per_x:
            raise Diagnostic(
                f'N = {n} and K = {k} must be multiples of {self.outputs_per_command} and {self.k_per_x}',
                because='this first planner has no tail: a short block would be padded by the transfer engine',
                source='tnca_cc.gemv')
        self.blocks = n // LANES
        self.lines_per_block = k // g
        self.n_steps = n // self.outputs_per_command
        self.x_steps = k // self.k_per_x
        self.w_registers = ROWS * groups
        # Three weight windows and three activation registers rotate, so the
        # loop body is three activation registers long.
        self.windows = WINDOWS
        if WINDOWS * self.w_registers + WINDOWS > 64:
            raise Diagnostic(f'{WINDOWS} windows of {self.w_registers} registers do not fit one context',
                             because='a Role Context names 64 vector registers', source='tnca_cc.gemv')

    def describe(self):
        return (f'GEMV {self.n}x{self.k} {self.dtype}: {self.n_steps} x {self.x_steps} x {self.commands_per_x} '
                f'commands of {self.w_registers} weight lines ({self.w_registers * LINE} B), '
                f'{self.k_per_command} k per command')

    # ---- what the host writes --------------------------------------------
    def x_map(self, base):
        """TensorMap of the activations: K elements, loaded a register at a time."""
        e = self.element_bytes
        return tensor_map(base, [self.k], [e], [LINE // e], self.dtype)

    def w_map(self, base):
        """TensorMap of the packed weights: [output block][k group][64 bytes]."""
        return tensor_map(base, [self.blocks, self.lines_per_block, LINE],
                          [self.lines_per_block * LINE, LINE, 1], [ROWS, self.groups, LINE], 'bytes')


def tensor_map(base, extent, stride, block, dtype):
    """The 256-byte TensorMap of ISA sec 9D.3 as 32 little-endian 64-bit words."""
    rank = len(extent)
    w = [0] * 32
    w[0] = base
    for i in range(rank):
        w[1 + i] = extent[i]
        w[6 + i] = stride[i] & ((1 << 64) - 1)
    blocks = list(block) + [0] * (5 - rank)
    w[11] = blocks[0] | (blocks[1] << 32)
    w[12] = blocks[2] | (blocks[3] << 32)
    code = 3 if dtype == 'bytes' else DTYPE_CODE[dtype]       # 3 = INT8: the engine moves bits
    w[13] = blocks[4] | (rank << 32) | (code << 40)
    return w


def pack_weights(weights, n, k, dtype):
    """W[n][k] (a flat row-major sequence of element bit patterns) in packed order, as bytes."""
    g, e = group_of(dtype), ELEMENT_BYTES[dtype]
    out = bytearray(n * k * e)
    pos = 0
    for nb in range(n // LANES):
        for s in range(k // g):
            for j in range(g):
                col = s * g + j
                for lane in range(LANES):
                    out[pos:pos + e] = int(weights[(nb * LANES + lane) * k + col]).to_bytes(e, 'little')
                    pos += e
    return bytes(out)


BLOCK = 128            # block-scale granularity of the FP8 checkpoints, in K and in N


def _scalar(b, value):
    """An address given as a number or as a scalar the kernel already holds."""
    return b.const(value) if isinstance(value, int) else value


def build_gemv(b, plan, *, x_map_addr, w_map_addr, out_addr, ablate=(), pipeline=True, programs=1,
               x_scale_addr=None, w_scale_addr=None, out_dtype='f32'):
    """Emit y = W . x for packed W into builder `b`. y is N elements at out_addr, binary32 or
    (`out_dtype='bf16'`) each result rounded once more to bfloat16. Every address is a number or a
    scalar value of the kernel (a launch argument, an address computed from the program id).

    The K sweep is a software pipeline over three weight windows: while the
    matrix unit consumes one command's weights, the loads of the next two are
    in flight, so a load's latency is not paid per command. A window is
    reloaded only after the command that read it has completed. Nothing is
    carried across the loop's back edge: each body starts its own loads and
    ends with none outstanding.

    With `x_scale_addr` and `w_scale_addr` it is the block-scaled FP8 linear
    layer: K is taken in blocks of 128, and after each block the accumulator
    is scaled and added to the carried result,

        y[n] += (sum over the block of x[k] * W[n][k]) * sx[kb] * sw[n // 128][kb]

    two binary32 multiplies and one add per block, in that order. `sx` is
    K/128 binary32 values, `sw` is (N/128) x (K/128), row-major. A block's
    epilogue runs at the start of the next body, after that body's first loads
    are issued, so it overlaps their latency.

    `ablate` leaves a stage out to time the others ('load': the weight loads,
    'mmv': the matrix commands); the result is then not the product.
    `pipeline=False` loads and consumes one command at a time.
    `programs` > 1 makes it a grid kernel: the 256-output steps are split
    between the programs of the x axis as evenly as they divide (the first
    n_steps mod programs programs take one more), so a launch over that many
    cores splits the outputs between them.
    """
    scaled = x_scale_addr is not None
    if programs > plan.n_steps:
        raise Diagnostic(f'{plan.n_steps} output steps are fewer than {programs} programs',
                         because='every program takes at least one 256-output step', source='tnca_cc.gemv')
    steps_per_program, extra_steps = divmod(plan.n_steps, programs)
    b.comment(plan.describe() + (', block scales' if scaled else ''))
    nwin = plan.windows if pipeline else 1
    per_x = plan.commands_per_x
    lines_per_x = per_x * plan.groups
    if scaled:
        if not pipeline or plan.k % BLOCK or BLOCK % plan.k_per_x or BLOCK // plan.k_per_x > nwin:
            raise Diagnostic(f'block scales need the pipeline, K a multiple of {BLOCK} and a block of at most '
                             f'{nwin} activation registers', because='one loop body is one block of K',
                             source='tnca_cc.gemv')
        body_x = BLOCK // plan.k_per_x
    else:
        body_x = nwin if pipeline else 1
    wx = [b.window(1, name=f'wx{i}') for i in range(nwin)]
    ww = [b.window(plan.w_registers, name=f'ww{i}') for i in range(nwin)]
    dx = b.descriptor(_scalar(b, x_map_addr), name='dx')
    dw = b.descriptor(_scalar(b, w_map_addr), name='dw')
    bar_x = [b.barrier(name=f'x{i}') for i in range(nwin)]
    bar_w = [b.barrier(name=f'w{i}') for i in range(nwin)]
    bar_mv = b.barrier(name='mmv')
    acc = b.accumulator(name='acc')
    carried = b.accumulator(name='carried') if scaled else None
    s_out = _scalar(b, out_addr)
    zero = b.const(0)
    if scaled:
        s_xscale, s_wscale = _scalar(b, x_scale_addr), _scalar(b, w_scale_addr)
    out_bytes = {'f32': 4, 'bf16': 2}[out_dtype]
    dma = _DMA_DTYPE[plan.dtype]
    k_blocks = plan.k // BLOCK

    def sweep(block0, xstep0, x_count, after_issue=None):
        """`x_count` activation registers' worth of commands, starting at activation step `xstep0`."""
        commands = x_count * per_x
        k0 = b.sbini('mul', xstep0, plan.k_per_x, comment='first k of this body')
        line0 = b.sbini('mul', xstep0, lines_per_x, comment='first weight line of this body')
        xtok = []
        for j in range(x_count):
            tok = b.barrier_arm(bar_x[j % nwin], arrivals=0, ops=1)
            b.dma_load(wx[j % nwin], dx, [k0 if j == 0 else b.sbini('add', k0, j * plan.k_per_x)], tok, dtype=dma)
            xtok.append(tok)
            if not pipeline:
                b.barrier_wait(tok)
        wtok, mtok = {}, {}

        def load(c):
            if 'load' in ablate:
                return
            line = line0 if c == 0 else b.sbini('add', line0, c * plan.groups)
            wtok[c] = b.barrier_arm(bar_w[c % nwin], arrivals=0, ops=1)
            b.dma_load(ww[c % nwin], dw, [block0, line, zero], wtok[c], dtype='i8')

        for c in range(min(nwin, commands)):
            load(c)
        if after_issue is not None:
            after_issue()
        for c in range(commands):
            if c % per_x == 0 and pipeline:
                b.barrier_wait(xtok[c // per_x])
            if c in wtok:
                b.barrier_wait(wtok[c])
            if c - 1 in mtok:
                b.barrier_wait(mtok[c - 1])
            if 'mmv' not in ablate:
                mtok[c] = b.barrier_arm(bar_mv, arrivals=0, ops=1)
                b.mmv_async(acc, wx[(c // per_x) % nwin], ww[c % nwin], mtok[c], dtype=plan.dtype,
                            groups=plan.groups, chunk=c % per_x)
            # the window command c - 1 read is free now; the load after the ones in flight goes there
            nxt = c + nwin - 1 if nwin > 1 else c + 1
            if nxt < commands and nxt >= nwin:
                load(nxt)
        if commands - 1 in mtok:
            b.barrier_wait(mtok[commands - 1])

    def block_epilogue(nstep, kb):
        """carried += acc * sx[kb] * sw[output block of the row][kb], for the sixteen rows."""
        b.comment('block epilogue: scale the accumulator into the carried result')
        vsx = b.splat(b.sload(b.sbin('add', s_xscale, b.sbini('mul', kb, 4)), size='w'), dtype='f32')
        # rows 0-7 are the first 128 outputs of this step, rows 8-15 the second
        row0 = b.sbini('mul', nstep, plan.outputs_per_command // BLOCK * k_blocks * 4)
        base = b.sbin('add', b.sbin('add', s_wscale, row0), b.sbini('mul', kb, 4))
        vsw = [b.splat(b.sload(base, offset=h * k_blocks * 4, size='w'), dtype='f32')
               for h in range(plan.outputs_per_command // BLOCK)]
        rows_per_block = BLOCK // LANES
        for row in range(ROWS):
            s_row = b.const(row)
            v = b.vbin('mul', b.acc_read(acc, s_row), vsx, dtype='f32')
            v = b.vbin('mul', v, vsw[row // rows_per_block], dtype='f32')
            b.acc_write(carried, s_row, b.vbin('add', b.acc_read(carried, s_row), v, dtype='f32'))

    if programs > 1:
        # the first `extra_steps` programs take one step more: first = p * q + min(p, r), count = q + (p < r)
        pid = b.program_id(0)
        first = b.sbini('mul', pid, steps_per_program, comment='first output step of this program')
        for i in range(extra_steps):
            first = b.sbin('add', first, b.scmp('lt', b.const(i), pid))
        nstep = b.sbini('add', first, 0)
        last = b.sbini('add', first, steps_per_program)
        if extra_steps:
            last = b.sbin('add', last, b.scmp('lt', pid, b.const(extra_steps)))
    else:
        nstep, last = b.const(0), plan.n_steps
    with b.loop(nstep, last, 'gemv_n'):
        b.acc_zero(acc)
        block0 = b.sbini('mul', nstep, ROWS, comment='first output block of this step')
        if scaled:
            b.acc_zero(carried)
            kb = b.const(0)
            with b.loop(kb, k_blocks, 'gemv_k'):
                def previous():
                    # the block before this one (block 0 again on the first pass: the accumulator is zero)
                    prev = b.sbin('sub', kb, b.scmp('ne', kb, zero))
                    block_epilogue(nstep, prev)
                    b.acc_zero(acc)
                sweep(block0, b.sbini('mul', kb, body_x), body_x, after_issue=previous)
            block_epilogue(nstep, b.const(k_blocks - 1))
        else:
            full, tail = divmod(plan.x_steps, body_x)
            if full:
                body = b.const(0)
                with b.loop(body, full, 'gemv_k'):
                    sweep(block0, b.sbini('mul', body, body_x), body_x)
            if tail:
                sweep(block0, b.const(full * body_x), tail)
        b.comment('accumulator epilogue: sixteen output blocks, one row each')
        row_base = b.sbin('add', s_out, b.sbini('mul', nstep, plan.outputs_per_command * out_bytes))
        result = carried if scaled else acc
        for row in range(ROWS):
            v = b.acc_read(result, b.const(row))
            if out_dtype == 'bf16':
                b.store(row_base, b.vcvt('f32', 'bf16', v), size='h', offset=row * LANES * 2)
            else:
                b.store(row_base, v, offset=row * LANES * 4)
    return plan


# ---- the streamed form ---------------------------------------------------------
#
# With the windows above, a weight line in flight holds a vector register, and a
# context names sixty-four: at a line latency of fifty to ninety cycles that is a
# fifth of the port. The matrix stream (capability `matrix_stream`) removes the
# register from the path: `t.ld.async` with layout 1 sends its lines, in issue
# order, to the matrix unit, and `m.mmv.dp.async.sx` takes them one a cycle. A
# line in flight then holds one of the engine's line buffers and nothing else.
#
# The weights are packed in the order the matrix unit consumes them,
#
#     Ws[step][s][row][j * 16 + lane] = W[(step * 16 + row) * 16 + lane][s * G + j]
#
# (k group outer, accumulator row inner: a row returns sixteen cycles later, as
# the accumulate feedback needs), so a whole 256-output step is one sequential
# run of lines in memory. One command is `x_registers` registers of activations
# (sixteen groups each) against 256 * x_registers lines.
#
# Where those lines live is the plan's `outlets`. With 1 the steps follow one
# another (the packed layout). With the number of memory outlets of a machine
# whose home slice is the line number modulo that count (HOME_HASH 1), a step's
# lines are `outlets` lines apart and two steps start `step_lines` apart, a
# number prime to `outlets`: every line of step s then leaves by outlet
# (first line + s * step_lines) mod outlets, and the programs take the steps in
# rotation (program p the steps p, p + programs, ...), so with as many programs
# as outlets each outlet serves one program. The steps interleave, and the
# weights take the bytes of the packed layout plus at most `outlets` - 1 steps.
# On the U280 an outlet enters HBM at one port, and it moves about twice the
# lines when the reads it has in flight follow one program's sequential run
# (doc/r42_gemv_decode.md, "On the board"); the simulated memory does not show
# the difference.
class StreamPlan:
    def __init__(self, n, k, dtype, block_k=None, outlets=1):
        g = group_of(dtype)
        e = ELEMENT_BYTES[dtype]
        per_reg = LINE // e
        if g * LANES * e != LINE or n % (ROWS * LANES):
            raise Diagnostic(f'{n} x {k} {dtype} is not planned for the matrix stream',
                             because='a k group of one output block is one 64-byte line, a step 256 outputs',
                             source='tnca_cc.gemv')
        if block_k:
            # a block-scaled layer: one command per block of K, so its sum can be scaled before the next
            if block_k % per_reg or k % block_k or block_k // per_reg > 8:
                raise Diagnostic(f'a K block of {block_k} is not whole activation registers of K = {k}',
                                 because='one command reads at most eight registers', source='tnca_cc.gemv')
            nx = block_k // per_reg
        else:
            # as many registers as divide K; at most 256 elements, a TensorMap block dimension
            fits = [c for c in range(1, min(8, 256 // per_reg) + 1) if k % (c * per_reg) == 0]
            if not fits:
                raise Diagnostic(f'K = {k} is not a multiple of {per_reg}', because='x is loaded in whole registers',
                                 source='tnca_cc.gemv')
            nx = fits[-1]
        self.n, self.k, self.dtype = n, k, dtype
        self.group, self.element_bytes = g, e
        self.x_registers = nx
        self.k_per_command = nx * per_reg
        self.groups = self.k_per_command // g
        self.lines_per_command = ROWS * self.groups
        self.commands = k // self.k_per_command
        self.n_steps = n // (ROWS * LANES)
        self.outputs_per_command = ROWS * LANES
        if outlets < 1:
            raise Diagnostic(f'{outlets} memory outlets', source='tnca_cc.gemv')
        lines = ROWS * (k // g)                         # of one step
        step = lines
        while outlets > 1 and math.gcd(step, outlets) != 1:
            step += 1
        self.outlets = outlets
        self.step_lines = step                          # from one step's first line to the next step's
        self.weight_bytes = ((self.n_steps - 1) * step + (lines - 1) * outlets + 1) * LINE

    def describe(self):
        return (f'GEMV stream {self.n}x{self.k} {self.dtype}: {self.n_steps} steps x {self.commands} commands of '
                f'{self.lines_per_command} lines ({self.lines_per_command * LINE} B), {self.x_registers} x register(s)'
                + (f', a step\'s lines by one of {self.outlets} outlets' if self.outlets > 1 else ''))

    def x_map(self, base):
        return tensor_map(base, [self.k], [self.element_bytes], [self.k_per_command], self.dtype)

    def w_map(self, base):
        """TensorMap of the stream-packed weights: [step][k group][row][64 bytes]."""
        groups = self.k // self.group
        line = self.outlets * LINE
        return tensor_map(base, [self.n_steps, groups, ROWS, LINE], [self.step_lines * LINE, ROWS * line, line, 1],
                          [1, self.groups, ROWS, LINE], 'bytes')


def pack_weights_stream(weights, n, k, dtype):
    """W[n][k] (flat row-major element bit patterns) in the matrix stream's order, as bytes."""
    g, e = group_of(dtype), ELEMENT_BYTES[dtype]
    out = bytearray(n * k * e)
    pos = 0
    for step in range(n // (ROWS * LANES)):
        for s in range(k // g):
            for row in range(ROWS):
                for j in range(g):
                    col = s * g + j
                    for lane in range(LANES):
                        out[pos:pos + e] = int(weights[((step * ROWS + row) * LANES + lane) * k + col]).to_bytes(e, 'little')
                        pos += e
    return bytes(out)


def place_stream(packed, plan):
    """pack_weights_stream's bytes where `plan.w_map` reads them: `plan.weight_bytes` bytes."""
    if plan.outlets == 1:
        return bytes(packed)
    import numpy as np
    lines = np.frombuffer(packed, dtype=np.uint8).reshape(plan.n_steps, -1, LINE)
    at = (np.arange(plan.n_steps, dtype=np.int64)[:, None] * plan.step_lines
          + np.arange(lines.shape[1], dtype=np.int64)[None, :] * plan.outlets)
    image = np.zeros((plan.weight_bytes // LINE, LINE), dtype=np.uint8)
    image[at.reshape(-1)] = lines.reshape(-1, LINE)
    return image.tobytes()


def _program_steps(b, n_steps, programs):
    """(first step value, limit) of this program: the steps split between the programs as evenly as they divide."""
    if programs > n_steps:
        raise Diagnostic(f'{n_steps} output steps are fewer than {programs} programs',
                         because='every program takes at least one 256-output step', source='tnca_cc.gemv')
    if programs == 1:
        return b.const(0), n_steps
    each, extra = divmod(n_steps, programs)
    pid = b.program_id(0)
    first = b.sbini('mul', pid, each, comment='first output step of this program')
    for i in range(extra):
        first = b.sbin('add', first, b.scmp('lt', b.const(i), pid))
    nstep = b.sbini('add', first, 0)
    last = b.sbini('add', first, each)
    if extra:
        last = b.sbin('add', last, b.scmp('lt', pid, b.const(extra)))
    return nstep, last


def build_gemv_stream(b, plan, *, x_map_addr, w_map_addr, out_addr, programs=1, x_scale_addr=None,
                      w_scale_addr=None, out_dtype='f32', overlap=False, body=4):
    """y = W . x with the weights on the matrix stream (StreamPlan, pack_weights_stream).

    Commands are issued `body` to a loop body. Inside a body the weight load of command i + 1 is issued as soon
    as command i has been, so the engine runs on from one command's lines into the next and the matrix unit is
    fed without a gap; a body ends with nothing outstanding. The activations are loaded one command further
    ahead (those of command i + 2 in front of the weights of command i + 1, into the third of three windows): the
    engine walks one transfer at a time, so activations issued behind their own command's weights would start
    only when the previous command's weights had all been issued, and arrive after the matrix unit had gone
    idle (about a hundred cycles a command on the three-core bench).

    With the scale addresses it is the block-scaled FP8 layer (one command is one 128-wide block of K): after a
    command, its sum is scaled into a carried result held in sixteen vector registers,

        carried[row] += (acc[row] * sx[kb]) * sw[row // 8][kb]

    `overlap` alternates two accumulators and runs a command's scaling while the next command executes. It needs
    an accumulator read that does not wait for the matrix unit (a second read port: not in today's RTL).
    """
    from .ir import VECTOR
    scaled = x_scale_addr is not None
    if scaled and plan.k_per_command != BLOCK:
        raise Diagnostic('a block-scaled stream wants one command per 128-wide block (StreamPlan block_k)',
                         source='tnca_cc.gemv')
    overlap = overlap and scaled
    b.comment(plan.describe() + (', block scales' if scaled else '') + (', overlapped scaling' if overlap else ''))
    count = plan.commands
    per_body = min(body, count)
    full, tail = divmod(count, per_body)
    wx = [b.window(plan.x_registers, name=f'wx{i}') for i in range(3)]
    sink = [b.window(1, name=f'sink{i}') for i in range(2)]
    dx = b.descriptor(_scalar(b, x_map_addr), name='dx')
    dw = b.descriptor(_scalar(b, w_map_addr), name='dw')
    bar_x = [b.barrier(name=f'x{i}') for i in range(3)]
    bar_w = [b.barrier(name=f'w{i}') for i in range(2)]
    bar_mv = [b.barrier(name=f'mmv{i}') for i in range(2)]
    accs = [b.accumulator(name='acc0'), b.accumulator(name='acc1')] if overlap else [b.accumulator(name='acc')] * 2
    s_out = _scalar(b, out_addr)
    zero = b.const(0)
    dma = _DMA_DTYPE[plan.dtype]
    out_bytes = {'f32': 4, 'bf16': 2}[out_dtype]
    k_blocks = plan.k // BLOCK
    if scaled:
        s_xscale, s_wscale = _scalar(b, x_scale_addr), _scalar(b, w_scale_addr)
        carried = [b._value(VECTOR, 'f32', hint='car') for _ in range(ROWS)]

    def scale_into_carried(nstep, command, acc):
        """carried += acc * sx[kb] * sw[output block of the row][kb]; `command` is the block of K."""
        b.comment('scale the block sum into the carried result')
        vsx = b.splat(b.sload(b.sbin('add', s_xscale, b.sbini('mul', command, 4)), size='w'), dtype='f32')
        row0 = b.sbini('mul', nstep, plan.outputs_per_command // BLOCK * k_blocks * 4)
        base = b.sbin('add', b.sbin('add', s_wscale, row0), b.sbini('mul', command, 4))
        vsw = [b.splat(b.sload(base, offset=h * k_blocks * 4, size='w'), dtype='f32')
               for h in range(plan.outputs_per_command // BLOCK)]
        # Stage by stage across the sixteen rows, not row by row: the core issues in order, so a row's chain of
        # read, multiply, multiply, add would wait out each latency in turn, while sixteen independent
        # operations of one stage go a cycle apart.
        rows = [b.acc_read(acc, b.const(row)) for row in range(ROWS)]
        rows = [b.vbin('mul', v, vsx, dtype='f32') for v in rows]
        rows = [b.vbin('mul', v, vsw[row // (BLOCK // LANES)], dtype='f32') for row, v in enumerate(rows)]
        rows = [b.vbin('add', carried[row], v, dtype='f32') for row, v in enumerate(rows)]
        for row, v in enumerate(rows):
            b._emit('assign', [], [carried[row], v])

    def sweep(nstep, first_command, commands):
        """`commands` consecutive commands starting at command `first_command` (a scalar value)."""
        xtok, wtok, mtok = {}, {}, {}

        def load_x(i):
            command = first_command if i == 0 else b.sbini('add', first_command, i)
            xtok[i] = b.barrier_arm(bar_x[i % 3], arrivals=0, ops=1)
            b.dma_load(wx[i % 3], dx, [b.sbini('mul', command, plan.k_per_command)], xtok[i], dtype=dma)

        def load_w(i):
            command = first_command if i == 0 else b.sbini('add', first_command, i)
            wtok[i] = b.barrier_arm(bar_w[i % 2], arrivals=0, ops=1)
            b.dma_load(sink[i % 2], dw, [nstep, b.sbini('mul', command, plan.groups), zero, zero], wtok[i],
                       dtype='i8', to_matrix=True)

        waited = set()

        def wait(token):
            if id(token) not in waited:
                waited.add(id(token))
                b.barrier_wait(token)

        # A transfer issued behind a weight load waits for that load's whole walk, and the walk ends only as the
        # matrix command consumes it: so no transfer may stand between a weight load and its matrix command
        # (the core would wait for the engine, the engine for the matrix unit, and the matrix command would
        # never be issued). Activations therefore always go before the weights in program order.
        load_x(0)
        if commands > 1:
            load_x(1)
        load_w(0)
        for i in range(commands):
            acc = accs[i % 2]
            wait(xtok[i])
            if i >= 1 and not overlap:
                wait(mtok[i - 1])           # the same accumulator: its command has completed
            if scaled:
                b.acc_zero(acc)
            mtok[i] = b.barrier_arm(bar_mv[i % 2], arrivals=0, ops=1)
            b.mmv_async(acc, wx[i % 3], sink[i % 2], mtok[i], dtype=plan.dtype, stream=plan.x_registers)
            # The matrix unit runs one command at a time, so issuing command i waited for command i - 1:
            # its activation window and its weight load are free, and its sum is final.
            if i >= 1:
                wait(mtok[i - 1])
                wait(wtok[i - 1])
            if i + 2 < commands:
                load_x(i + 2)
            if i + 1 < commands:
                load_w(i + 1)
            if overlap and i >= 1:
                scale_into_carried(nstep, b.sbini('add', first_command, i - 1), accs[(i - 1) % 2])
            if scaled and not overlap:
                wait(mtok[i])
                scale_into_carried(nstep, first_command if i == 0 else b.sbini('add', first_command, i), acc)
        last = commands - 1
        wait(mtok[last])
        wait(wtok[last])
        if overlap:
            scale_into_carried(nstep, b.sbini('add', first_command, last), accs[last % 2])

    if plan.outlets > 1 and programs > 1:
        # the steps in rotation: a program's steps are then the lines of one memory outlet (StreamPlan)
        if programs > plan.n_steps:
            raise Diagnostic(f'{plan.n_steps} output steps are fewer than {programs} programs',
                             because='every program takes at least one 256-output step', source='tnca_cc.gemv')
        nstep, limit, stride = b.sbini('add', b.program_id(0), 0, comment='first output step of this program'), \
            plan.n_steps, programs
    else:
        (nstep, limit), stride = _program_steps(b, plan.n_steps, programs), 1
    with b.loop(nstep, limit, 'gemv_n', step=stride):
        if scaled:
            vzero = b.vmovi(0, dtype='f32')
            for row in range(ROWS):
                b._emit('assign', [], [carried[row], vzero])
        else:
            b.acc_zero(accs[0])
        if full:
            jb = b.const(0)
            with b.loop(jb, full, 'gemv_k'):
                sweep(nstep, b.sbini('mul', jb, per_body), per_body)
        if tail:
            sweep(nstep, b.const(full * per_body), tail)
        b.comment('result: sixteen output blocks, one row each')
        row_base = b.sbin('add', s_out, b.sbini('mul', nstep, plan.outputs_per_command * out_bytes))
        for row in range(ROWS):
            v = carried[row] if scaled else b.acc_read(accs[0], b.const(row))
            if out_dtype == 'bf16':
                b.store(row_base, b.vcvt('f32', 'bf16', v), size='h', offset=row * LANES * 2)
            else:
                b.store(row_base, v, offset=row * LANES * 4)
    return plan


# ---- a linear layer of a model, one row of activations ----------------------
#
# The launch arguments are five pointers (LINEAR_SIGNATURE). The activations
# arrive as the model holds them (bfloat16, any address); the matrix unit takes
# them from whole 64-byte lines, so each program first writes its own copy into
# a staging area of the runtime block -- for an FP8 layer the copy IS the
# layer's dynamic quantisation -- and drains its stores (the transfer engine
# reads memory beside the LSU) before the first transfer.
#
# The runtime block is one 64-byte aligned buffer per session:
#
#   RT_MAPS    TensorMaps of the staging areas: [format][program], 256 bytes each: the two formats with a box
#              of one line (the windowed product), then the two with the box of one matrix-stream command
#   RT_SCALES  per program, the activation scales of the layer in flight (binary32)
#   RT_STAGE   per program, STAGE_BYTES of activations
LINEAR_SIGNATURE = {'x': '*i64', 'out': '*i64', 'wmap': '*i64', 'wscale': '*i64', 'rt': '*i64'}
MAX_PROGRAMS = 4
STAGE_BYTES = 16384
SCALE_BYTES = 512
RT_MAPS = 0
RT_SCALES = RT_MAPS + 4 * MAX_PROGRAMS * 256
RT_STAGE = RT_SCALES + MAX_PROGRAMS * SCALE_BYTES
RT_BYTES = RT_STAGE + MAX_PROGRAMS * STAGE_BYTES
_STAGE_FORMAT = {'e4m3': 0, 'bf16': 1}
_STREAM_FORMAT = {'e4m3': 2, 'bf16': 3}
# elements of activations one matrix-stream command of a model's layer takes: a 128-wide block of the
# block-scaled FP8 layer (two registers), eight registers of bfloat16
STREAM_COMMAND_K = {'e4m3': BLOCK, 'bf16': 256}


def runtime_block(base):
    """The TensorMaps of the runtime block at device address `base`, as the bytes of its first RT_SCALES bytes."""
    if base % LINE:
        raise Diagnostic(f'the runtime block at {base:#x} is not on a 64-byte line',
                         because='the line-wide transfer engine moves rows that start on a line', source='tnca_cc.gemv')
    out = bytearray()
    for dtype in ('e4m3', 'bf16'):
        e = ELEMENT_BYTES[dtype]
        for program in range(MAX_PROGRAMS):
            words = tensor_map(base + RT_STAGE + program * STAGE_BYTES, [STAGE_BYTES // e], [e], [LINE // e], dtype)
            out += b''.join(int(w).to_bytes(8, 'little') for w in words)
    for dtype in ('e4m3', 'bf16'):
        e = ELEMENT_BYTES[dtype]
        for program in range(MAX_PROGRAMS):
            words = tensor_map(base + RT_STAGE + program * STAGE_BYTES, [STAGE_BYTES // e], [e],
                               [STREAM_COMMAND_K[dtype]], dtype)
            out += b''.join(int(w).to_bytes(8, 'little') for w in words)
    return bytes(out)


def build_linear(b, plan, *, programs=1, scaled=False):
    """A linear layer at one row of activations, y[N] = W[N][K] . x[K], as a grid kernel over `programs` cores.

    `plan.dtype` 'bf16' (not scaled): x and W are bfloat16, the sums are binary32 and y is bfloat16.

    `plan.dtype` 'e4m3' with `scaled`: the block-scaled FP8 layer of the finegrained-fp8 kernels. For each
    128-wide block of K,

        a_s = max|x| / 448        q = x / max(a_s, 1e-12) rounded to E4M3

    both divisions IEEE (tnca_cc.mathlib.div_ieee; the reciprocal of the block is shared by its elements),
    then build_gemv's block-scaled sum with a_s as the activation scale.

    With a `StreamPlan` (`stream_plan`) the product is build_gemv_stream's: the weights, packed in the stream's
    order, go from the transfer engine straight to the matrix unit (capability matrix_stream).
    """
    from . import mathlib
    dtype = plan.dtype
    if scaled != (dtype == 'e4m3') or dtype not in _STAGE_FORMAT:
        raise Diagnostic(f'a {dtype} layer {"with" if scaled else "without"} block scales is not planned',
                         because='the FP8 layers are block-scaled E4M3 and the others bfloat16', source='tnca_cc.gemv')
    if programs > MAX_PROGRAMS or plan.k * plan.element_bytes > STAGE_BYTES or plan.k // BLOCK * 4 > SCALE_BYTES:
        raise Diagnostic(f'{programs} programs of K = {plan.k} do not fit the runtime block',
                         because=f'{MAX_PROGRAMS} staging areas of {STAGE_BYTES} bytes', source='tnca_cc.gemv')
    args = b.special('arg_base')
    s_x = b.sload(args, 0, comment='activations')
    s_out = b.sload(args, 8, comment='result')
    s_wmap = b.sload(args, 16, comment='TensorMap of the packed weights')
    s_wscale = b.sload(args, 24, comment='weight scales')
    s_rt = b.sload(args, 32, comment='runtime block')
    pid = b.program_id(0)
    stage = b.sbin('add', b.sbini('add', s_rt, RT_STAGE), b.sbini('mul', pid, STAGE_BYTES),
                   comment='this program\'s staging area')
    s_xscale = b.sbin('add', b.sbini('add', s_rt, RT_SCALES), b.sbini('mul', pid, SCALE_BYTES))
    stream = isinstance(plan, StreamPlan)
    if stream and plan.k_per_command != STREAM_COMMAND_K[dtype]:
        raise Diagnostic(f'a stream command of {plan.k_per_command} {dtype} activations',
                         because=f'the runtime block maps the staging area in boxes of {STREAM_COMMAND_K[dtype]}',
                         source='tnca_cc.gemv')
    s_xmap = b.sbin('add', b.sbini('add', s_rt, RT_MAPS + (_STREAM_FORMAT if stream else _STAGE_FORMAT)[dtype]
                                   * MAX_PROGRAMS * 256),
                    b.sbini('mul', pid, 256))
    if scaled:
        consts = {}

        def k(value):
            import struct
            bits = struct.unpack('<I', struct.pack('<f', value))[0]
            if bits not in consts:
                consts[bits] = b.vmovi(bits, dtype='f32')
            return consts[bits]
        for value in (1.0, 448.0, 1e-12):
            k(value)
        chunks = BLOCK // LANES
        kb = b.const(0)
        with b.loop(kb, plan.k // BLOCK, 'quant'):
            src = b.sbin('add', s_x, b.sbini('mul', kb, BLOCK * 2))
            dst = b.sbin('add', stage, b.sbini('mul', kb, BLOCK))
            # the block is read twice (its maximum, then its quotients) rather than held in eight registers:
            # the weight windows of the product below already name most of the context's sixty-four
            def chunk(c):
                return b.vcvt('bf16', 'f32', b.load(src, dtype='bf16', size='h', offset=c * LANES * 2))
            amax = b.vun('abs', chunk(0), dtype='f32')
            for c in range(1, chunks):
                amax = b.vbin('max', amax, b.vun('abs', chunk(c), dtype='f32'), dtype='f32')
            amax = b.reduce('max', amax, dtype='f32', broadcast=True)
            # Both divisions are IEEE (mathlib.div_ieee, as the Triton lowering of the Hub kernel takes them):
            # bfloat16 activations over max|x| / 448 land on E4M3 rounding ties by construction, so a scale
            # one unit out moves codes.
            a_s = mathlib.div_ieee(b, k, amax, k(448.0))
            den = b.vbin('max', a_s, k(1e-12), dtype='f32')
            r = mathlib.rcp(b, k, den)
            for c in range(chunks):
                q = mathlib.div_with_rcp(b, chunk(c), den, r, ieee=True)
                b.store(dst, b.vcvt('f32', 'f8E4M3FN', q), size='b', offset=c * LANES)
            b.sstore(b.sbin('add', s_xscale, b.sbini('mul', kb, 4)), b.vextract(a_s, 0, dtype='f32'), size='w')
    else:
        i = b.const(0)
        with b.loop(i, plan.k // LANES, 'stage'):
            off = b.sbini('mul', i, LANES * 2)
            b.store(b.sbin('add', stage, off), b.load(b.sbin('add', s_x, off), dtype='bf16', size='h'), size='h')
    b.fence()
    (build_gemv_stream if stream else build_gemv)(
        b, plan, x_map_addr=s_xmap, w_map_addr=s_wmap, out_addr=s_out, programs=programs,
        x_scale_addr=s_xscale if scaled else None, w_scale_addr=s_wscale if scaled else None, out_dtype='bf16')
    return plan


def stream_plan(n, k, dtype, outlets=1):
    """The StreamPlan of a model's layer as build_linear takes it."""
    return StreamPlan(n, k, dtype, block_k=STREAM_COMMAND_K[dtype], outlets=outlets)


# ---- attention at one query row ------------------------------------------------
#
# One token attends to the cache. For each head both products are matrix-vector
# products: scores[t] = K[t] . q with the key cache as the matrix, and
# out[d] = sum over t of p[t] * V[t][d] with the value cache, transposed, as the
# matrix. The caches are kept packed for it, per key/value head:
#
#   keys    the layout of GemvPlan(T rounded up to 256, D): line (t // 16, d // 2)
#           holds K[t][d] at halfword (d % 2) * 16 + t % 16. A new row is D
#           halfwords scattered over D / 2 lines of one block.
#   values  the layout of GemvPlan(256, T) (the outputs are d, padded from D to
#           256): line (d // 16, t // 2) holds V[t][d] at halfword
#           (t % 2) * 16 + d % 16. A new row is D / 16 half lines.
#
# The kernel takes the three projections of the token as the model's linear
# layers leave them. Per head it normalises the query and the key (RMS norm over
# the head, times the norm's weight) and rotates them by the position (rotary
# embedding), in the vector unit; writes the token's own row into both packed
# caches (and into the model's caches, which a later prefill reads); then, head
# by head: the scores on the matrix unit, their softmax in the vector unit
# (binary32; the scores of positions past the token replaced by -inf), the
# probabilities rounded to bfloat16 into the staging area, and the output on the
# matrix unit. The key/value heads are split between the programs, and a program
# reads only the cache rows of its own heads, so no program waits for another's
# stores.
ATTENTION_SIGNATURE = {'q': '*i64', 'k': '*i64', 'v': '*i64', 'out': '*i64', 'keys': '*i64', 'values': '*i64',
                       'maps': '*i64', 'length': '*i64', 'rt': '*i64', 'qw': '*i64', 'kw': '*i64', 'cos': '*i64',
                       'sin': '*i64'}
PACK_SIGNATURE = {'keys': '*i64', 'values': '*i64', 'maps': '*i64', 'length': '*i64'}


class AttentionPlan:
    def __init__(self, heads, kv_heads, head_dim, bucket):
        if heads % kv_heads or head_dim % 32 or head_dim > 256:
            raise Diagnostic(f'{heads} heads over {kv_heads} key/value heads of {head_dim} are not planned',
                             because='a head is whole activation registers and its output one 256-output step',
                             source='tnca_cc.gemv')
        if bucket % 32 or (bucket > 256 and bucket % 256):
            raise Diagnostic(f'a cache of {bucket} positions is not planned',
                             because='the positions are whole activation registers, and 256-output steps past the first',
                             source='tnca_cc.gemv')
        self.heads, self.kv_heads, self.head_dim, self.bucket = heads, kv_heads, head_dim, bucket
        self.per_group = heads // kv_heads
        self.t_pad = -(-bucket // 256) * 256
        self.scores = GemvPlan(self.t_pad, head_dim, 'bf16', 1)
        self.values = GemvPlan(256, bucket, 'bf16', 1)
        self.key_bytes = self.t_pad * head_dim * 2            # one key/value head, packed
        self.value_bytes = 256 * bucket * 2
        self.rows = bucket // LANES                           # score rows: sixteen positions each
        self.rows_per_step = min(ROWS, self.rows)
        # the output's K sweep runs in bodies of this many activation registers (32 positions each), and only
        # as many bodies as hold positions up to the token's: two where they divide the cache, so that a body
        # never reaches past the 256-position steps the scores were computed for
        steps = self.values.x_steps
        self.value_body = 2 if steps % 2 == 0 else 3 if steps % 3 == 0 else 1
        self.value_bodies = steps // self.value_body
        self.stage_q = 0
        self.stage_p = -(-heads * head_dim * 2 // LINE) * LINE
        self.stage_s = self.stage_p + -(-bucket * 2 // LINE) * LINE
        if self.stage_s + bucket * 4 > STAGE_BYTES:
            raise Diagnostic(f'{heads} heads of {head_dim} and {bucket} positions do not fit a staging area',
                             because=f'{STAGE_BYTES} bytes a program', source='tnca_cc.gemv')

    def describe(self):
        return (f'attention {self.heads} heads ({self.kv_heads} key/value) x {self.head_dim}, {self.bucket} positions: '
                f'scores {self.scores.describe()}; output {self.values.describe()}')

    def maps(self, key_base, value_base):
        """The TensorMaps of the packed caches at those device addresses: kv_heads of keys, then of values."""
        if key_base % LINE or value_base % LINE:
            raise Diagnostic('the packed caches are not on a 64-byte line',
                             because='the line-wide transfer engine moves rows that start on a line', source='tnca_cc.gemv')
        words = []
        for g in range(self.kv_heads):
            words += self.scores.w_map(key_base + g * self.key_bytes)
        for g in range(self.kv_heads):
            words += self.values.w_map(value_base + g * self.value_bytes)
        return b''.join(int(w).to_bytes(8, 'little') for w in words)


def pack_keys(keys, plan):
    """K[t][d] of one key/value head (flat row-major bfloat16 patterns, `bucket` rows) -> its packed bytes."""
    t, d = plan.bucket, plan.head_dim
    padded = list(keys) + [0] * ((plan.t_pad - t) * d)
    return pack_weights(padded, plan.t_pad, d, 'bf16')


def pack_values(values, plan):
    """V[t][d] of one key/value head (flat row-major bfloat16 patterns) -> its packed bytes."""
    t, d = plan.bucket, plan.head_dim
    transposed = [0] * (256 * t)
    for row in range(d):
        for col in range(t):
            transposed[row * t + col] = values[col * d + row]
    return pack_weights(transposed, 256, t, 'bf16')


class _Pipe:
    """The windows and barriers of build_gemv's pipelined K sweep, for kernels that run several sweeps."""

    def __init__(self, b, x_map_addr):
        self.wx = [b.window(1, name=f'wx{i}') for i in range(WINDOWS)]
        self.ww = [b.window(ROWS, name=f'ww{i}') for i in range(WINDOWS)]
        self.dx = b.descriptor(x_map_addr, name='dx')
        self.bar_x = [b.barrier(name=f'x{i}') for i in range(WINDOWS)]
        self.bar_w = [b.barrier(name=f'w{i}') for i in range(WINDOWS)]
        self.bar_mv = b.barrier(name='mmv')
        self.acc = b.accumulator(name='acc')
        self.zero = b.const(0)

    def sweep(self, b, plan, dw, block0, xstep0, x_count, x_base):
        """`x_count` activation registers' worth of commands into the accumulator, as build_gemv's sweep:
        the activations are elements x_base + k of the staging map, the weights box `block0` of `dw`."""
        nwin, per_x = WINDOWS, plan.commands_per_x
        commands = x_count * per_x
        k0 = b.sbin('add', x_base, b.sbini('mul', xstep0, plan.k_per_x), comment='first activation of this body')
        line0 = b.sbini('mul', xstep0, per_x * plan.groups, comment='first weight line of this body')
        xtok = []
        for j in range(x_count):
            tok = b.barrier_arm(self.bar_x[j % nwin], arrivals=0, ops=1)
            b.dma_load(self.wx[j % nwin], self.dx, [k0 if j == 0 else b.sbini('add', k0, j * plan.k_per_x)], tok,
                       dtype=_DMA_DTYPE[plan.dtype])
            xtok.append(tok)
        wtok, mtok = {}, {}

        def load(c):
            line = line0 if c == 0 else b.sbini('add', line0, c * plan.groups)
            wtok[c] = b.barrier_arm(self.bar_w[c % nwin], arrivals=0, ops=1)
            b.dma_load(self.ww[c % nwin], dw, [block0, line, self.zero], wtok[c], dtype='i8')

        for c in range(min(nwin, commands)):
            load(c)
        for c in range(commands):
            if c % per_x == 0:
                b.barrier_wait(xtok[c // per_x])
            b.barrier_wait(wtok[c])
            if c - 1 in mtok:
                b.barrier_wait(mtok[c - 1])
            mtok[c] = b.barrier_arm(self.bar_mv, arrivals=0, ops=1)
            b.mmv_async(self.acc, self.wx[(c // per_x) % nwin], self.ww[c % nwin], mtok[c], dtype=plan.dtype,
                        groups=plan.groups, chunk=c % per_x)
            nxt = c + nwin - 1
            if nwin <= nxt < commands:
                load(nxt)
        b.barrier_wait(mtok[commands - 1])

    def product(self, b, plan, dw, block0, x_base, label, body=None, count=None):
        """The whole K of `plan` for one 256-output step, added into the accumulator; or, with `body` and
        `count`, only its first `count` (a scalar, at least one) bodies of `body` activation registers."""
        if body is not None:
            index = b.const(0)
            with b.loop(index, count, label):
                self.sweep(b, plan, dw, block0, b.sbini('mul', index, body), body, x_base)
            return
        full, tail = divmod(plan.x_steps, WINDOWS)
        if full == 1:
            self.sweep(b, plan, dw, block0, self.zero, WINDOWS, x_base)
        elif full:
            body = b.const(0)
            with b.loop(body, full, label):
                self.sweep(b, plan, dw, block0, b.sbini('mul', body, WINDOWS), WINDOWS, x_base)
        if tail:
            self.sweep(b, plan, dw, block0, b.const(full * WINDOWS), tail, x_base)


def _scatter_pattern(b):
    """Lane i -> (i // 2) * 32 + (i % 2) * 16: where element d = 16 c + i of a key row goes, in halfwords from
    line 8 c of its block, before its position's lane is added."""
    lanes = b.arange()
    line = b.vbin('shl', b.vbin('lshr', lanes, b.vmovi(1), dtype='i32'), b.vmovi(5), dtype='i32')
    half = b.vbin('shl', b.vbin('and', lanes, b.vmovi(1), dtype='i32'), b.vmovi(4), dtype='i32')
    return b.vbin('or', line, half, dtype='i32')


def _cache_row(b, plan, s_t, k_src, v_src, key_base, value_base, k_copy=None, v_copy=None):
    """Position `s_t` of one key/value head's packed caches from head_dim bfloat16 keys at k_src and values at
    v_src; with k_copy and v_copy, the same rows to those addresses as they are (the model's caches)."""
    d, t = plan.head_dim, plan.bucket
    index = b.vbin('add', _scatter_pattern(b), b.splat(b.sbini('and', s_t, LANES - 1), dtype='i32'), dtype='i32')
    block = b.sbin('add', key_base, b.sbini('mul', b.sbini('lshr', s_t, 4), d // 2 * LINE),
                   comment='the block of sixteen positions this one is in')
    for c in range(d // LANES):
        value = b.load(k_src, dtype='bf16', size='h', offset=c * LANES * 2)
        if k_copy is not None:
            b.store(k_copy, value, size='h', offset=c * LANES * 2)
        b.scatter(block if c == 0 else b.sbini('add', block, c * 8 * LINE), index, value, size='h')
    half = b.sbin('add', value_base, b.sbini('mul', s_t, LINE // 2), comment='line t // 2, half t % 2')
    for nb in range(d // LANES):
        value = b.load(v_src, dtype='bf16', size='h', offset=nb * LANES * 2)
        if v_copy is not None:
            b.store(v_copy, value, size='h', offset=nb * LANES * 2)
        b.store(half if nb == 0 else b.sbini('add', half, nb * (t // 2) * LINE), value, size='h')


def _f32(value):
    import struct
    return struct.unpack('<I', struct.pack('<f', value))[0]


def _norm_rotate(b, k, plan, src, dst, s_w, s_cos, s_sin, eps):
    """One head of a projection, D bfloat16 at `src`, normalised and rotated into D bfloat16 at `dst`:

        n = x * rsqrt(mean(x * x) + eps)         binary32, rounded to bfloat16 (the norm returns the model's type)
        a = n * w
        dst[i] = a[i] * cos[i] - a[i + D/2] * sin[i]                 i < D/2      (rotate_half: (-x2, x1))
        dst[i] = a[i] * cos[i] + a[i - D/2] * sin[i]                 i >= D/2

    binary32 after the first rounding, one rounding to bfloat16 at the store. The head is read twice (its mean,
    then its elements) rather than held in registers."""
    from . import mathlib
    chunks = plan.head_dim // LANES
    half = chunks // 2

    def bf16(base, c):
        return b.vcvt('bf16', 'f32', b.load(base, dtype='bf16', size='h', offset=c * LANES * 2))

    total = None
    for c in range(chunks):
        x = bf16(src, c)
        total = b.vbin('mul', x, x, dtype='f32') if total is None else b.vfma(x, x, total, dtype='f32')
    mean = b.vbin('mul', b.reduce('add', total, dtype='f32', broadcast=True), k(1.0 / plan.head_dim), dtype='f32')
    r = mathlib.rsqrt(b, k, b.vbin('add', mean, k(eps), dtype='f32'))

    def normed(c):
        n = b.vcvt('f32', 'bf16', b.vbin('mul', bf16(src, c), r, dtype='f32'))
        return b.vbin('mul', b.vcvt('bf16', 'f32', n), bf16(s_w, c), dtype='f32')

    for c in range(half):
        lo, hi = normed(c), normed(c + half)
        first = b.vfms(lo, bf16(s_cos, c), b.vbin('mul', hi, bf16(s_sin, c), dtype='f32'), dtype='f32')
        second = b.vfma(hi, bf16(s_cos, c + half), b.vbin('mul', lo, bf16(s_sin, c + half), dtype='f32'), dtype='f32')
        b.store(dst, b.vcvt('f32', 'bf16', first), size='h', offset=c * LANES * 2)
        b.store(dst, b.vcvt('f32', 'bf16', second), size='h', offset=(c + half) * LANES * 2)


def build_attention(b, plan, *, programs=1, eps=1e-6):
    """Attention of one query row over a cache of `plan.bucket` positions, as a grid kernel over `programs` cores.

    Launch arguments (ATTENTION_SIGNATURE): q [heads][D], k and v [kv_heads][D], the token's projections, and
    out [heads][D], bfloat16 at any address; keys and values, the model's caches [kv_heads][bucket][D]; maps
    (AttentionPlan.maps); length, an int64 holding the token's position (the number of rows already in the
    caches); rt, the runtime block; qw and kw, the weights [D] of the query and key norms; cos and sin [D], the
    rotary embedding of the position.

        q', k' = rotate(norm(q) * qw), rotate(norm(k) * kw)          per head (_norm_rotate; `eps` is the norms')
        row `length` of the caches = k', v
        scores[t] = (K[t] . q') * D ** -0.5 for t <= length, -inf after it
        p = exp(scores - max) / sum, rounded to bfloat16
        out[d] = sum over t of p[t] * V[t][d]

    Positions past the token are not read where whole 256-position steps of the scores or whole bodies of the
    output's sweep lie past it, so the work follows the token's position and not the size of the cache.

    The two products are grouped sums of two in binary32 (ISA sec 9C.4); the softmax is binary32 with the
    refined exponential and reciprocal of tnca_cc.mathlib. `length` is read, not written.
    """
    from . import mathlib
    from .ir import VECTOR
    d, t, groups, per = plan.head_dim, plan.bucket, plan.kv_heads, plan.per_group
    if programs > min(MAX_PROGRAMS, groups):
        raise Diagnostic(f'{programs} programs over {groups} key/value heads', source='tnca_cc.gemv')
    b.comment(plan.describe())

    def k(value):
        # constants are made where they are used: none is held across the sweeps, whose windows name
        # fifty-one of the context's sixty-four registers
        return b.vmovi(_f32(value), dtype='f32')

    args = b.special('arg_base')
    s_q, s_k, s_v, s_out, s_keys, s_values, s_maps, s_len, s_rt, s_qw, s_kw, s_cos, s_sin = (
        b.sload(args, 8 * i) for i in range(13))
    pid = b.program_id(0)
    stage = b.sbin('add', b.sbini('add', s_rt, RT_STAGE), b.sbini('mul', pid, STAGE_BYTES),
                   comment='this program\'s staging area')
    s_xmap = b.sbin('add', b.sbini('add', s_rt, RT_MAPS + _STAGE_FORMAT['bf16'] * MAX_PROGRAMS * 256),
                    b.sbini('mul', pid, 256))
    s_p = b.sbini('add', stage, plan.stage_p)
    s_s = b.sbini('add', stage, plan.stage_s)
    pos = b.sload(s_len, 0, comment='the token\'s position')
    # Only the cache up to the token is read: the 256-position steps of the scores and the bodies of the
    # output's sweep that hold positions <= pos, and the score rows those bodies cover.
    n_run = b.sbin('min', b.sbini('add', b.sbini('lshr', pos, 8), 1), b.const(plan.scores.n_steps),
                   comment='256-position steps holding positions up to the token')
    if plan.value_body in (1, 2):
        v_run = b.sbin('min', b.sbini('add', b.sbini('lshr', pos, 4 + plan.value_body), 1), b.const(plan.value_bodies),
                       comment='bodies of the output sweep holding positions up to the token')
    else:
        v_run = b.const(plan.value_bodies)
    rows_run = b.sbini('mul', v_run, plan.value_body * 2, comment='score rows those bodies read')
    pipe = _Pipe(b, s_xmap)
    g, limit = _program_steps(b, groups, programs)
    with b.loop(g, limit, 'att_g'):
        kmap = b.sbin('add', s_maps, b.sbini('mul', g, 256))
        vmap = b.sbini('add', kmap, groups * 256)
        row = b.sbini('mul', b.sbin('add', b.sbini('mul', g, t), pos), d * 2, comment='this row of the model\'s caches')
        src = b.sbini('mul', g, d * 2)
        b.comment('the key, normalised and rotated, into its row of the model\'s cache; from there into the packed one')
        k_row = b.sbin('add', s_keys, row)
        _norm_rotate(b, k, plan, b.sbin('add', s_k, src), k_row, s_kw, s_cos, s_sin, eps)
        _cache_row(b, plan, pos, k_row, b.sbin('add', s_v, src), b.sload(kmap, 0), b.sload(vmap, 0),
                   v_copy=b.sbin('add', s_values, row))
        b.comment('the queries of this key/value head, normalised and rotated, onto whole lines')
        hq = b.const(0)
        with b.loop(hq, per, 'att_q'):
            q0 = b.sbini('mul', b.sbin('add', b.sbini('mul', g, per), hq), d * 2)
            _norm_rotate(b, k, plan, b.sbin('add', s_q, q0), b.sbin('add', stage, q0), s_qw, s_cos, s_sin, eps)
        b.fence()
        dk = b.descriptor(kmap, name='dk')
        dv = b.descriptor(vmap, name='dv')
        hh = b.const(0)
        with b.loop(hh, per, 'att_h'):
            head = b.sbin('add', b.sbini('mul', g, per), hh)
            b.comment('scores: the key cache against this head\'s query')
            x_q = b.sbini('mul', head, d, comment='the query, in elements of the staging area')
            vmax = b._value(VECTOR, 'f32', hint='max')
            b._emit('assign', [], [vmax, k(float('-inf'))])
            nstep = b.const(0)
            with b.loop(nstep, n_run, 'att_n'):
                b.acc_zero(pipe.acc)
                pipe.product(b, plan.scores, dk, b.sbini('mul', nstep, ROWS), x_q, 'att_k')
                r = b.const(0)
                with b.loop(r, plan.rows_per_step, 'att_s1'):
                    t0 = b.sbin('add', b.sbini('mul', nstep, ROWS * LANES), b.sbini('mul', r, LANES))
                    s = b.vbin('mul', b.acc_read(pipe.acc, r), k(d ** -0.5), dtype='f32')
                    after = b.vcmp('gt', b.vbin('add', b.arange(), b.splat(t0, dtype='i32'), dtype='i32'),
                                   b.splat(pos, dtype='i32'))
                    s = b.vselect(after, k(float('-inf')), s)
                    b.store(b.sbin('add', s_s, b.sbini('mul', t0, 4)), s)
                    b._emit('assign', [], [vmax, b.vbin('max', vmax, s, dtype='f32')])
            b.comment('softmax')
            top = b.reduce('max', vmax, dtype='f32', broadcast=True)
            vsum = b._value(VECTOR, 'f32', hint='sum')
            b._emit('assign', [], [vsum, k(0.0)])
            r = b.const(0)
            with b.loop(r, rows_run, 'att_s2'):
                at = b.sbin('add', s_s, b.sbini('mul', r, LANES * 4))
                e = mathlib.exp(b, k, b.vbin('sub', b.load(at), top, dtype='f32'))
                b.store(at, e)
                b._emit('assign', [], [vsum, b.vbin('add', vsum, e, dtype='f32')])
            inverse = mathlib.rcp(b, k, b.reduce('add', vsum, dtype='f32', broadcast=True))
            r = b.const(0)
            with b.loop(r, rows_run, 'att_s3'):
                p = b.vbin('mul', b.load(b.sbin('add', s_s, b.sbini('mul', r, LANES * 4))), inverse, dtype='f32')
                b.store(b.sbin('add', s_p, b.sbini('mul', r, LANES * 2)), b.vcvt('f32', 'bf16', p), size='h')
            b.fence()
            b.comment('output: the value cache against the probabilities')
            b.acc_zero(pipe.acc)
            pipe.product(b, plan.values, dv, pipe.zero, b.const(plan.stage_p // 2), 'att_v',
                         body=plan.value_body, count=v_run)
            dst = b.sbin('add', s_out, b.sbini('mul', head, d * 2))
            for row_index in range(d // LANES):
                b.store(dst, b.vcvt('f32', 'bf16', b.acc_read(pipe.acc, b.const(row_index))), size='h',
                        offset=row_index * LANES * 2)
    return plan


def build_attention_pack(b, plan, *, programs=1):
    """Rows 0 .. length - 1 of the model's caches into the packed ones (PACK_SIGNATURE): what a prefill wrote,
    before the first token-by-token step reads the packed caches. Row 0 is copied even at length 0."""
    d, t, groups = plan.head_dim, plan.bucket, plan.kv_heads
    if programs > min(MAX_PROGRAMS, groups):
        raise Diagnostic(f'{programs} programs over {groups} key/value heads', source='tnca_cc.gemv')
    b.comment('pack: ' + plan.describe())
    args = b.special('arg_base')
    s_keys, s_values, s_maps, s_len = (b.sload(args, 8 * i) for i in range(4))
    count = b.sload(s_len, 0, comment='rows in the caches')
    g, limit = _program_steps(b, groups, programs)
    with b.loop(g, limit, 'pack_g'):
        kmap = b.sbin('add', s_maps, b.sbini('mul', g, 256))
        key_base, value_base = b.sload(kmap, 0), b.sload(kmap, groups * 256)
        head = b.sbini('mul', g, t * d * 2)
        k_rows, v_rows = b.sbin('add', s_keys, head), b.sbin('add', s_values, head)
        row = b.const(0)
        with b.loop(row, count, 'pack_t'):
            at = b.sbini('mul', row, d * 2)
            _cache_row(b, plan, row, b.sbin('add', k_rows, at), b.sbin('add', v_rows, at), key_base, value_base)
    return plan


# ---- the model's RMS norm at one row ------------------------------------------
NORM_SIGNATURE = {'x': '*i64', 'out': '*i64', 'w': '*i64', 'maps': '*i64'}
NORM_LINES = 8         # lines (32 bfloat16 each) a window holds
NORM_CHAINS = 8        # independent sums of squares


def norm_maps(width):
    """The three TensorMaps the norm kernel takes (x, w, out; 256 bytes each, base 0: the kernel writes the
    bases of its launch): [line][64 bytes], a box of NORM_LINES lines."""
    lines = width * 2 // LINE
    return [tensor_map(0, [lines, LINE], [LINE, 1], [NORM_LINES, LINE], 'bytes') for _ in range(3)]


def build_rms_norm(b, width, *, eps=1e-6):
    """The model's RMS norm of one row of `width` bfloat16, one program:

        n = x * rsqrt(mean(x * x) + eps)         binary32, rounded to bfloat16 (the norm returns the model's type)
        out = n * w                              rounded to bfloat16

    Launch arguments (NORM_SIGNATURE): x, out and w [width], bfloat16; maps, `norm_maps(width)` in memory this
    launch may write. out is not x.

    The rows move as whole lines through the transfer engine (NORM_LINES in a window, many in flight), not as
    vector loads, which go one or two at a time through the load unit: a line is 32 elements, two to a lane,
    and the two halves of the lanes are worked as two vectors (the even elements `lane << 16`, the odd ones
    `lane & 0xffff0000`: bfloat16 is the upper half of binary32). x, w and out on 64-byte lines take the
    engine's line path; at any other address the engine walks words, slowly and to the same result.

    The squares are summed lane by lane in NORM_CHAINS interleaved chains, then across the chains and the lanes:
    an order of its own, as every order of this sum is. The row is read twice (its mean, then its elements)."""
    from . import mathlib
    from .ir import VECTOR
    lines = width * 2 // LINE
    if width <= 0 or (width * 2) % LINE or lines % (2 * NORM_LINES):
        raise Diagnostic(f'an RMS norm of {width} elements: whole pairs of {NORM_LINES}-line windows only',
                         source='tnca_cc.gemv')
    b.comment(f'RMS norm of {width} bfloat16, eps {eps!r}')
    args = b.special('arg_base')
    s_x, s_out, s_w, s_maps = (b.sload(args, 8 * i) for i in range(4))
    b.comment('the bases of this launch into the three maps')
    b.sstore(s_maps, s_x, 0)
    b.sstore(s_maps, s_w, 256)
    b.sstore(s_maps, s_out, 512)
    b.fence()
    dx = b.descriptor(s_maps, name='dx')
    dw = b.descriptor(b.sbini('add', s_maps, 256), name='dw')
    do = b.descriptor(b.sbini('add', s_maps, 512), name='do')
    win = [b.window(NORM_LINES, name=f'wn{i}') for i in range(3)]
    bars = [b.barrier(name=f'n{i}') for i in range(3)]
    zero = b.const(0)

    def k(value):
        return b.vmovi(_f32(value), dtype='f32')

    c16, c_high = b.vmovi(16, dtype='i32'), b.vmovi(0xFFFF0000, dtype='i32')

    def halves(reg):
        """The even and the odd elements of a line, as binary32."""
        return b.vbin('shl', reg, c16, dtype='i32'), b.vbin('and', reg, c_high, dtype='i32')

    def load(slot, desc, line):
        token = b.barrier_arm(bars[slot], arrivals=0, ops=1)
        b.dma_load(win[slot], desc, [line, zero], token, dtype='i8')
        return token

    sums = [b._value(VECTOR, 'f32', hint='sum') for _ in range(NORM_CHAINS)]
    for chain in sums:
        b._emit('assign', [], [chain, k(0.0)])
    i = b.const(0)
    with b.loop(i, lines // (2 * NORM_LINES), 'norm_sum'):
        line = b.sbini('mul', i, 2 * NORM_LINES)
        tokens = [load(0, dx, line), load(1, dx, b.sbini('add', line, NORM_LINES))]
        for slot in range(2):
            b.barrier_wait(tokens[slot])
            for c in range(NORM_LINES):
                even, odd = halves(b.window_reg(win[slot], c))
                chain = b.vfma(even, even, sums[c % NORM_CHAINS], dtype='f32')
                b._emit('assign', [], [sums[c % NORM_CHAINS], b.vfma(odd, odd, chain, dtype='f32')])
    level = list(sums)
    while len(level) > 1:
        level = [b.vbin('add', level[j], level[j + 1], dtype='f32') for j in range(0, len(level), 2)]
    mean = b.vbin('mul', b.reduce('add', level[0], dtype='f32', broadcast=True), k(1.0 / width), dtype='f32')
    r = b._value(VECTOR, 'f32', hint='rsqrt')
    b._emit('assign', [], [r, mathlib.rsqrt(b, k, b.vbin('add', mean, k(eps), dtype='f32'))])
    c_low = b.vmovi(0xFFFF, dtype='i32')
    j = b.const(0)
    with b.loop(j, lines // NORM_LINES, 'norm_out'):
        line = b.sbini('mul', j, NORM_LINES)
        tx, tw = load(0, dx, line), load(1, dw, line)
        b.barrier_wait(tx)
        b.barrier_wait(tw)
        for c in range(NORM_LINES):
            packed = []
            for xh, wh in zip(halves(b.window_reg(win[0], c)), halves(b.window_reg(win[1], c))):
                n = b.vcvt('f32', 'bf16', b.vbin('mul', xh, r, dtype='f32'))
                y = b.vbin('mul', b.vcvt('bf16', 'f32', n), wh, dtype='f32')
                packed.append(b.vcvt('f32', 'bf16', y))
            low = b.vbin('and', packed[0], c_low, dtype='i32')
            high = b.vbin('shl', packed[1], c16, dtype='i32')
            b.window_put(win[2], c, b.vbin('or', low, high, dtype='i32'))
        to = b.barrier_arm(bars[2], arrivals=0, ops=1)
        b.dma_store(win[2], do, [line, zero], to, dtype='i8')
        b.barrier_wait(to)
    return width
