"""The fast host path against a register model of rtl/fpga/tnca_multicore_mmio.v.

No board and no simulator: two C-callable functions stand in for xclRegRead and
xclRegWrite and implement the register file's rules (a write completes on the
high half, a doorbell is admitted only for a new sequence, the response
sequence is cleared at launch admission and published at completion, the
payload window advances its address only on success). The same operations are
run through the native path (backends/fastio.c), the Python fast path and the
legacy path, and must leave the same device state and return the same replies.
"""
import ctypes
import os
import sys
import tempfile
import unittest

from tnca.backends import u50
from tnca.backends.multicore_mmio import MulticoreMMIOBackend
from tnca.errors import DeviceLost, TncaError

MAGIC = 0x0002_0000_544E_4341
CODE_BYTES = 1024
MEM_BYTES = 1 << 20


class Model:
    """The register file, at the level the host can observe."""

    def __init__(self):
        self.reg = {}
        self.low = {}
        self.served = 0
        self.rsp = [0, 0, 0, 0]          # seq, status, r0, r1
        self.pending = None               # (seq, polls left, cycles)
        self.window_addr = 0
        self.window_status = 0
        self.code = {}
        self.clock = 1000
        self.launch = [0, 0, 0]           # start, end, sequence
        self.refuse_window = False
        self.launch_polls = 3
        self.writes = []
        self.accesses = 0
        self.hang = False

    def write32(self, offset, value):
        self.accesses += 1
        if offset % 8 == 0:
            self.low[offset] = value
            return
        base = offset - 4
        value = self.low.get(base, 0) | (value << 32)
        self.writes.append((base, value))
        self.reg[base] = value
        if base == 0x70:
            self.window_addr = value
        elif base == 0x88 and value & 2:
            if self.refuse_window or self.window_addr % 8 or self.window_addr >= CODE_BYTES:
                self.window_status = 4
            else:
                if value & 1:
                    self.code[self.window_addr] = self.reg.get(0x78, 0)
                self.window_addr += 8
                self.window_status = 2
        elif base == 0x48 and value & 1 and self.pending is None and self.reg.get(0x00, 0) > self.served:
            seq, op = self.reg[0x00], self.reg.get(0x08, 0)
            self.served = seq
            self.rsp = [seq, 0, 0, 0]
            if op == 6:
                self.rsp[2] = seq
            elif op == 10:
                self.rsp[2:] = [3, 16777216]
            elif op == 11:
                self.rsp[0] = 0
                self.launch = [self.clock, self.launch[1], 0]
                # Cycles depend on the grid, never on how many requests came before.
                self.pending = (seq, self.launch_polls, 4242 + (self.reg.get(0x28, 0) & 0xFFFF))
            elif op not in (1, 2, 4, 18):
                self.rsp[1] = 3

    def value(self, base):
        if base == 0x50 and self.pending is not None and not self.hang:
            seq, left, cycles = self.pending
            if left <= 0:
                self.rsp = [seq, 0, cycles & 0xFFFFFFFF, cycles >> 32]
                self.clock += cycles
                self.launch = [self.launch[0], self.clock, seq]
                self.pending = None
            else:
                self.pending = (seq, left - 1, cycles)
        return {0x48: int(self.pending is not None), 0x50: self.rsp[0], 0x58: self.rsp[1],
                0x60: self.rsp[2], 0x68: self.rsp[3], 0x70: self.window_addr,
                0x90: self.window_status, 0x98: MAGIC, 0xA0: self.served, 0xB8: 2 | 16,
                0xE0: 1, 0xE8: self.launch[0], 0xF0: self.launch[1], 0xF8: self.launch[2]}.get(
                    base, self.reg.get(base, 0))

    def read32(self, offset):
        self.accesses += 1
        if offset % 8 == 0:
            self.latched = self.value(offset)
            return self.latched & 0xFFFFFFFF
        return (self.value(offset - 4) >> 32) & 0xFFFFFFFF


READ = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                        ctypes.POINTER(ctypes.c_uint32))
WRITE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32)


BO_WRITE = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_size_t,
                            ctypes.c_size_t)
BO_SYNC = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_size_t,
                           ctypes.c_size_t)


class Accessor:
    """What XDMALink needs of XRT, on the model."""

    def __init__(self, model, native):
        self.model, self._native, self.hbm = model, native, {}

        def read(_handle, _ip, offset, out):
            out[0] = model.read32(offset)
            return 0

        def write(_handle, _ip, offset, value):
            model.write32(offset, value)
            return 0

        staged = {}

        def write_bo(_handle, _bo, source, size, seek):
            staged[seek] = ctypes.string_at(source, size)
            return 0

        def sync_bo(_handle, _bo, _direction, size, offset):
            self.hbm[offset] = staged.pop(offset)[:size]
            return 0

        class XRT:
            xclRegRead, xclRegWrite = READ(read), WRITE(write)
            xclWriteBO, xclSyncBO = BO_WRITE(write_bo), BO_SYNC(sync_bo)
        self._xrt = XRT
        self._bo = 0

    def fastio(self):
        if not self._native:
            return None
        from tnca.backends import fastio
        return fastio.open(self._xrt, None, 0)

    def _read32(self, offset):
        return self.model.read32(offset)

    def read(self, offset):
        return self.model.read32(offset) | (self.model.read32(offset + 4) << 32)

    def write(self, offset, value):
        self.model.write32(offset, value & 0xFFFFFFFF)
        self.model.write32(offset + 4, value >> 32)

    def bo_write(self, offset, data):
        self.hbm[offset] = bytes(data)


def backend(mode, native=True):
    os.environ['TNCA_HOST_PATH'] = mode
    model = Model()
    link = u50.XDMALink(accessor=Accessor(model, native), words=(CODE_BYTES + MEM_BYTES) // 8)
    link.open()
    dev = MulticoreMMIOBackend(link, host_timeout=2.0, hbm_dma=True)
    dev.opened = True
    dev.local_limit, dev.memory_bytes = CODE_BYTES, CODE_BYTES + MEM_BYTES
    dev._ownership_cap = True
    return dev, model


def exercise(dev, model):
    words = [11, 22, 33, 44, 55]
    data = lambda values: b''.join(v.to_bytes(8, 'little') for v in values)
    out = []
    out.append(dev.upload(32, data(words)).ok)
    out.append(dev.upload(32, data(words)).ok)                 # all unchanged
    out.append(dev.upload(32, data([11, 99, 33, 88, 55])).ok)  # two separate runs
    out.append((dev.code_words_written, dev.code_words_skipped))
    ping = dev.request(6)
    out.append((ping.ok, ping.r0 == ping.seq))
    out.append(dev.upload(CODE_BYTES + 256, b'\x07' * 256).ok)  # DMA argument block
    reply = dev.launch_grid(64, CODE_BYTES + 256, (1, 1, 1), arg_stride=256)
    out.append((reply.ok, reply.r0, reply.r1, reply.device_timing['sequence'] == reply.seq,
                reply.device_timing['end'] - reply.device_timing['start']))
    second = dev.launch_grid(64, CODE_BYTES + 256, (2, 1, 1), arg_stride=256)
    out.append((second.ok, second.r0, second.seq - reply.seq))
    out.append(dev.quiesce().ok)
    return out, dict(model.code)


class FastHostPath(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in ('TNCA_HOST_PATH', 'TNCA_FASTIO_DIR', 'TNCA_NATIVE_IO')}
        self._dir = tempfile.TemporaryDirectory()
        os.environ['TNCA_FASTIO_DIR'] = self._dir.name
        os.environ.pop('TNCA_NATIVE_IO', None)

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._dir.cleanup()

    def test_three_paths_agree(self):
        results = {}
        for name, mode, native in (('legacy', 'legacy', False), ('python', 'fast', False),
                                   ('native', 'fast', True)):
            dev, model = backend(mode, native)
            if name == 'native':
                self.assertIsNotNone(dev._native_io(), 'the native path did not build')
            results[name] = (exercise(dev, model), dict(dev.link._accessor.hbm), model.accesses)
        legacy, python, native = (results[k] for k in ('legacy', 'python', 'native'))
        self.assertEqual(legacy[0], python[0])
        self.assertEqual(legacy[0], native[0])
        self.assertEqual(legacy[1], native[1])
        self.assertEqual(legacy[0][1], {32: 11, 40: 99, 48: 33, 56: 88, 64: 55})
        # Fewer bus accesses, not more: the fast paths drop work, they add none.
        self.assertLess(python[2], legacy[2])
        self.assertLess(native[2], legacy[2])

    def test_a_launch_list_is_the_same_requests_from_one_call(self):
        """backends/fastio.c tnca_run_list against the per-launch path: code written into the store, an
        argument block rewritten before its launch, a second launch on a resident block, two passes."""
        from tnca.backends import fastio
        outcomes = {}
        for label, native in (('python', False), ('native', True)):
            dev, model = backend('fast', native=native)
            if native and dev._native_io() is None:
                self.skipTest('no C compiler for the native path')
            words = [0x1111, 0x2222, 0x3333]
            code = b''.join(w.to_bytes(8, 'little') for w in words)
            block = bytes(range(256))
            first = dict(pc=64, arg_base=CODE_BYTES + 512, grid=(1, 1, 1), arg_stride=256)
            second = dict(pc=64, arg_base=CODE_BYTES + 1024, grid=(2, 1, 1), arg_stride=256)
            self.assertTrue(dev.upload(CODE_BYTES + 1024, b'\x05' * 256).ok)
            entries = [
                dict(kind='code', name='k', addr=64, data=code, words=words),
                dict(kind='launch', name='k', launch=first, args=dev.grid_request(**first), block=block,
                     upload_addr=CODE_BYTES + 512, pieces=dev.dma_pieces(CODE_BYTES + 512, block),
                     handoff=(CODE_BYTES + 512, len(block))),
                dict(kind='launch', name='k', launch=second, args=dev.grid_request(**second)),
            ]
            requests_before = dev.seq
            results, failed = dev.launch_list(entries, 2, native_list=fastio.NativeList(entries) if native else None)
            self.assertFalse(failed)
            self.assertEqual(len(results), 6)
            outcomes[label] = ([(r['status'], r['cycles']) for r in results], dev.seq - requests_before,
                               dict(model.code), dict(dev.link._accessor.hbm),
                               [r.get('end', 0) - r.get('start', 0) for r in results])
            self.assertTrue(dev.quiesce().ok)
            self.assertTrue(dev.request(6).ok)               # the descriptor registers are still coherent
        self.assertEqual(outcomes['python'], outcomes['native'])
        cycles = [c for _status, c in outcomes['native'][0]]
        self.assertEqual(cycles, [0, 4243, 4244, 0, 4243, 4244])

    def test_fast_path_skips_only_the_no_op_requests(self):
        dev, model = backend('fast', True)
        before = dev.seq
        dev.upload(CODE_BYTES + 512, b'\x01' * 64)      # handoff, no acknowledgement request
        self.assertEqual(dev.seq - before, 1)
        dev.quiesce()                                  # one register read, no request
        self.assertEqual(dev.seq - before, 1)
        dev.upload(64, (5).to_bytes(8, 'little'))       # a window payload keeps its request
        self.assertEqual(dev.seq - before, 2)

    def test_refused_word_is_not_shadowed(self):
        for native in (False, True):
            dev, model = backend('fast', native)
            dev.upload(32, (1).to_bytes(8, 'little') + (2).to_bytes(8, 'little'))
            model.refuse_window = True
            with self.assertRaises(DeviceLost):
                dev.upload(48, (3).to_bytes(8, 'little'))
            self.assertNotIn(48, dev._code_window_shadow)
            model.refuse_window = False
            dev.upload(48, (3).to_bytes(8, 'little'))
            self.assertEqual((model.code[48], dev._code_window_shadow[48]), (3, 3))

    def test_a_launch_that_never_ends_is_a_host_timeout(self):
        for native in (False, True):
            dev, model = backend('fast', native)
            dev.host_timeout = 0.2
            model.hang = True
            with self.assertRaises(TncaError) as caught:
                dev.launch_grid(64, CODE_BYTES + 256, (1, 1, 1), arg_stride=256)
            self.assertEqual(caught.exception.code, 'WAIT_TIMEOUT')

    def test_descriptor_registers_are_sent_once(self):
        dev, model = backend('fast', True)
        dev.link._request_register_shadow = {}
        dev.launch_grid(64, CODE_BYTES + 256, (1, 1, 1), arg_stride=256)
        model.writes.clear()
        dev.launch_grid(64, CODE_BYTES + 256, (1, 1, 1), arg_stride=256)
        self.assertEqual([offset for offset, _ in model.writes], [0x00, 0x48])


if __name__ == '__main__':
    unittest.main(argv=sys.argv[:1])
