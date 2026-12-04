"""Build and call fastio.c: the board's hot register sequences in one foreign call.

Optional by construction. If the host has no C compiler, or the build fails,
`open()` returns None and the caller keeps the Python path, which does the
same thing more slowly. ctypes releases the interpreter lock for the length of
each call, so a launch waits on the device without holding up the thread that
is preparing the next one.

    TNCA_NATIVE_IO=0     never use it
    TNCA_FASTIO_DIR=...  where the shared object is built (default ~/.cache/tnca/fastio)
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

OK, BUS, TIMEOUT, UNSTABLE, AHEAD, NOT_ACKNOWLEDGED = 0, -1, -2, -3, -4, -5
FLAG_AXI_STATUS, FLAG_TIMESTAMPS = 1, 2


class _IO(ctypes.Structure):
    _fields_ = [('handle', ctypes.c_void_p), ('ip', ctypes.c_uint32),
                ('rd', ctypes.c_void_p), ('wr', ctypes.c_void_p)]


class NativeReply(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in
                ('seq', 'status', 'r0', 'r1', 'axi_stat', 'ts_start', 'ts_end', 'ts_seq',
                 'polls', 'sleeps')] + [('wait_seconds', ctypes.c_double)]


class Entry(ctypes.Structure):
    """One entry of a launch list (fastio.c tnca_entry)."""
    _fields_ = [('kind', ctypes.c_uint32), ('flags', ctypes.c_uint32), ('a', ctypes.c_uint64 * 6),
                ('handoff_addr', ctypes.c_uint64), ('handoff_bytes', ctypes.c_uint64),
                ('piece_first', ctypes.c_uint32), ('piece_count', ctypes.c_uint32)]


class EntryResult(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ('status', 'r0', 'r1', 'axi_stat', 'ts_start', 'ts_end')] + \
               [('wait_seconds', ctypes.c_double), ('seconds', ctypes.c_double)]


ENTRY_LAUNCH, ENTRY_CODE, ENTRY_WRITE_BLOCK = 0, 1, 1


class NativeList:
    """A launch list in the form tnca_run_list takes, built once and reused.

    `entries` is a list of dicts: {'kind': 'launch', 'args': six integers, 'pieces': [(physical offset, bytes)]
    or None, 'handoff': (address, bytes)} and {'kind': 'code', 'addr': address, 'words': integers}."""

    def __init__(self, entries):
        self.count = len(entries)
        self.entries = (Entry * max(self.count, 1))()
        offsets, sizes, starts, data, code = [], [], [], bytearray(), []
        for index, item in enumerate(entries):
            entry = self.entries[index]
            if item['kind'] == 'code':
                entry.kind = ENTRY_CODE
                entry.a[0], entry.a[1], entry.a[2] = item['addr'], len(code), len(item['words'])
                code.extend(item['words'])
                continue
            entry.kind = ENTRY_LAUNCH
            for position, value in enumerate(item['args']):
                entry.a[position] = value
            pieces = item.get('pieces')
            if pieces:
                entry.flags = ENTRY_WRITE_BLOCK
                entry.handoff_addr, entry.handoff_bytes = item['handoff']
                entry.piece_first, entry.piece_count = len(offsets), len(pieces)
                for offset, payload in pieces:
                    offsets.append(offset)
                    sizes.append(len(payload))
                    starts.append(len(data))
                    data += payload
        self.pieces = len(offsets)
        self.offsets = (ctypes.c_uint64 * max(len(offsets), 1))(*offsets)
        self.sizes = (ctypes.c_uint64 * max(len(sizes), 1))(*sizes)
        self.starts = (ctypes.c_uint64 * max(len(starts), 1))(*starts)
        self.data = (ctypes.c_uint8 * max(len(data), 1)).from_buffer_copy(bytes(data) or b'\0')
        self.code = (ctypes.c_uint64 * max(len(code), 1))(*code)


def _library():
    source = Path(__file__).with_name('fastio.c')
    text = source.read_bytes()
    base = Path(os.environ.get('TNCA_FASTIO_DIR') or Path.home() / '.cache/tnca/fastio').expanduser()
    target = base / f'tnca_fastio_{hashlib.sha256(text).hexdigest()[:16]}.so'
    if not target.exists():
        compiler = shutil.which('cc') or shutil.which('gcc')
        if compiler is None:
            raise OSError('no C compiler on PATH')
        base.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f'{target.name}.{os.getpid()}.tmp')
        subprocess.run([compiler, '-O2', '-shared', '-fPIC', '-o', str(partial), str(source)],
                       check=True, capture_output=True)
        os.replace(partial, target)
    lib = ctypes.CDLL(str(target))
    lib.tnca_window_write.restype = ctypes.c_int64
    lib.tnca_window_write.argtypes = [ctypes.POINTER(_IO), ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64),
                                      ctypes.c_uint64, ctypes.c_double, ctypes.c_double,
                                      ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int)]
    lib.tnca_request.restype = ctypes.c_int
    lib.tnca_request.argtypes = [ctypes.POINTER(_IO), ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32),
                                 ctypes.POINTER(ctypes.c_uint64), ctypes.c_int, ctypes.c_double,
                                 ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.POINTER(NativeReply)]
    lib.tnca_bo_write.restype = ctypes.c_int
    lib.tnca_bo_write.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint,
                                  ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                                  ctypes.c_int, ctypes.c_char_p]
    lib.tnca_run_list.restype = ctypes.c_int
    lib.tnca_run_list.argtypes = [ctypes.POINTER(_IO), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint,
                                  ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.POINTER(Entry),
                                  ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
                                  ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                                  ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint64),
                                  ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
                                  ctypes.POINTER(EntryResult), ctypes.POINTER(ctypes.c_int64)]
    lib.tnca_read_cost.restype = ctypes.c_double
    lib.tnca_read_cost.argtypes = [ctypes.POINTER(_IO), ctypes.c_uint32, ctypes.c_uint64]
    return lib


class FastIO:
    def __init__(self, lib, xrt, handle, ip):
        self._lib = lib
        self._xrt = xrt  # keeps the XRT library, and so the two entry points, alive
        self._io = _IO(handle, ip, ctypes.cast(xrt.xclRegRead, ctypes.c_void_p),
                       ctypes.cast(xrt.xclRegWrite, ctypes.c_void_p))

    def window_write(self, addr, words, spin, timeout):
        """(accepted words, last window status, return code)."""
        count = len(words)
        buffer = (ctypes.c_uint64 * count)(*words)
        status, rc = ctypes.c_uint32(0), ctypes.c_int(0)
        accepted = self._lib.tnca_window_write(ctypes.byref(self._io), addr, buffer, count, spin, timeout,
                                               ctypes.byref(status), ctypes.byref(rc))
        return int(accepted), status.value, rc.value

    def request(self, seq, registers, spin, max_pause, timeout, flags):
        """(return code, NativeReply). `registers` is [(offset, 64-bit value)]."""
        count = len(registers)
        offsets = (ctypes.c_uint32 * max(count, 1))(*[offset for offset, _ in registers])
        values = (ctypes.c_uint64 * max(count, 1))(*[value for _, value in registers])
        reply = NativeReply()
        rc = self._lib.tnca_request(ctypes.byref(self._io), seq, offsets, values, count, spin, max_pause,
                                    timeout, flags, ctypes.byref(reply))
        return rc, reply

    def bo_write(self, bo, pieces):
        """Stage and DMA [(physical offset, bytes)] in one call. Returns 0, or
        the 1-based index of the failing piece (negative: the DMA failed)."""
        count = len(pieces)
        offsets = (ctypes.c_uint64 * count)(*[offset for offset, _ in pieces])
        sizes = (ctypes.c_uint64 * count)(*[len(data) for _, data in pieces])
        return self._lib.tnca_bo_write(ctypes.cast(self._xrt.xclWriteBO, ctypes.c_void_p),
                                       ctypes.cast(self._xrt.xclSyncBO, ctypes.c_void_p),
                                       self._io.handle, bo, offsets, sizes, count,
                                       b''.join(data for _, data in pieces))

    def run_list(self, bo, seq, deadline, native_list, repeat, spin, max_pause, timeout, flags):
        """A NativeList, `repeat` times, in one call. Returns (return code, entries attempted, results, the
        last sequence number used). Return code 1: the device refused or faulted the last entry attempted."""
        results = (EntryResult * max(native_list.count * repeat, 1))()
        last, done = ctypes.c_uint64(seq), ctypes.c_int64(0)
        write = getattr(self._xrt, 'xclWriteBO', None)
        sync = getattr(self._xrt, 'xclSyncBO', None)
        rc = self._lib.tnca_run_list(
            ctypes.byref(self._io), ctypes.cast(write, ctypes.c_void_p) if write is not None else None,
            ctypes.cast(sync, ctypes.c_void_p) if sync is not None else None, bo or 0, ctypes.byref(last),
            deadline, native_list.entries, native_list.count, repeat, native_list.offsets, native_list.sizes,
            native_list.starts, native_list.data, native_list.code, spin, max_pause, timeout, flags, results,
            ctypes.byref(done))
        return rc, done.value, results, last.value

    def read_cost(self, offset, count=2000):
        """Seconds per 32-bit register read, measured."""
        seconds = self._lib.tnca_read_cost(ctypes.byref(self._io), offset, count)
        return None if seconds < 0 else seconds / count


def open(xrt, handle, ip):
    """A FastIO for an open XRT context, or None with the reason in `open.reason`."""
    open.reason = None
    if os.environ.get('TNCA_NATIVE_IO', '1') == '0':
        open.reason = 'TNCA_NATIVE_IO=0'
        return None
    try:
        return FastIO(_library(), xrt, handle, ip)
    except (OSError, subprocess.CalledProcessError, AttributeError) as error:
        detail = getattr(error, 'stderr', b'') or b''
        open.reason = f'{type(error).__name__}: {error} {detail.decode(errors="replace")[-300:]}'.strip()
        return None


open.reason = None
