"""Opt-in v2 register binding; no legacy image or simulator substitution."""
import operator
import os

import time

from .. import backend as _backend
from .. import hostpath as _hostpath
from ..errors import ArgumentError, DeviceLost, DependencyFailed, TncaError
from ..transport import Reply, ST_OK, WORD, serialized_io
from ..hbm_layout import (StripedHBMLayout, STRIPED_CAP, STRIPED_REGISTER,
                          STRIPED_BYTES, signature_pc_bits)
from .u50 import U50Backend, XDMALink, IP_NAME, DEFAULT_WORDS, R_DOORBELL, _xclbin_bank

OP_CACHE_HANDOFF = 18
CACHE_HANDOFF_CAP = 16
MEMORY_CONTROLS_CAP = 32


class MulticoreMMIOBackend(U50Backend):
    identity_magic = 0x0002_0000_544E_4341
    opcode_mask = 0xFF
    name = 'fpga-u280-multicore'
    # tnca_multicore_mmio advances window_addr by 8 only on a successful
    # response; U50Backend verifies each response before sending the next.
    sequential_payload_window = True
    # The v2 code RAM has no device write port. Keep only words confirmed
    # through this exclusive host context; unchanged reload words need no MMIO.
    code_payload_shadow = True
    # Upload and physical launch both hold U50Backend's transport lock.
    serialized_code_uploads = True

    def __init__(self, link, *, core_count=3, memory_ports=3,
                 hbm_dma=False, active_memory_ports=None, outstanding=None, **kwargs):
        self.core_count = operator.index(core_count)
        self.memory_ports = operator.index(memory_ports)
        if not (1 <= self.memory_ports <= min(3, self.core_count) and self.core_count <= 16):
            raise ArgumentError('MMIO v2 needs 1..3 outlets and 1..16 cores, with ports <= cores')
        self._requested_ports = (active_memory_ports if active_memory_ports is not None
                                 else os.environ.get('TNCA_RTL_MEM_PORTS'))
        self._requested_outstanding = (outstanding if outstanding is not None
                                      else os.environ.get('TNCA_RTL_OUTSTANDING'))
        self._memory_config = None
        kwargs['image_profile'] = kwargs.get('image_profile') or 'core-vrf-sync-v5'
        kwargs.setdefault('device_clock', True)
        super().__init__(link, hbm_dma=hbm_dma, **kwargs)

    def _chunk_lanes(self):
        from ..adapters.r1 import target_for
        from ..device import base_profile
        target, _ = target_for(base_profile(self.image_profile))
        return min(4, int(target.num_rctx))

    def _open_window(self, stat):
        striped = bool(stat & STRIPED_CAP)
        if striped:
            try:
                signature_pc_bits(self.link.read_reg(STRIPED_REGISTER))
            except ValueError:
                raise DeviceLost('striped HBM image has an invalid layout signature') from None
        self._ownership_cap = bool(stat & CACHE_HANDOFF_CAP)
        if self.hbm_dma and not self._ownership_cap:
            raise ArgumentError('multicore DMA requires the image ownership-handoff capability')
        result = super()._open_window(stat)
        if striped:
            try:
                StripedHBMLayout(self.axi_window['base'], self.axi_window['size'])
            except ValueError as error:
                raise DependencyFailed(str(error)) from error
            if self.hbm_dma and not isinstance(getattr(self.link, 'hbm_layout', None), StripedHBMLayout):
                raise DependencyFailed('striped HBM DMA requires a layout-aware link')
            self.axi_window['layout'] = StripedHBMLayout.name
        return result

    @serialized_io
    def upload(self, addr, data):
        """A DMA upload without the acknowledgement request.

        On this binding opcode 1 moves nothing: the payload is already in
        memory when it is rung, and rtl/fpga/tnca_multicore_mmio.v answers
        with a range check alone (`range_ok`). When every word of the payload
        went by DMA the same check is made here, on the same two bounds, and
        the ten register writes and the wait are not spent on it. A payload
        with words in the register window keeps the request.
        """
        if not self._fast:
            return super().upload(addr, data)
        _backend.check_transfer(addr, len(data), what='upload')
        data = memoryview(data).cast('B')
        if len(data) % WORD:
            data = memoryview(bytes(data) + b'\x00' * (-len(data) % WORD))
        n = len(data) // WORD
        self._put_payload_bytes(addr, data)
        if self._dma_split(addr, n) or self.local_limit is None:
            return self.request(1, addr, n)
        # range_ok: aligned, not empty, inside MEM_BASE + axi_size.
        end_words = self.memory_bytes // WORD
        if addr % WORD or not n or n > end_words or addr // WORD > end_words - n:
            return Reply(self.seq, 3, 0, 0)
        _hostpath.count('upload.ack_skipped')
        return Reply(self.seq, ST_OK, 0, 0)

    def quiesce(self):
        """Idle, read from the device instead of asked of it.

        Opcode 4 does nothing on this binding either; what it proves is its
        own admission, which requires the fully drained idle state. Register
        0x48 reads back exactly the negation of that admission condition, so
        one read gives the same proof. While it reads busy the host keeps
        looking; a doorbell rung then would have been dropped unanswered.
        """
        if not self._fast:
            return super().quiesce()
        with self._io_lock:
            started = time.perf_counter()
            deadline = started + self.host_timeout
            spin_until = started + self.poll_spin
            while self.link.read32(R_DOORBELL) & 1:
                moment = time.perf_counter()
                if moment < spin_until:
                    continue
                if moment > deadline:
                    raise TncaError(f'the device stayed busy for {self.host_timeout}s after a launch',
                                    code='WAIT_TIMEOUT',
                                    remedy='this is a HOST wait; it is not a verdict on the task')
                time.sleep(50e-6)
            return Reply(self.seq, ST_OK, 0, 0)

    def _handoff(self, addr, nbytes):
        if not nbytes:
            return
        reply = self.request(OP_CACHE_HANDOFF, addr, nbytes)
        stat = self.axi_status()
        if not reply.ok or (stat and (stat['error'] or stat['stray'])):
            raise DeviceLost('DMA ownership handoff failed; no host transfer was performed',
                             detail={'status': reply.status, 'axi': stat})

    def _put_payload(self, addr, words):
        self._check_window(addr, len(words), 'upload')
        register_words = self._dma_split(addr, len(words))
        if register_words < len(words):
            self._handoff(addr + register_words * 8, (len(words)-register_words)*8)
        return super()._put_payload(addr, words)

    def _put_payload_bytes(self, addr, data):
        nwords = len(data) // 8
        self._check_window(addr, nwords, 'upload')
        register_words = self._dma_split(addr, nwords)
        if register_words < nwords:
            self._handoff(addr + register_words * 8, (nwords - register_words) * 8)
        return super()._put_payload_bytes(addr, data)

    def _get_payload(self, addr, nwords):
        self._check_window(addr, nwords, 'download')
        register_words = self._dma_split(addr, nwords)
        if register_words < nwords:
            self._handoff(addr + register_words * 8, (nwords-register_words)*8)
        return super()._get_payload(addr, nwords)

    def start(self):
        self._memory_config = None
        try:
            super().start()
            if self.hbm_dma and not getattr(self, '_ownership_cap', False):
                raise ArgumentError('multicore DMA requires an ownership-capable HBM image')
            capability = self.physical_grid_capability()
            if capability is None or capability[0] != self.core_count:
                raise DeviceLost('v2 register image has a different physical core count')
            # One physical chunk lane per Role Context, up to four: four on the
            # four-context profiles, two on core-vrf-sync-v5-x8-g2 (R41 G2).
            if self.physical_chunk_capability() != self._chunk_lanes():
                raise DeviceLost(f'v2 register image has no {self._chunk_lanes()}-lane physical '
                                 f'chunk contract (profile {self.image_profile})')
            if self.memory_port_capability() != self.memory_ports:
                raise DeviceLost('v2 register image has a different memory outlet contract')
            config = self.memory_configuration()
            if config is None:
                if self._requested_ports is not None or self._requested_outstanding is not None:
                    raise ArgumentError('this image has no runtime memory controls')
            else:
                self.configure_memory(
                    active_ports=config['physical_ports'] if self._requested_ports is None else self._requested_ports,
                    outstanding=config['maximum_outstanding'] if self._requested_outstanding is None else self._requested_outstanding)
            return self
        except BaseException:
            self.stop()
            raise

    def capabilities(self):
        out = super().capabilities()
        out.update(physical_grid=True, tmu_locality=True, tmu_ranges=8, memory_ports=self.memory_ports,
                   memory_bytes=self.memory_bytes, memory_configuration=(dict(self._memory_config) if self._memory_config is not None else None),
                   completion_counters='global-makespan-u64', fault_detail=False,
                   reaches='rtl/fpga/tnca_multicore_fpga.v',
                   protocol='r2_transport_v1 + r40 physical-grid extension, MMIO v2',
                   coherent_host_window=True, hbm_dma=self.hbm_dma and getattr(self, '_ownership_cap', False),
                   cache_ownership_handoff=getattr(self, '_ownership_cap', False))
        return out

    def memory_configuration(self):
        """Read actual image capability and quiescent-control state; legacy=None."""
        with self._io_lock:
            # Probe the legacy status flag first: old eight-bit register
            # maps may alias extended addresses onto command arguments.
            if not self.link.read_reg(0xb8) & MEMORY_CONTROLS_CAP:
                return None
            cap = self.link.read_reg(0x118)
            if cap >> 32 != 0x5234304D:
                raise DeviceLost('advertised memory-control capability has an invalid signature')
            ports, maximum = (cap >> 8) & 0xff, cap & 0xff
            if cap & 0xffff0000 != 0x00010000 or ports != self.memory_ports or not maximum:
                raise DeviceLost('invalid runtime memory-control capability')
            value = self.link.read_reg(0x110)
            active, limit = (value >> 8) & 0xff, value & 0xff
            if value >> 16 or active not in (1, ports) or not 1 <= limit <= maximum:
                raise DeviceLost('invalid runtime memory-control readback')
            return dict(version=1, physical_ports=ports, maximum_outstanding=maximum,
                        active_ports=active, outstanding=limit)

    def configure_memory(self, *, active_ports, outstanding):
        """Change routing/admission only after hardware confirms complete drain."""
        with self._io_lock:
            config = self.memory_configuration()
            if config is None:
                raise ArgumentError('this image has no runtime memory controls')
            def integer(value):
                try:
                    if isinstance(value, str):
                        return int(value, 10)
                    if isinstance(value, bool):
                        raise TypeError('boolean is not a memory-control count')
                    return operator.index(value)
                except (TypeError, ValueError) as exc:
                    raise ArgumentError('memory-control counts must be integers') from exc
            ports, limit = integer(active_ports), integer(outstanding)
            if ports not in (1, config['physical_ports']) or not 1 <= limit <= config['maximum_outstanding']:
                raise ArgumentError('unsupported runtime memory-control counts')
            if self.link.read_reg(0x48):
                raise ArgumentError('memory controls require an idle, drained device')
            self.link.write_reg(0x110, (ports << 8) | limit)
            actual = self.memory_configuration()
            if actual is None or (actual['active_ports'], actual['outstanding']) != (ports, limit):
                raise DeviceLost('hardware refused the memory-control change')
            self._memory_config = actual
            return dict(actual)

    def axi_counters(self):
        """Legacy C0..D8 registers do not exist in the v2 binding.

        Use memory_port_metrics() for actual per-outlet line counts. Reading
        the legacy addresses would return the register mux's default zeros.
        Read latency and AXI beat counts are unavailable through this ABI.
        """
        return None

    def grid_request(self, pc, arg_base, grid, **kwargs):
        # the transport's own check and encoding, past this class's launch wrapper
        return super().launch_grid(pc, arg_base, grid, arguments_only=True, **kwargs)

    def dma_pieces(self, addr, data):
        """The (physical offset, bytes) pieces `upload` moves by DMA for an argument block at `addr`, or None
        when part of it would go through the register window (then the list keeps the Python upload)."""
        nwords = len(data) // WORD
        if not self.hbm_dma or self.local_limit is None or len(data) % WORD or self._dma_split(addr, nwords):
            return None
        self._check_window(addr, nwords, 'upload')
        base = addr - self.local_limit
        layout = getattr(self.link, 'hbm_layout', None)
        if layout is None:
            return [(base, bytes(data))]
        view = memoryview(data).cast('B')
        return [(physical, b''.join(view[start:start + size] for start, size in pieces))
                for physical, _, pieces in layout.groups(base, len(data))]

    def launch_list(self, entries, repeat=1, *, native_list=None):
        """A prepared list of launches, `repeat` times, each entry checked before the next (runtime.Plan).

        An entry is {'kind': 'launch', 'launch': launch_grid's arguments, 'args': the request's six, and for
        a block that is rewritten before every launch 'block' and 'upload_addr'} or {'kind': 'code', 'addr',
        'data', 'words'}. With the native path and a `native_list` (fastio.NativeList of the same entries) the
        whole list is one foreign call; otherwise the same requests are made from here, one entry at a time.

        Returns (results, failed): one dict per entry attempted, in order, and whether the last one was
        refused or faulted by the device."""
        with self._io_lock:
            native = self._native_io()
            count = len(entries)
            if native is not None and native_list is not None:
                flags = 1
                if self.device_clock:
                    if self._timestamp_version is None:
                        self._timestamp_version = self.link.read_reg(0xE0)
                    if self._timestamp_version == 1:
                        flags |= 2
                started = _hostpath.now()
                rc, done, raw, last = native.run_list(
                    getattr(getattr(self.link, '_accessor', None), '_bo', None), self.seq, self.deadline_cycles,
                    native_list, repeat, self.poll_spin, self.poll_max, self.host_timeout, flags)
                _hostpath.add('list.native', _hostpath.now() - started, done)
                self.seq = last
                shadow = getattr(self.link, '_request_register_shadow', None)
                if shadow is not None:
                    shadow.clear()               # the foreign call wrote the descriptor registers itself
                if self.code_payload_shadow and self.local_limit is not None:
                    for entry in entries[:done if done < count else count]:
                        if entry['kind'] == 'code':
                            for index, word in enumerate(entry['words']):
                                if entry['addr'] + index * WORD < self.local_limit:
                                    self._code_window_shadow[entry['addr'] + index * WORD] = word
                if rc < 0:
                    if rc == -2:
                        raise TncaError(f'no answer inside a launch list after {self.host_timeout}s',
                                        code='WAIT_TIMEOUT', remedy='this is a HOST wait; it is not a verdict')
                    raise DeviceLost('the native launch list lost the device',
                                     detail=dict(self._gone_detail(), rc=rc, done=done))
                results = []
                for index in range(done):
                    r = raw[index]
                    results.append(dict(status=int(r.status), cycles=int(r.r0 & 0xFFFFFFFF) | (int(r.r1 & 0xFFFFFFFF) << 32),
                                        axi_stat=int(r.axi_stat), start=int(r.ts_start), end=int(r.ts_end),
                                        wait_seconds=r.wait_seconds, seconds=r.seconds))
                if rc == 1 and results and results[-1]['axi_stat'] & 0x5:
                    raise DeviceLost('physical AXI fault requires platform recovery',
                                     detail=dict(error=bool(results[-1]['axi_stat'] & 1),
                                                 stray=bool(results[-1]['axi_stat'] & 4)))
                return results, rc == 1
            results = []
            for _ in range(repeat):
                for entry in entries:
                    began = _hostpath.now()
                    if entry['kind'] == 'code':
                        reply = self.upload(entry['addr'], entry['data'])
                        results.append(dict(status=reply.status, cycles=0, seconds=_hostpath.now() - began))
                        if not reply.ok:
                            return results, True
                        continue
                    if entry.get('block') is not None:
                        reply = self.upload(entry['upload_addr'], entry['block'])
                        if not reply.ok:
                            results.append(dict(status=reply.status, cycles=0, seconds=_hostpath.now() - began))
                            return results, True
                    reply = self.launch_grid(**entry['launch'])
                    timing = getattr(reply, 'device_timing', None) or {}
                    results.append(dict(status=reply.status,
                                        cycles=(reply.r0 & 0xFFFFFFFF) | ((reply.r1 & 0xFFFFFFFF) << 32),
                                        start=timing.get('start', 0), end=timing.get('end', 0),
                                        seconds=_hostpath.now() - began))
                    if not reply.ok:
                        return results, True
                    self.quiesce()
            return results, False

    def launch_grid(self, *args, **kwargs):
        with self._io_lock:
            wanted = 0
            if self._native_io() is not None:
                # Ask the request itself for what is read after every launch.
                wanted = 1
                if self.device_clock:
                    if self._timestamp_version is None:
                        self._timestamp_version = self.link.read_reg(0xE0)
                    if self._timestamp_version == 1:
                        wanted |= 2
                self._request_flags = wanted
            try:
                reply = super().launch_grid(*args, **kwargs)
            finally:
                self._request_flags = 0
            raw = getattr(reply, 'native', None)
            if raw is not None and wanted and getattr(reply, 'native_flags', 0) == wanted:
                if raw.axi_stat & 0x5:
                    raise DeviceLost('physical AXI fault requires platform recovery',
                                     detail=dict(error=bool(raw.axi_stat & 1), stray=bool(raw.axi_stat & 4)))
                if reply.ok and self.device_clock:
                    if wanted & 2:
                        if raw.ts_seq != reply.seq or raw.ts_seq == 0:
                            raise _backend.BackendError(
                                'launch timestamps do not belong to the requested sequence')
                        reply.device_timing = dict(start=raw.ts_start, end=raw.ts_end, sequence=raw.ts_seq,
                                                   epoch=self.epoch, clock='mmio-device-clock/1')
                    else:
                        reply.device_timing = self.launch_timestamps(reply.seq)
                return reply
            started = _hostpath.now()
            stat = self.axi_status()
            if stat and (stat['error'] or stat['stray']):
                raise DeviceLost('physical AXI fault requires platform recovery', detail=stat)
            if reply.ok and self.device_clock:
                reply.device_timing = self.launch_timestamps(reply.seq)
            _hostpath.add('launch.post_reads', _hostpath.now() - started)
            return reply


class MulticoreXDMALink(XDMALink):
    """The platform's three argument aliases require one reachable BO group."""
    def hbm_open(self, nbytes):
        if self._accessor is None or not hasattr(self._accessor, 'bo_open'):
            return None
        self.hbm_layout = None
        banks = [_xclbin_bank(self.xclbin, self.ip_name, arg_index=i) for i in range(3)]
        if any(not bank['used'] for bank in banks) or len({bank['index'] for bank in banks}) != 1:
            raise DependencyFailed('multicore AXI masters must share the same XRT allocation group',
                                   detail={'banks': banks})
        striped = bool(self.read_reg(0xb8) & STRIPED_CAP)
        self._striped_required = striped
        if not striped:
            return super().hbm_open(nbytes)
        # The image says which channel size its stripes were built for; the
        # card's connected group must be exactly 32 such channels, and the
        # window the caller asks for at least the layout's 8 GiB. The BO is
        # the whole group (16 GiB on a U55C), the window stays 8 GiB.
        try:
            layout_class = StripedHBMLayout.for_pc_bits(signature_pc_bits(self.read_reg(STRIPED_REGISTER)))
        except ValueError:
            raise DeviceLost('invalid striped HBM layout signature') from None
        pc_bits, extent = layout_class.PC_BITS, layout_class.extent()
        requested = operator.index(nbytes)
        if requested < STRIPED_BYTES or banks[0]['size'] != extent:
            raise ArgumentError('striped HBM requires an exposed 8 GiB window on 32 channels of '
                                f'{1 << (pc_bits - 20)} MiB',
                                detail={'requested_bytes': requested, 'group_bytes': banks[0]['size'],
                                        'layout_bytes': extent, 'pc_bits': pc_bits})
        base, allocated = super().hbm_open(extent)
        self.hbm_allocation.update(requested_bytes=requested, exposed_bytes=STRIPED_BYTES,
                                   allocated_bytes=allocated, pc_bits=pc_bits)
        banks = self.hbm_allocation.get('physical_banks', [])
        expected = [(pc, pc << pc_bits, 1 << pc_bits) for pc in range(32)]
        actual = [(b.get('pc'), b.get('allocated_base'), b.get('allocated_size')) for b in banks]
        if (self.hbm_allocation.get('mapping_error') or allocated != extent or actual != expected or
                any(not b.get('used') or b.get('base') != b.get('allocated_base') or
                    b.get('size') != 1 << pc_bits for b in banks)):
            raise DependencyFailed('striped HBM requires verified PC0..31 physical topology')
        try:
            self.hbm_layout = layout_class(base, STRIPED_BYTES)
        except ValueError as error:
            raise DependencyFailed(str(error)) from error
        self.hbm_allocation['layout'] = self.hbm_layout.name
        return base, STRIPED_BYTES

    def hbm_write(self, offset, data):
        layout = getattr(self, 'hbm_layout', None)
        if getattr(self, '_striped_required', False) and layout is None:
            raise DependencyFailed('striped HBM allocation has not been verified')
        if layout is not None:
            many = getattr(self._accessor, 'bo_write_many', None)
            if many is None or os.environ.get('TNCA_HOST_PATH', 'fast') != 'fast':
                return layout.write(self._accessor, offset, data)
            # The same per-stripe ranges layout.write sends, handed over together.
            data = memoryview(data).cast('B')
            return many([(physical, b''.join(data[start:start + size] for start, size in pieces))
                         for physical, _, pieces in layout.groups(offset, len(data))])
        return super().hbm_write(offset, data)

    def hbm_read(self, offset, nbytes):
        layout = getattr(self, 'hbm_layout', None)
        if getattr(self, '_striped_required', False) and layout is None:
            raise DependencyFailed('striped HBM allocation has not been verified')
        if layout is not None:
            return layout.read(self._accessor, offset, nbytes)
        return super().hbm_read(offset, nbytes)


def board(**kwargs):
    kwargs.pop('bench', None)
    link = kwargs.pop('link', None)
    if link is None:
        link = MulticoreXDMALink(xclbin=kwargs.pop('xclbin', None),
                        accessor=kwargs.pop('accessor', None),
                        index=kwargs.pop('index', 0),
                        ip_name=kwargs.pop('ip_name', IP_NAME),
                        words=kwargs.pop('words', DEFAULT_WORDS))
    return MulticoreMMIOBackend(link, **kwargs)
