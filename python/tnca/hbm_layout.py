"""Explicit logical layout for the 32-PC, 4 KiB-striped HBM image.

The logical window is 8 GiB on every card. What a card decides is the size of
one HBM pseudo-channel, 2**pc_bits bytes: 28 on the U280 (32 x 256 MiB, the
window is the whole memory), 29 on the U55C (32 x 512 MiB, the window is the
lower half of each channel). The device says which layout it was built for in
its signature register, and the two sides must agree.
"""
import operator

STRIPED_CAP = 64
STRIPED_REGISTER = 0x120
STRIPED_SIGNATURE = 0x5234315300010C05
STRIPED_BYTES = 1 << 33
STRIPED_CHANNELS = 32
DEVICE_RESERVED_RANGES = ((0x7fff0000, 0x7fff1000),)
_SIGNATURE_MAGIC = 0x52343153            # "R41S", bits 63:32
_SIGNATURE_V2 = 0x020C05                 # version 2, 4 KiB pages, 2**5 channels: bits 23:0


def striped_signature(pc_bits=28):
    """The signature register of an image striped over channels of 2**pc_bits bytes."""
    pc_bits = operator.index(pc_bits)
    if pc_bits == 28:
        return STRIPED_SIGNATURE
    if not 28 < pc_bits <= 40:
        raise ValueError('HBM channel size outside 2**28..2**40 bytes')
    return (_SIGNATURE_MAGIC << 32) | (pc_bits << 24) | _SIGNATURE_V2


def signature_pc_bits(signature):
    """log2 of a channel's bytes from the device's signature; ValueError if it is not one."""
    signature = operator.index(signature)
    if signature == STRIPED_SIGNATURE:
        return 28
    pc_bits = (signature >> 24) & 0xFF
    if 28 < pc_bits <= 40 and signature == striped_signature(pc_bits):
        return pc_bits
    raise ValueError('invalid striped HBM layout signature')


class StripedHBMLayout:
    """A bijection of the base-zero 8 GiB window onto the 32 channels.

    Logical pages go round-robin to the 32 PCs; pages within a PC remain
    consecutive. Offsets passed here are BO-relative, not TNCA addresses.
    The class is the U280's layout (PC_BITS 28); `for_pc_bits` gives the
    class for another channel size. The BO behind a layout is its `extent()`:
    all 32 channels, which is more than the window when a channel is larger
    than 256 MiB.
    """
    name = 'pc32-page4k-v1'
    PC_BITS = 28
    _classes = {}

    @classmethod
    def for_pc_bits(cls, pc_bits):
        pc_bits = operator.index(pc_bits)
        if pc_bits == 28:
            return StripedHBMLayout
        if not 28 < pc_bits <= 40:
            raise ValueError('HBM channel size outside 2**28..2**40 bytes')
        if pc_bits not in StripedHBMLayout._classes:
            StripedHBMLayout._classes[pc_bits] = type(
                f'StripedHBMLayout{pc_bits}', (StripedHBMLayout,),
                dict(PC_BITS=pc_bits, name=f'pc32-page4k-ch{pc_bits}-v2'))
        return StripedHBMLayout._classes[pc_bits]

    @classmethod
    def extent(cls):
        """Bytes of the base-zero allocation the layout's addresses fall in."""
        return STRIPED_CHANNELS << cls.PC_BITS

    def __init__(self, base, size):
        if operator.index(base) != 0 or operator.index(size) != STRIPED_BYTES:
            raise ValueError('striped HBM requires a base-zero 8 GiB allocation')

    @classmethod
    def physical(cls, offset):
        offset = operator.index(offset)
        if not 0 <= offset < STRIPED_BYTES:
            raise ValueError('logical HBM offset outside the striped allocation')
        return (((offset >> 12) & 31) << cls.PC_BITS) | ((offset >> 17) << 12) | (offset & 0xFFF)

    @classmethod
    def logical(cls, offset):
        offset = operator.index(offset)
        local = offset & ((1 << cls.PC_BITS) - 1)
        if not 0 <= offset < cls.extent() or local >= 1 << 28:
            raise ValueError('physical HBM offset outside the striped allocation')
        return ((local & 0x0FFFF000) << 5) | ((offset >> cls.PC_BITS) << 12) | (offset & 0xFFF)

    @classmethod
    def spans(cls, offset, nbytes):
        """Yield (input-relative offset, physical BO offset, byte count)."""
        offset, nbytes = operator.index(offset), operator.index(nbytes)
        if offset < 0 or nbytes < 0 or offset > STRIPED_BYTES or nbytes > STRIPED_BYTES-offset:
            raise ValueError('HBM transfer outside the striped allocation')
        done = 0
        while done < nbytes:
            size = min(nbytes-done, 4096-((offset+done) & 4095))
            yield done, cls.physical(offset+done), size
            done += size

    @classmethod
    def pc_ranges(cls, offset, nbytes):
        """Return contiguous per-PC ranges in O(32), without a page list."""
        offset, nbytes = operator.index(offset), operator.index(nbytes)
        if offset < 0 or nbytes < 0 or offset > STRIPED_BYTES or nbytes > STRIPED_BYTES-offset:
            raise ValueError('HBM transfer outside the striped allocation')
        if not nbytes:
            return []
        first, first_byte = divmod(offset, 4096)
        last, last_byte = divmod(offset+nbytes-1, 4096)
        result = []
        for pc in range(32):
            lo = first+(pc-first)%32
            hi = last-(last-pc)%32
            if lo > hi:continue
            begin = first_byte if lo==first else 0
            end = last_byte+1 if hi==last else 4096
            size = ((hi-lo)//32)*4096+end-begin
            result.append((pc,(pc<<cls.PC_BITS)+(lo//32)*4096+begin,size))
        return result

    @classmethod
    def groups(cls, offset, nbytes):
        """Coalesce each PC's physical transfer while retaining gather order."""
        groups = {}
        for logical, physical, size in cls.spans(offset, nbytes):
            pc = physical >> cls.PC_BITS
            if pc not in groups:
                groups[pc] = [physical, 0, []]
            group = groups[pc]
            if physical != group[0]+group[1]:
                raise ValueError('non-contiguous physical PC transfer')
            group[1] += size
            group[2].append((logical, size))
        return groups.values()

    def write(self, accessor, offset, data):
        data = memoryview(data).cast('B')
        for physical, _, pieces in self.groups(offset, len(data)):
            accessor.bo_write(physical, b''.join(data[start:start+size] for start, size in pieces))

    def read(self, accessor, offset, nbytes):
        nbytes = operator.index(nbytes)
        groups = self.groups(offset, nbytes)
        result = bytearray(nbytes)
        for physical, size, pieces in groups:
            data = accessor.bo_read(physical, size)
            if len(data) != size:
                raise ValueError('short striped HBM DMA read')
            consumed = 0
            for logical, length in pieces:
                result[logical:logical+length] = data[consumed:consumed+length]
                consumed += length
        return bytes(result)
