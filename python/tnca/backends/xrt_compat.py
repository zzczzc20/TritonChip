"""Build and load xrt_compat.cpp: the shim calls of deprecated/xrt.h on XRT's native API.

For an XRT whose libxrt_core.so no longer exports them (2.18 / 2024.2, the U55C host:
of the calls u50.py makes, only xclRegRead and xclRegWrite are left). `library()` returns
an object with the names u50.py and fastio.py use (xclOpen, xclAllocBO, ...), each a
ctypes function of the compatibility library; `_xrt_library` declares their signatures
exactly as it does for libxrt_core.so. One call has no shim counterpart:
`register_xclbin(handle, path)`, which the backend makes after xclOpen when the library
has it, because the native API reads an IP's layout from a named image file.

    TNCA_XRT_API=shim|native   force one (default: shim when libxrt_core.so has xclOpen)
    TNCA_FASTIO_DIR=...        where the shared object is built (default ~/.cache/tnca/fastio)
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
import types
from pathlib import Path

NAMES = ('xclOpen', 'xclClose', 'xclIPName2Index', 'xclOpenContext', 'xclCloseContext',
         'xclRegRead', 'xclRegWrite', 'xclAllocBO', 'xclFreeBO', 'xclGetBOProperties',
         'xclWriteBO', 'xclReadBO', 'xclSyncBO')


def wanted(shim_library):
    """True when the backend should use this module instead of `shim_library`."""
    choice = os.environ.get('TNCA_XRT_API', '')
    if choice in ('shim', 'native'):
        return choice == 'native'
    return not hasattr(shim_library, 'xclOpen')


def _build(root):
    source = Path(__file__).with_name('xrt_compat.cpp')
    text = source.read_bytes()
    try:
        version = (Path(root) / 'version.json').read_bytes()
    except OSError:
        version = b''
    base = Path(os.environ.get('TNCA_FASTIO_DIR') or Path.home() / '.cache/tnca/fastio').expanduser()
    target = base / f'tnca_xrt_compat_{hashlib.sha256(text + version + str(root).encode()).hexdigest()[:16]}.so'
    if not target.exists():
        compiler = shutil.which('g++') or shutil.which('c++')
        if compiler is None:
            raise OSError('no C++ compiler on PATH')
        base.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f'{target.name}.{os.getpid()}.tmp')
        lib = str(Path(root) / 'lib')
        subprocess.run([compiler, '-std=c++17', '-O2', '-shared', '-fPIC', f'-I{Path(root) / "include"}',
                        '-o', str(partial), str(source), f'-L{lib}', '-lxrt_coreutil', f'-Wl,-rpath,{lib}',
                        '-pthread'], check=True, capture_output=True)
        os.replace(partial, target)
    return target


def library(root):
    """The compatibility library for the XRT under `root`, under the shim's names."""
    try:
        native = ctypes.CDLL(str(_build(root)), use_errno=True)
    except subprocess.CalledProcessError as error:
        raise OSError('xrt_compat.cpp did not build: ' +
                      (error.stderr or b'').decode(errors='replace')[-600:]) from error
    native.tnca_xrt_error.restype = ctypes.c_char_p
    native.tnca_xrt_error.argtypes = []
    native.tnca_xrt_register_xclbin.restype = ctypes.c_int
    native.tnca_xrt_register_xclbin.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    functions = {name: getattr(native, f'tnca_{name}') for name in NAMES}
    return types.SimpleNamespace(_native=native, api='native',
                                 register_xclbin=native.tnca_xrt_register_xclbin,
                                 last_error=lambda: (native.tnca_xrt_error() or b'').decode(errors='replace'),
                                 **functions)
