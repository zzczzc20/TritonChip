"""archbench.run with the reduced FP8 layer proxies of fp8_layer_proxy.py registered (same child mechanism as tools/r42/fp8/run_with_proxies.py).
usage: python tools/r42/int6/run_with_layer_proxies.py [archbench.run arguments]"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fp8_layer_proxy  # noqa: E402,F401
import archbench.run as R  # noqa: E402

_run = subprocess.run


def _run_child_here(cmd, *a, **k):
    if list(cmd[:3]) == [sys.executable, '-m', 'archbench.run']:
        cmd = [sys.executable, os.path.abspath(__file__)] + list(cmd[3:])
    return _run(cmd, *a, **k)


R.subprocess.run = _run_child_here

if __name__ == '__main__':
    sys.exit(R.main(sys.argv[1:]))
