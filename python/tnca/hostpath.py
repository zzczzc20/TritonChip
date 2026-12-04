"""Where host wall time goes around device launches.

The device runs one launch at a time and only inside a launch request, so the
queue worker's timeline is a complete account of a model step: every second of
wall time is either a launch request (device execution plus the host's share
of that round trip), another request the worker makes for the launch (argument
upload, ownership handoff, idle check), or the worker waiting for the
submitting thread. Code-store uploads and the submitting thread's own work are
timed where they happen; they overlap device execution unless the worker is
starved at the same time.

Seconds and counts are process-wide and monotonic; callers take snapshots and
subtract. Nothing here changes what is sent to the device.

    TNCA_HOSTPATH=0   record nothing (the calls stay, the cost is a branch)
"""
import os
import threading
import time

enabled = os.environ.get('TNCA_HOSTPATH', '1') != '0'
_lock = threading.Lock()
_seconds = {}
_counts = {}

now = time.perf_counter


def add(key, seconds=0.0, count=1):
    if not enabled:
        return
    with _lock:
        _seconds[key] = _seconds.get(key, 0.0) + seconds
        _counts[key] = _counts.get(key, 0) + count


def count(key, n=1):
    if not enabled:
        return
    with _lock:
        _counts[key] = _counts.get(key, 0) + n


class span:
    """`with span('key'):` adds the elapsed wall time to `key`."""
    __slots__ = ('key', 'start')

    def __init__(self, key):
        self.key = key

    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        add(self.key, time.perf_counter() - self.start)
        return False


def snapshot():
    with _lock:
        return dict(seconds=dict(_seconds), counts=dict(_counts))


def delta(before, after=None):
    """What happened between two snapshots, zero entries dropped."""
    if before is None:
        return None
    after = after or snapshot()
    seconds = {k: round(v - before['seconds'].get(k, 0.0), 6)
               for k, v in after['seconds'].items()}
    counts = {k: v - before['counts'].get(k, 0) for k, v in after['counts'].items()}
    return dict(seconds={k: v for k, v in sorted(seconds.items()) if counts.get(k)},
                counts={k: v for k, v in sorted(counts.items()) if v},
                scope='process-wide host timers; worker.* keys partition the queue '
                      "worker's wall time, other keys overlap them")
