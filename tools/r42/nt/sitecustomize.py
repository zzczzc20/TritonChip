# Puts the nt probes into the registry of every python started with this directory on PYTHONPATH (the archbench.run child
# processes of a sweep are `python -m archbench.run --child`). Only active when NT_POINTS=1.
import os
if os.environ.get('NT_POINTS') == '1':
    try:
        import nt_points  # noqa: F401
    except Exception as e:  # pragma: no cover
        import sys
        print(f'sitecustomize: nt_points not loaded: {e!r}', file=sys.stderr)
