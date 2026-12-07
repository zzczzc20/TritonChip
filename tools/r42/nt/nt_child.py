"""archbench.run with the nt probes registered (child processes inherit it through sitecustomize.py of this directory)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nt_points  # noqa: F401
from archbench.run import main
sys.exit(main(sys.argv[1:]))
