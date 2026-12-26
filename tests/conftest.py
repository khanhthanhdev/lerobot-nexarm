"""Settings for the whole suite."""

import os

# Each pytest-xdist worker would otherwise start one math thread per CPU, and the workers slow each other down.
if "PYTEST_XDIST_WORKER" in os.environ:
    os.environ.setdefault("OMP_NUM_THREADS", "2")
