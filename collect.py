#!/usr/bin/env python
"""Deadlock Eternus slim-telemetry collector.

    uv run collect.py discover [--sample-dem X.dem]   # Stage 0 schema discovery
    uv run collect.py --dry-run                       # Stage 1 + one replay, with checks
    uv run collect.py --max-demos 100 --workers 3     # full run (idempotent, resumable)
"""

import sys

from dlcollect.cli import main

if __name__ == "__main__":
    sys.exit(main())
