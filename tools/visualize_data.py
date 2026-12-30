#!/usr/bin/env python3
"""Run the original ConCor data command from a source checkout."""

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from vlm_grounding.tools.concor.visualize_data import main

    raise SystemExit(main())
