#!/usr/bin/env python3
"""CLI wrapper for sgca_capability.hf_qmatrix."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sgca_capability.hf_qmatrix import main


if __name__ == "__main__":
    main()
