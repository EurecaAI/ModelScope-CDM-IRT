#!/usr/bin/env python3
"""Run package-native token-SAE redundancy analysis."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sgca_capability.token_sae_redundancy import main


if __name__ == "__main__":
    main()
