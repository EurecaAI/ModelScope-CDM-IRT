#!/usr/bin/env python3
import sys
from sgca_capability.pipeline import main

if __name__ == "__main__":
    if "--mode" not in sys.argv:
        sys.argv.extend(["--mode", "rerun-cached"])
    main()
