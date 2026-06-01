from __future__ import annotations

import sys

from .pipeline import main as pipeline_main


def main() -> None:
    if "--mode" not in sys.argv:
        sys.argv.extend(["--mode", "rerun-cached"])
    pipeline_main()


if __name__ == "__main__":
    main()
