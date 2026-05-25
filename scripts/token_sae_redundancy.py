#!/usr/bin/env python3
"""Thin launcher for the preserved original token-SAE redundancy script.

Install optional dependencies first:
    pip install -e '.[token-sae]'
"""
from pathlib import Path
import runpy

if __name__ == "__main__":
    script = Path(__file__).resolve().parents[1] / "original_scripts" / "token_sae_redundancy_original.py"
    runpy.run_path(str(script), run_name="__main__")
