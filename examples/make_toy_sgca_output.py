#!/usr/bin/env python3
"""Create a tiny synthetic SGCA output directory for smoke testing."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True)
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--chunks", type=int, default=3)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    out = Path(args.output_dir)
    chunk_dir = out / "sae_vector_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    views = ["sample"]
    layers = [0, 1]
    with open(out / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({"effective_views": views, "effective_layers": layers}, f, indent=2)

    n = int(args.n)
    width = int(args.width)
    labels = np.arange(n) % 3
    rows_per_chunk = int(np.ceil(n / args.chunks))
    for ci in range(args.chunks):
        start = ci * rows_per_chunk
        end = min(n, start + rows_per_chunk)
        if start >= end:
            break
        records = []
        arrays = {}
        m = end - start
        for view in views:
            for layer in layers:
                arr = rng.gamma(shape=0.7, scale=0.03, size=(m, width)).astype(np.float32)
                for local, global_i in enumerate(range(start, end)):
                    g = labels[global_i]
                    base = g * 8 + layer * 2
                    arr[local, base:base + 8] += rng.gamma(shape=2.0, scale=0.8, size=8).astype(np.float32)
                    arr[local, 30 + layer:34 + layer] += rng.gamma(shape=1.0, scale=0.15, size=4).astype(np.float32)
                arrays[f"act__{view}__layer{layer}"] = arr
        for global_i in range(start, end):
            records.append(json.dumps({
                "run_row_id": int(global_i),
                "dataset": f"toy_ds_{int(labels[global_i])}",
                "sample_id": f"toy_{global_i:04d}",
                "text": f"synthetic item {global_i}",
                "metadata": {"synthetic_group": int(labels[global_i])},
            }, ensure_ascii=False))
        np.savez_compressed(chunk_dir / f"chunk_{ci:06d}.npz", records=np.array(records, dtype=object), **arrays)
    print(out)


if __name__ == "__main__":
    main()
