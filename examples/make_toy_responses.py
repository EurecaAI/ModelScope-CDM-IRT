#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description="Create toy respondent/model responses for smoke testing IRT/CDM.")
    p.add_argument("--q-matrix", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-respondents", type=int, default=12)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    q = pd.read_csv(args.q_matrix)
    group_cols = [c for c in q.columns if c.startswith("ard_nmf_group_") and q[c].sum() > 0]
    if not group_cols:
        raise RuntimeError("No nonempty group columns in Q-matrix.")
    item_ids = q["run_row_id"].astype(str).tolist()
    q_arr = q[group_cols].to_numpy(dtype=float)
    q_load = q_arr.sum(axis=1)
    q_load[q_load == 0] = 1.0

    theta = np.linspace(-1.5, 1.5, args.n_respondents)
    difficulty = (q_load - q_load.mean()) / max(1e-6, q_load.std()) * 0.4
    rows = []
    for r, th in enumerate(theta):
        for j, item_id in enumerate(item_ids):
            p_correct = 1 / (1 + np.exp(-(th - difficulty[j])))
            score = float(rng.random() < p_correct)
            rows.append({"respondent_id": f"model_{r:02d}", "item_id": item_id, "score": score})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
