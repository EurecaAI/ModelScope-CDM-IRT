from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


def infer_group_columns(df: pd.DataFrame, prefix: str = "ard_nmf_group_") -> list[str]:
    return [c for c in df.columns if str(c).startswith(prefix)]


def load_q_matrix(
    q_path: str | Path,
    item_col: str = "run_row_id",
    group_prefix: str = "ard_nmf_group_",
    group_cols: list[str] | None = None,
    keep_only_nonempty: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    q_df = pd.read_csv(q_path)
    if item_col not in q_df.columns:
        raise ValueError(f"Q-matrix item column '{item_col}' not found in {q_path}. Available columns: {list(q_df.columns)[:20]}")
    if group_cols is None:
        group_cols = infer_group_columns(q_df, group_prefix)
    missing = [c for c in group_cols if c not in q_df.columns]
    if missing:
        raise ValueError(f"Group columns not found in Q-matrix: {missing[:10]}")
    if not group_cols:
        raise ValueError("No group columns found in Q-matrix.")
    q_df = q_df.copy()
    q_df[item_col] = q_df[item_col].astype(str)
    q_df[group_cols] = (q_df[group_cols].fillna(0).astype(float) > 0).astype(int)
    if keep_only_nonempty:
        group_cols = [c for c in group_cols if int(q_df[c].sum()) > 0]
        if not group_cols:
            raise ValueError("All group columns are empty after filtering.")
    return q_df, group_cols


def load_responses(
    responses_path: str | Path,
    respondent_col: str = "respondent_id",
    item_col: str = "item_id",
    score_col: str = "score",
    min_score: float = 0.0,
    max_score: float = 1.0,
    binarize_threshold: float | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(responses_path)
    for col in [respondent_col, item_col, score_col]:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in responses file {responses_path}.")
    out = df[[respondent_col, item_col, score_col]].copy()
    out.columns = ["respondent_id", "item_id", "score"]
    out["respondent_id"] = out["respondent_id"].astype(str)
    out["item_id"] = out["item_id"].astype(str)
    out["score"] = pd.to_numeric(out["score"], errors="coerce")
    out = out.dropna(subset=["score"])
    if binarize_threshold is not None:
        out["score"] = (out["score"] >= float(binarize_threshold)).astype(float)
    else:
        # Keep binary values if already binary. Otherwise scale into [0, 1] and later IRT/CDM can threshold if needed.
        if out["score"].min() < 0 or out["score"].max() > 1:
            denom = max(1e-12, float(max_score - min_score))
            out["score"] = ((out["score"] - min_score) / denom).clip(0.0, 1.0)
    return out


def make_response_matrix(
    responses: pd.DataFrame,
    item_ids: Iterable[str] | None = None,
) -> tuple[np.ndarray, list[str], list[str]]:
    pivot = responses.pivot_table(index="respondent_id", columns="item_id", values="score", aggfunc="mean")
    if item_ids is not None:
        item_ids = [str(x) for x in item_ids]
        pivot = pivot.reindex(columns=item_ids)
    person_ids = [str(x) for x in pivot.index.tolist()]
    item_ids_out = [str(x) for x in pivot.columns.tolist()]
    y = pivot.to_numpy(dtype=float)
    return y, person_ids, item_ids_out


def align_q_to_items(
    q_df: pd.DataFrame,
    q_item_col: str,
    group_cols: list[str],
    item_ids: list[str],
) -> np.ndarray:
    q = q_df.copy()
    q[q_item_col] = q[q_item_col].astype(str)
    q = q.drop_duplicates(subset=[q_item_col], keep="first").set_index(q_item_col)
    missing = [x for x in item_ids if x not in q.index]
    if missing:
        raise ValueError(
            f"{len(missing)} response items are missing from Q-matrix. Examples: {missing[:10]}. "
            "Check --q-item-col and --response-item-col."
        )
    arr = q.loc[item_ids, group_cols].fillna(0).astype(int).to_numpy()
    return arr


def point_biserial_by_item(y: np.ndarray) -> np.ndarray:
    # Item-total correlation excluding the item itself; supports NaN missingness.
    n_persons, n_items = y.shape
    out = np.full(n_items, np.nan, dtype=float)
    for j in range(n_items):
        item = y[:, j]
        total = np.nansum(y, axis=1) - np.nan_to_num(item, nan=0.0)
        mask = ~np.isnan(item) & ~np.isnan(total)
        if mask.sum() < 3 or np.nanstd(item[mask]) == 0 or np.nanstd(total[mask]) == 0:
            continue
        out[j] = float(np.corrcoef(item[mask], total[mask])[0, 1])
    return out


def write_json(path: str | Path, obj: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
