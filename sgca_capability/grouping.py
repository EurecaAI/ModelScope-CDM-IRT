from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .utils import format_group_id, parse_json_maybe, log


def normalize_w_scores(w: np.ndarray, mode: str) -> np.ndarray:
    scores = np.asarray(w, dtype=np.float32).copy()
    if mode == "component_max":
        denom = scores.max(axis=0, keepdims=True)
        denom[denom <= 0] = 1.0
        scores = scores / denom
    elif mode == "row_l1":
        denom = scores.sum(axis=1, keepdims=True)
        denom[denom <= 0] = 1.0
        scores = scores / denom
    elif mode == "none":
        pass
    else:
        raise ValueError(f"Unsupported score normalization: {mode}")
    return scores.astype(np.float32)


def compute_group_membership(
    scores: np.ndarray,
    membership_quantile: float,
    min_score: float,
    min_group_size: int,
    max_group_frac: float,
) -> tuple[np.ndarray, pd.DataFrame]:
    n, k = scores.shape
    q = np.zeros((n, k), dtype=np.uint8)
    rows: list[dict[str, Any]] = []

    for g in range(k):
        col = scores[:, g]
        positive = col[col > 0]
        if positive.size == 0:
            rows.append({
                "component": int(g),
                "threshold": float("inf"),
                "member_count": 0,
                "member_frac": 0.0,
                "max_score": 0.0,
                "mean_score": float(col.mean()),
                "accepted": False,
                "reject_reason": "zero_component",
            })
            continue

        threshold = max(float(np.quantile(positive, membership_quantile)), float(min_score))
        members = col >= threshold
        count = int(members.sum())
        max_count = int(math.floor(max_group_frac * max(1, n))) if max_group_frac > 0 else n

        accepted = True
        reason = ""
        if count < min_group_size:
            accepted = False
            reason = "too_small"
            members[:] = False
            count = 0
        elif count > max_count:
            order = np.argsort(col)[::-1]
            keep = order[:max_count]
            members[:] = False
            members[keep] = True
            count = int(members.sum())
            threshold = float(col[keep[-1]]) if keep.size else float("inf")
            reason = "capped_by_max_group_frac"

        q[:, g] = members.astype(np.uint8)
        rows.append({
            "component": int(g),
            "threshold": float(threshold),
            "member_count": int(count),
            "member_frac": float(count / max(1, n)),
            "max_score": float(col.max()),
            "mean_score": float(col.mean()),
            "accepted": bool(accepted),
            "reject_reason": reason,
        })

    return q, pd.DataFrame(rows)


def cosine_similarity_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)
    a_norm[a_norm == 0] = 1.0
    b_norm[b_norm == 0] = 1.0
    return (a / a_norm) @ (b / b_norm).T


def prune_redundant_groups(
    q: np.ndarray,
    h: np.ndarray,
    diag_df: pd.DataFrame,
    max_h_cosine: float,
    max_membership_jaccard: float,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Remove highly redundant groups using H cosine and membership Jaccard."""
    k = q.shape[1]
    keep: list[int] = []
    reject = {int(r.component): str(r.reject_reason or "") for r in diag_df.itertuples()}
    h_cos = cosine_similarity_rows(h, h) if k else np.zeros((0, 0), dtype=np.float32)

    order = sorted(range(k), key=lambda g: int(q[:, g].sum()), reverse=True)
    for g in order:
        if int(q[:, g].sum()) == 0:
            reject[g] = reject.get(g, "") or "empty"
            continue
        redundant = False
        for kept in keep:
            inter = int(np.logical_and(q[:, g] > 0, q[:, kept] > 0).sum())
            union = int(np.logical_or(q[:, g] > 0, q[:, kept] > 0).sum())
            jacc = inter / max(1, union)
            cos = float(h_cos[g, kept])
            if cos >= max_h_cosine or jacc >= max_membership_jaccard:
                redundant = True
                reject[g] = f"redundant_with_{kept}:hcos={cos:.4f}:jacc={jacc:.4f}"
                break
        if not redundant:
            keep.append(g)

    keep_set = set(keep)
    q2 = q.copy()
    drop = [g for g in range(k) if g not in keep_set]
    if drop:
        q2[:, drop] = 0

    diag_df = diag_df.copy()
    diag_df["kept_after_redundancy_pruning"] = diag_df["component"].map(lambda x: int(x) in keep_set)
    diag_df["redundancy_reject_reason"] = diag_df["component"].map(lambda x: reject.get(int(x), ""))
    diag_df["final_member_count_before_repair"] = [int(q2[:, int(g)].sum()) for g in diag_df["component"].tolist()]
    diag_df["final_member_count"] = diag_df["final_member_count_before_repair"]
    diag_df["group_id"] = diag_df["component"].map(lambda g: format_group_id(int(g)))
    return q2, diag_df


def apply_coverage_repair(
    q: np.ndarray,
    scores: np.ndarray,
    diag_df: pd.DataFrame,
    records: list[dict[str, Any]],
    out_dir: Path,
    topk_min: int,
    topk_max: int,
    close_ratio: float,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[str, Any]]:
    """Ensure no item has an all-zero hard membership row.

    Repair uses only the NMF soft scores. It prefers groups that survived ARD and
    redundancy pruning. Repaired memberships are tracked separately and should be
    interpreted as low-confidence coverage assignments.
    """
    n, k = q.shape
    repaired = np.zeros(n, dtype=bool)
    q2 = q.copy()

    if "kept_after_redundancy_pruning" in diag_df.columns:
        eligible = diag_df.loc[diag_df["kept_after_redundancy_pruning"], "component"].astype(int).to_numpy()
    else:
        eligible = np.arange(k, dtype=int)
    eligible = eligible[(eligible >= 0) & (eligible < k)]
    if eligible.size == 0:
        eligible = np.arange(k, dtype=int)

    num_before = q2.sum(axis=1)
    unassigned = np.where(num_before == 0)[0]
    audit_rows: list[dict[str, Any]] = []

    for i in unassigned.tolist():
        vals = scores[i, eligible].astype(np.float64)
        order_local = np.argsort(vals)[::-1]
        ordered_groups = eligible[order_local]
        ordered_scores = vals[order_local]
        top_score = float(ordered_scores[0]) if ordered_scores.size else 0.0

        chosen: list[int] = []
        if ordered_groups.size == 0:
            continue
        for g, s in zip(ordered_groups[:max(1, int(topk_max))], ordered_scores[:max(1, int(topk_max))]):
            if len(chosen) < int(topk_min):
                chosen.append(int(g))
            elif top_score > 0 and float(s) >= top_score * float(close_ratio):
                chosen.append(int(g))
        if not chosen:
            chosen = [int(ordered_groups[0])]

        for g in chosen:
            q2[i, g] = 1
        repaired[i] = True

        r = records[i] if i < len(records) else {"run_row_id": i}
        audit_rows.append({
            "row_index": int(i),
            "run_row_id": int(r.get("run_row_id", i)),
            "dataset": r.get("dataset"),
            "sample_id": r.get("sample_id"),
            "assigned_groups": ";".join(format_group_id(g) for g in chosen),
            "assigned_group_indices": ";".join(str(g) for g in chosen),
            "top_score": float(top_score),
            "repair_reason": "coverage_repair_by_soft_score",
        })

    num_after = q2.sum(axis=1)
    diag_df = diag_df.copy()
    diag_df["final_member_count"] = [int(q2[:, int(g)].sum()) for g in diag_df["component"].tolist()]
    diag_df["coverage_repair_added_count"] = [
        int(np.logical_and(repaired, q2[:, int(g)] > q[:, int(g)]).sum())
        for g in diag_df["component"].tolist()
    ]

    repair_df = pd.DataFrame(audit_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    repair_df.to_csv(out_dir / "coverage_repair_audit.csv", index=False)

    report = {
        "items": int(n),
        "groups": int(k),
        "eligible_groups_for_repair": int(len(eligible)),
        "unassigned_before": int((num_before == 0).sum()),
        "unassigned_after": int((num_after == 0).sum()),
        "topk_min": int(topk_min),
        "topk_max": int(topk_max),
        "close_ratio": float(close_ratio),
    }
    with open(out_dir / "COVERAGE_REPAIR_REPORT.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    log(f"coverage repair: before={report['unassigned_before']}, after={report['unassigned_after']}")
    return q2.astype(np.uint8), repaired, diag_df, report
