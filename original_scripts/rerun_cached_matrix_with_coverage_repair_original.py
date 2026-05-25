#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SGCA SAE-ARD-NMF Multi-hot Capability Grouping: rerun from cached matrix
======================================================================

This script is a full runnable replacement for the failed output stage. It does
not patch any existing file and does not rebuild SAE activations. It reads the
cached sparse item-by-SAE-feature matrix produced by sgca_sae_ard_nmf_multihot.py:

  <output_dir>/ard_nmf_sae_multihot_groups/ard_nmf_input_n*_d*_top*.npz
  <output_dir>/ard_nmf_sae_multihot_groups/selected_column_df_idf.csv

Then it reruns ARD-NMF from that matrix, applies hard multi-hot membership,
performs coverage repair so every item has at least one group, and writes robust
outputs. Dataset/text/metadata are loaded only for inspection outputs; they are
not used by ARD-NMF or membership construction.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import scipy.sparse as sp
except Exception as exc:  # pragma: no cover
    sp = None
    _SCIPY_IMPORT_ERROR = exc
else:
    _SCIPY_IMPORT_ERROR = None


def log(msg: str) -> None:
    print(time.strftime("[%F %T]"), msg, flush=True)


def read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_json_maybe(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return {}
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return {}
        try:
            obj = json.loads(value)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def format_group_id(k: int) -> str:
    return f"ard_nmf_group_{k:04d}"


def read_records_from_chunk_data(data: Any) -> list[dict[str, Any]]:
    return [json.loads(str(x)) for x in data["records"].tolist()]


def get_chunk_paths(output_dir: Path) -> list[Path]:
    chunk_dir = output_dir / "sae_vector_chunks"
    chunks = sorted(chunk_dir.glob("chunk_*.npz"))
    if not chunks:
        raise RuntimeError(f"No chunk_*.npz found in {chunk_dir}")
    return chunks


def load_records_from_chunks(output_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    chunks = get_chunk_paths(output_dir)
    log(f"loading records from {len(chunks)} chunks for output metadata only")
    for ci, chunk in enumerate(chunks):
        if ci % 25 == 0 or ci == len(chunks) - 1:
            log(f"records chunk {ci + 1}/{len(chunks)}: {chunk.name}")
        with np.load(chunk, allow_pickle=True) as data:
            records.extend(read_records_from_chunk_data(data))
    return records


def find_cached_sparse_matrix(out_dir: Path, sample_topk_features: int | None = None) -> Path:
    if sample_topk_features is not None and sample_topk_features > 0:
        xs = sorted(out_dir.glob(f"ard_nmf_input_n*_d*_top{sample_topk_features}.npz"))
        if xs:
            return xs[0]
    xs = sorted(out_dir.glob("ard_nmf_input_n*_d*_top*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not xs:
        raise FileNotFoundError(
            f"No cached sparse NMF matrix found in {out_dir}. Expected ard_nmf_input_n*_d*_top*.npz. "
            "Run the original builder until sparse matrix construction completes first."
        )
    return xs[0]


# -----------------------------------------------------------------------------
# ARD-NMF core
# -----------------------------------------------------------------------------

def _sparse_frobenius_norm_sq(x_csr: Any) -> float:
    return float(x_csr.multiply(x_csr).sum())


def _dense_frobenius_error_from_factors(x_csr: Any, w: np.ndarray, h: np.ndarray, x_norm_sq: float | None = None) -> float:
    if x_norm_sq is None:
        x_norm_sq = _sparse_frobenius_norm_sq(x_csr)
    wtw = w.T @ w
    hht = h @ h.T
    wh_norm_sq = float(np.sum(wtw * hht))
    wtx = (x_csr.T @ w).T
    cross = float(np.sum(wtx * h))
    err_sq = max(0.0, float(x_norm_sq + wh_norm_sq - 2.0 * cross))
    return float(np.sqrt(err_sq))


def _balance_components(w: np.ndarray, h: np.ndarray, eps: float = 1e-12) -> None:
    w_norm = np.sqrt(np.sum(w * w, axis=0)) + eps
    h_norm = np.sqrt(np.sum(h * h, axis=1)) + eps
    scale = np.sqrt(h_norm / w_norm).astype(np.float32)
    w *= scale[None, :]
    h /= scale[:, None]


def _component_diagnostics(w: np.ndarray, h: np.ndarray, eps: float = 1e-12) -> pd.DataFrame:
    w_l1 = w.sum(axis=0).astype(np.float64)
    h_l1 = h.sum(axis=1).astype(np.float64)
    w_l2 = np.sqrt(np.sum(w * w, axis=0)).astype(np.float64)
    h_l2 = np.sqrt(np.sum(h * h, axis=1)).astype(np.float64)
    strength = np.sqrt(np.maximum(w_l2 * h_l2, 0.0))
    max_strength = float(np.max(strength)) if strength.size else 0.0
    mean_strength = float(np.mean(strength[strength > 0])) if np.any(strength > 0) else 0.0
    rows = []
    for k in range(h.shape[0]):
        rows.append({
            "component": int(k),
            "group_id": format_group_id(k),
            "component_strength": float(strength[k]),
            "component_strength_frac": float(strength[k] / max(max_strength, eps)),
            "component_strength_vs_mean": float(strength[k] / max(mean_strength, eps)),
            "w_l1": float(w_l1[k]),
            "h_l1": float(h_l1[k]),
            "w_l2": float(w_l2[k]),
            "h_l2": float(h_l2[k]),
            "w_nonzero": int(np.count_nonzero(w[:, k] > eps)),
            "h_nonzero": int(np.count_nonzero(h[k] > eps)),
            "h_max": float(h[k].max()) if h.shape[1] else 0.0,
            "w_max": float(w[:, k].max()) if w.shape[0] else 0.0,
        })
    return pd.DataFrame(rows)


def run_ard_nmf(
    x_csr: Any,
    n_groups_max: int,
    max_iter: int,
    random_state: int,
    init_scale: float,
    ard_lambda: float,
    ard_warmup_iter: int,
    ard_alpha_max: float,
    ard_eps: float,
    prune_every: int,
    prune_strength_frac: float,
    prune_shrink_factor: float,
    tol: float,
    diagnostic_every: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], pd.DataFrame]:
    if sp is None:
        raise RuntimeError(f"scipy is required for ARD-NMF input: {_SCIPY_IMPORT_ERROR}")

    n, d = x_csr.shape
    kmax = max(1, int(n_groups_max))
    rng = np.random.default_rng(int(random_state))
    eps = 1e-10

    log(
        f"running ARD-NMF from cached matrix: shape=({n},{d}), K_max={kmax}, "
        f"max_iter={max_iter}, ard_lambda={ard_lambda}, warmup={ard_warmup_iter}"
    )

    w = rng.gamma(shape=1.0, scale=float(init_scale), size=(n, kmax)).astype(np.float32)
    h = rng.gamma(shape=1.0, scale=float(init_scale), size=(kmax, d)).astype(np.float32)
    _balance_components(w, h)

    x_norm_sq = _sparse_frobenius_norm_sq(x_csr)
    last_err: float | None = None
    loss_rows: list[dict[str, Any]] = []
    last_alpha = np.zeros(kmax, dtype=np.float32)

    for it in range(1, int(max_iter) + 1):
        if it <= int(ard_warmup_iter) or float(ard_lambda) <= 0:
            alpha = np.zeros(kmax, dtype=np.float32)
        else:
            diag = _component_diagnostics(w, h)
            strength = diag["component_strength"].to_numpy(dtype=np.float64)
            positive = strength[strength > 0]
            ref = float(np.median(positive)) if positive.size else 1.0
            rel = strength / max(ref, float(ard_eps))
            alpha = float(ard_lambda) / (rel + float(ard_eps))
            alpha = np.clip(alpha, 0.0, float(ard_alpha_max)).astype(np.float32)
        last_alpha = alpha.astype(np.float32)

        xht = x_csr @ h.T
        hht = h @ h.T
        denom_w = w @ hht
        if np.any(alpha > 0):
            denom_w += w * alpha[None, :]
        denom_w += eps
        w *= (np.asarray(xht, dtype=np.float32) / denom_w.astype(np.float32))
        np.maximum(w, eps, out=w)

        wtx = (x_csr.T @ w).T
        wtw = w.T @ w
        denom_h = wtw @ h
        if np.any(alpha > 0):
            denom_h += alpha[:, None] * h
        denom_h += eps
        h *= (np.asarray(wtx, dtype=np.float32) / denom_h.astype(np.float32))
        np.maximum(h, eps, out=h)

        _balance_components(w, h)

        if it > int(ard_warmup_iter) and int(prune_every) > 0 and it % int(prune_every) == 0:
            diag = _component_diagnostics(w, h)
            frac = diag["component_strength_frac"].to_numpy(dtype=np.float64)
            weak = frac < float(prune_strength_frac)
            if np.any(weak):
                w[:, weak] *= float(prune_shrink_factor)
                h[weak, :] *= float(prune_shrink_factor)
                log(f"ARD shrink at iter={it}: weak_components={int(weak.sum())}")

        if it == 1 or it % int(diagnostic_every) == 0 or it == int(max_iter):
            err = _dense_frobenius_error_from_factors(x_csr, w, h, x_norm_sq=x_norm_sq)
            diag = _component_diagnostics(w, h)
            active = int((diag["component_strength_frac"] >= float(prune_strength_frac)).sum())
            rel_improve = None if last_err is None else (last_err - err) / max(last_err, eps)
            log(f"ARD-NMF iter={it:04d}, frob_err={err:.6f}, active≈{active}, rel_improve={rel_improve}")
            loss_rows.append({
                "iteration": int(it),
                "frobenius_error": float(err),
                "active_by_strength": int(active),
                "relative_improvement": float(rel_improve) if rel_improve is not None else np.nan,
                "mean_alpha": float(np.mean(last_alpha)),
                "max_alpha": float(np.max(last_alpha)),
            })
            if last_err is not None and rel_improve is not None and rel_improve >= 0 and rel_improve < float(tol) and it > int(ard_warmup_iter):
                log(f"ARD-NMF early stop at iter={it}: relative improvement {rel_improve:.6g} < tol {tol}")
                last_err = err
                break
            last_err = err

    comp_diag = _component_diagnostics(w, h)
    comp_diag["ard_alpha_last"] = last_alpha.astype(np.float32)
    nmf_diag = {
        "method": "ARD-style Euclidean NMF with component-wise relevance penalties",
        "n_groups_max": int(kmax),
        "n_iter": int(loss_rows[-1]["iteration"] if loss_rows else max_iter),
        "final_frobenius_error": float(last_err if last_err is not None else np.nan),
        "ard_lambda": float(ard_lambda),
        "ard_warmup_iter": int(ard_warmup_iter),
        "ard_alpha_max": float(ard_alpha_max),
        "prune_strength_frac": float(prune_strength_frac),
        "loss_history": loss_rows,
    }
    log(f"ARD-NMF done: iter={nmf_diag['n_iter']}, final_frobenius_error={nmf_diag['final_frobenius_error']:.6f}")
    return w.astype(np.float32), h.astype(np.float32), nmf_diag, comp_diag


# -----------------------------------------------------------------------------
# Membership, pruning, coverage repair
# -----------------------------------------------------------------------------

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
        for rank, (g, s) in enumerate(zip(ordered_groups[:max(1, int(topk_max))], ordered_scores[:max(1, int(topk_max))]), start=1):
            if len(chosen) < int(topk_min):
                chosen.append(int(g))
            elif top_score > 0 and float(s) >= top_score * float(close_ratio):
                chosen.append(int(g))
        if not chosen:
            chosen = [int(ordered_groups[0])]

        for g in chosen:
            q2[i, g] = 1
        repaired[i] = True

        r = records[i]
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


# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------

def records_base_df(records: list[dict[str, Any]], include_text: bool = False) -> pd.DataFrame:
    rows = []
    for r in records:
        row = {
            "run_row_id": int(r["run_row_id"]),
            "dataset": r.get("dataset"),
            "sample_id": r.get("sample_id"),
        }
        if include_text:
            row["text"] = str(r.get("text", ""))
            row["metadata"] = json.dumps(parse_json_maybe(r.get("metadata", {})), ensure_ascii=False)
        rows.append(row)
    return pd.DataFrame(rows)


def write_q_matrices(
    out_dir: Path,
    records: list[dict[str, Any]],
    scores: np.ndarray,
    q: np.ndarray,
    group_ids: list[str],
    repaired_mask: np.ndarray,
    q_before_repair: np.ndarray,
    include_text_in_long: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = records_base_df(records, include_text=False)
    soft_values = pd.DataFrame(scores.astype(np.float32), columns=group_ids)
    hard_values = pd.DataFrame(q.astype(np.uint8), columns=group_ids)
    soft_df = pd.concat([base, soft_values], axis=1)
    hard_df = pd.concat([base, hard_values], axis=1)

    soft_df.to_csv(out_dir / "q_matrix_soft_ard_nmf_sae.csv", index=False)
    hard_df.to_csv(out_dir / "q_matrix_hard_nmf_sae.csv", index=False)

    long_rows: list[dict[str, Any]] = []
    for j, gid in enumerate(group_ids):
        idx = np.where(q[:, j] > 0)[0]
        for i in idx.tolist():
            r = records[i]
            repaired_assignment = bool(repaired_mask[i] and q_before_repair[i, j] == 0)
            obj = {
                "run_row_id": int(r["run_row_id"]),
                "dataset": r.get("dataset"),
                "sample_id": r.get("sample_id"),
                "group_id": gid,
                "score": float(scores[i, j]),
                "membership_source": "coverage_repair" if repaired_assignment else "threshold",
            }
            if include_text_in_long:
                obj["text"] = str(r.get("text", ""))
                obj["metadata"] = json.dumps(parse_json_maybe(r.get("metadata", {})), ensure_ascii=False)
            long_rows.append(obj)

    long_df = pd.DataFrame(long_rows)
    long_df.to_csv(out_dir / "q_matrix_long_ard_nmf_sae.csv", index=False)
    return soft_df, hard_df, long_df


def top_blocks_for_component(h_row: np.ndarray, column_meta_df: pd.DataFrame, top_n: int = 8) -> str:
    tmp = column_meta_df.copy()
    tmp["weight"] = h_row.astype(np.float32)
    block_scores = tmp.groupby("block")["weight"].sum().sort_values(ascending=False)
    return ";".join([f"{b}:{float(v):.4g}" for b, v in block_scores.head(top_n).items()])


def write_group_features(out_dir: Path, h: np.ndarray, column_meta_df: pd.DataFrame, diag_df: pd.DataFrame, top_features_per_group: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    kept_components = diag_df[diag_df["kept_after_redundancy_pruning"]]["component"].astype(int).tolist()
    for g in kept_components:
        gid = format_group_id(g)
        row = h[g]
        order = np.argsort(row)[::-1]
        order = order[row[order] > 0]
        for rank, col in enumerate(order[:top_features_per_group], start=1):
            meta = column_meta_df.iloc[int(col)].to_dict()
            rows.append({
                "group_id": gid,
                "component": int(g),
                "rank": int(rank),
                "column": int(col),
                "weight": float(row[int(col)]),
                "view": meta.get("view", ""),
                "layer": int(meta.get("layer", -1)),
                "feature": int(meta.get("feature", -1)),
                "block": meta.get("block", ""),
                "block_feature_name": meta.get("block_feature_name", ""),
                "df": int(meta.get("df", -1)) if not pd.isna(meta.get("df", np.nan)) else -1,
                "idf": float(meta.get("idf", np.nan)) if not pd.isna(meta.get("idf", np.nan)) else np.nan,
            })
    feat_df = pd.DataFrame(rows)
    feat_df.to_csv(out_dir / "ard_nmf_group_features.csv", index=False)
    return feat_df


def write_group_files(
    out_dir: Path,
    records: list[dict[str, Any]],
    scores: np.ndarray,
    q: np.ndarray,
    group_ids: list[str],
    repaired_mask: np.ndarray,
    q_before_repair: np.ndarray,
) -> None:
    group_dir = out_dir / "group_files"
    group_dir.mkdir(parents=True, exist_ok=True)

    for j, gid in enumerate(group_ids):
        idx = np.where(q[:, j] > 0)[0]
        rows = []
        for i in idx.tolist():
            r = records[i]
            repaired_assignment = bool(repaired_mask[i] and q_before_repair[i, j] == 0)
            rows.append({
                "run_row_id": int(r["run_row_id"]),
                "dataset": r.get("dataset"),
                "sample_id": r.get("sample_id"),
                "group_id": gid,
                "score": float(scores[i, j]),
                "membership_source": "coverage_repair" if repaired_assignment else "threshold",
                "text": str(r.get("text", "")),
                "metadata": json.dumps(parse_json_maybe(r.get("metadata", {})), ensure_ascii=False),
            })
        if rows:
            pd.DataFrame(rows).sort_values("score", ascending=False).to_csv(group_dir / f"{gid}.csv", index=False)
        else:
            pd.DataFrame(columns=[
                "run_row_id", "dataset", "sample_id", "group_id", "score", "membership_source", "text", "metadata"
            ]).to_csv(group_dir / f"{gid}.csv", index=False)


def write_item_membership_summary(
    out_dir: Path,
    records: list[dict[str, Any]],
    scores: np.ndarray,
    q: np.ndarray,
    group_ids: list[str],
    repaired_mask: np.ndarray,
    q_before_repair: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(records):
        js = np.where(q[i] > 0)[0].tolist()
        gids = [group_ids[j] for j in js]
        vals = [float(scores[i, j]) for j in js]
        repaired_gids = [group_ids[j] for j in js if repaired_mask[i] and q_before_repair[i, j] == 0]
        rows.append({
            "run_row_id": int(r["run_row_id"]),
            "dataset": r.get("dataset"),
            "sample_id": r.get("sample_id"),
            "num_groups": int(len(gids)),
            "groups": ";".join(gids),
            "scores": ";".join([f"{v:.6g}" for v in vals]),
            "coverage_repaired": bool(repaired_mask[i]),
            "repaired_groups": ";".join(repaired_gids),
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "item_group_membership_summary.csv", index=False)
    return df


def write_summary_and_report(
    out_dir: Path,
    args: argparse.Namespace,
    records: list[dict[str, Any]],
    column_meta_df: pd.DataFrame,
    diag_df: pd.DataFrame,
    nmf_diag: dict[str, Any],
    h: np.ndarray,
    item_summary: pd.DataFrame,
    coverage_report: dict[str, Any],
) -> None:
    summary_rows = []
    for r in diag_df.itertuples():
        g = int(r.component)
        summary_rows.append({
            "group_id": format_group_id(g),
            "component": g,
            "kept": bool(r.kept_after_redundancy_pruning),
            "threshold": float(r.threshold) if np.isfinite(r.threshold) else np.inf,
            "member_count": int(r.final_member_count),
            "member_count_before_repair": int(getattr(r, "final_member_count_before_repair", 0)),
            "coverage_repair_added_count": int(getattr(r, "coverage_repair_added_count", 0)),
            "initial_member_count": int(r.member_count),
            "member_frac": float(r.final_member_count) / max(1, len(records)),
            "max_score": float(r.max_score),
            "mean_score": float(r.mean_score),
            "reject_reason": str(r.reject_reason or ""),
            "redundancy_reject_reason": str(r.redundancy_reject_reason or ""),
            "top_blocks": top_blocks_for_component(h[g], column_meta_df, top_n=8),
            "h_l1": float(h[g].sum()),
            "h_nonzero": int((h[g] > 0).sum()),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "ard_nmf_group_summary.csv", index=False)
    diag_df.to_csv(out_dir / "ard_nmf_component_diagnostics.csv", index=False)

    taxonomy = {
        "method": "SAE-ARD-NMF overlapping capability candidate grouping with coverage repair",
        "group_semantics": "Each ARD-NMF factor is an SAE-discovered latent group; human naming/validation is still required.",
        "q_matrix": "q_matrix_soft_ard_nmf_sae.csv and q_matrix_hard_nmf_sae.csv",
        "n_groups_max": int(args.n_groups_max),
        "n_groups_kept": int(summary_df["kept"].sum()) if "kept" in summary_df else 0,
        "coverage_repair": coverage_report,
        "groups": summary_df[summary_df["kept"]][["group_id", "member_count", "top_blocks"]].to_dict(orient="records"),
    }
    with open(out_dir / "capability_taxonomy_ard_nmf_inferred.json", "w", encoding="utf-8") as f:
        json.dump(taxonomy, f, ensure_ascii=False, indent=2)

    report = out_dir / "ARD_NMF_SAE_MULTIHOT_REPORT.md"
    with open(report, "w", encoding="utf-8") as f:
        f.write("# SAE-ARD-NMF Multi-hot Capability Grouping Report\n\n")
        f.write("## Method\n\n")
        f.write(
            "This run reads a cached sparse item-by-SAE-feature matrix and reruns ARD-NMF. "
            "ARD-NMF decomposes the matrix into `X ≈ W H`, where `W` is a soft item-by-group "
            "matrix and `H` is a group-by-SAE-feature signature matrix. Thresholding `W` "
            "produces a multi-hot Q-matrix; one item may belong to multiple groups.\n\n"
        )
        f.write(
            "Coverage repair is applied after thresholding: if an item has no hard membership, "
            "it is assigned to the highest-scoring retained group(s) according to its soft W scores and marked as `coverage_repair`.\n\n"
        )
        f.write("No human labels, auto-family labels, dataset labels, GT fields, or templates are used to discover the groups.\n\n")
        f.write("## Configuration\n\n")
        f.write(f"- Samples: {len(records)}\n")
        f.write(f"- Selected SAE columns: {len(column_meta_df)}\n")
        f.write(f"- K_max groups: {args.n_groups_max}\n")
        f.write(f"- Kept groups after pruning: {int(summary_df['kept'].sum()) if 'kept' in summary_df else 0}\n")
        f.write(f"- Sparse matrix path: {args.matrix_path or 'auto'}\n")
        f.write(f"- ARD penalty lambda: {args.ard_lambda}\n")
        f.write(f"- ARD warmup iterations: {args.ard_warmup_iter}\n")
        f.write(f"- ARD-NMF iterations: {nmf_diag.get('n_iter')}\n")
        f.write(f"- Final Frobenius error: {nmf_diag.get('final_frobenius_error')}\n")
        f.write(f"- Unassigned before repair: {coverage_report.get('unassigned_before')}\n")
        f.write(f"- Unassigned after repair: {coverage_report.get('unassigned_after')}\n\n")
        f.write("## Output files\n\n")
        f.write("- `q_matrix_soft_ard_nmf_sae.csv`: soft item-by-group scores.\n")
        f.write("- `q_matrix_hard_nmf_sae.csv`: multi-hot item-by-group membership after coverage repair.\n")
        f.write("- `q_matrix_long_ard_nmf_sae.csv`: long-form item-group memberships with membership source.\n")
        f.write("- `coverage_repair_audit.csv`: low-confidence assignments added only to avoid all-zero rows.\n")
        f.write("- `ard_nmf_group_summary.csv`: group sizes and top view-layer blocks.\n")
        f.write("- `ard_nmf_group_features.csv`: top SAE features defining each group.\n")
        f.write("- `group_files/`: one CSV per group. Empty groups are allowed and written as empty CSVs.\n")
        f.write("- `item_group_membership_summary.csv`: number and IDs of groups per item.\n\n")
        f.write("## Important interpretation\n\n")
        f.write(
            "ARD-NMF groups are SAE-discovered overlapping capability candidates, not final human-named abilities. "
            "Rows with `coverage_repaired=true` are low-confidence assignments based on the soft factor scores.\n"
        )
    log(f"report={report}")


# -----------------------------------------------------------------------------
# CLI / main
# -----------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Rerun SAE-only ARD-NMF multi-hot grouping from cached sparse matrix.")
    p.add_argument("--output-dir", required=True, help="SGCA output dir with run_config.json and sae_vector_chunks/.")
    p.add_argument("--matrix-path", default="", help="Optional exact cached sparse matrix path. Default: auto-detect in ard_nmf_sae_multihot_groups/.")
    p.add_argument("--out-dir", default="", help="Default: <output-dir>/ard_nmf_sae_multihot_groups")
    p.add_argument("--selected-column-meta", default="", help="Default: <out-dir>/selected_column_df_idf.csv")
    p.add_argument("--sample-topk-features", type=int, default=256, help="Used only for auto-detecting cached sparse matrix filename.")

    p.add_argument("--n-groups-max", type=int, default=256)
    p.add_argument("--ard-max-iter", type=int, default=500)
    p.add_argument("--ard-init-scale", type=float, default=0.10)
    p.add_argument("--ard-lambda", type=float, default=0.08)
    p.add_argument("--ard-warmup-iter", type=int, default=60)
    p.add_argument("--ard-alpha-max", type=float, default=50.0)
    p.add_argument("--ard-eps", type=float, default=1e-4)
    p.add_argument("--ard-prune-every", type=int, default=25)
    p.add_argument("--ard-prune-strength-frac", type=float, default=0.005)
    p.add_argument("--ard-prune-shrink-factor", type=float, default=0.20)
    p.add_argument("--ard-tol", type=float, default=1e-4)
    p.add_argument("--ard-diagnostic-every", type=int, default=25)

    p.add_argument("--score-normalize", choices=["component_max", "row_l1", "none"], default="component_max")
    p.add_argument("--membership-quantile", type=float, default=0.90)
    p.add_argument("--min-score", type=float, default=1e-6)
    p.add_argument("--min-group-size", type=int, default=10)
    p.add_argument("--max-group-frac", type=float, default=0.35)
    p.add_argument("--min-component-strength-frac", type=float, default=0.005)
    p.add_argument("--max-h-cosine", type=float, default=0.90)
    p.add_argument("--max-membership-jaccard", type=float, default=0.85)

    p.add_argument("--coverage-repair-topk-min", type=int, default=1)
    p.add_argument("--coverage-repair-topk-max", type=int, default=3)
    p.add_argument("--coverage-repair-close-ratio", type=float, default=0.92)

    p.add_argument("--top-features-per-group", type=int, default=128)
    p.add_argument("--include-text-in-long", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if sp is None:
        raise RuntimeError(f"scipy is required: {_SCIPY_IMPORT_ERROR}")

    output_dir = Path(args.output_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else output_dir / "ard_nmf_sae_multihot_groups"
    out_dir.mkdir(parents=True, exist_ok=True)

    matrix_path = Path(args.matrix_path).resolve() if args.matrix_path else find_cached_sparse_matrix(out_dir, args.sample_topk_features)
    column_meta_path = Path(args.selected_column_meta).resolve() if args.selected_column_meta else out_dir / "selected_column_df_idf.csv"
    if not column_meta_path.exists():
        raise FileNotFoundError(f"selected column metadata not found: {column_meta_path}")

    log(f"output_dir={output_dir}")
    log(f"out_dir={out_dir}")
    log(f"matrix_path={matrix_path}")
    log(f"column_meta_path={column_meta_path}")
    log(f"n_groups_max={args.n_groups_max}")

    x_csr = sp.load_npz(matrix_path).astype(np.float32)
    column_meta_df = pd.read_csv(column_meta_path)
    records = load_records_from_chunks(output_dir)
    if len(records) != x_csr.shape[0]:
        raise RuntimeError(f"record count {len(records)} != sparse matrix rows {x_csr.shape[0]}")
    if len(column_meta_df) != x_csr.shape[1]:
        raise RuntimeError(f"column metadata rows {len(column_meta_df)} != sparse matrix cols {x_csr.shape[1]}")

    w, h, nmf_diag, ard_component_df = run_ard_nmf(
        x_csr=x_csr,
        n_groups_max=args.n_groups_max,
        max_iter=args.ard_max_iter,
        random_state=args.seed,
        init_scale=args.ard_init_scale,
        ard_lambda=args.ard_lambda,
        ard_warmup_iter=args.ard_warmup_iter,
        ard_alpha_max=args.ard_alpha_max,
        ard_eps=args.ard_eps,
        prune_every=args.ard_prune_every,
        prune_strength_frac=args.ard_prune_strength_frac,
        prune_shrink_factor=args.ard_prune_shrink_factor,
        tol=args.ard_tol,
        diagnostic_every=args.ard_diagnostic_every,
    )

    scores = normalize_w_scores(w, mode=args.score_normalize)
    q, diag_df = compute_group_membership(
        scores=scores,
        membership_quantile=args.membership_quantile,
        min_score=args.min_score,
        min_group_size=args.min_group_size,
        max_group_frac=args.max_group_frac,
    )

    diag_df = diag_df.merge(ard_component_df, on="component", how="left", suffixes=("", "_ard"))
    weak_mask = diag_df["component_strength_frac"].fillna(0.0).to_numpy() < float(args.min_component_strength_frac)
    if np.any(weak_mask):
        weak_components = diag_df.loc[weak_mask, "component"].astype(int).tolist()
        log(f"final ARD strength gate removes {len(weak_components)} components")
        q[:, weak_components] = 0
        diag_df.loc[weak_mask, "accepted"] = False
        empty_reject = diag_df.loc[weak_mask, "reject_reason"].fillna("").eq("")
        diag_df.loc[weak_mask & empty_reject, "reject_reason"] = "ard_weak_component"

    q_before_redundancy = q.copy()
    q, diag_df = prune_redundant_groups(
        q=q,
        h=h,
        diag_df=diag_df,
        max_h_cosine=args.max_h_cosine,
        max_membership_jaccard=args.max_membership_jaccard,
    )

    q_before_repair = q.copy()
    q, repaired_mask, diag_df, coverage_report = apply_coverage_repair(
        q=q,
        scores=scores,
        diag_df=diag_df,
        records=records,
        out_dir=out_dir,
        topk_min=args.coverage_repair_topk_min,
        topk_max=args.coverage_repair_topk_max,
        close_ratio=args.coverage_repair_close_ratio,
    )

    group_ids = [format_group_id(j) for j in range(args.n_groups_max)]

    log("writing Q-matrices")
    write_q_matrices(
        out_dir=out_dir,
        records=records,
        scores=scores,
        q=q,
        group_ids=group_ids,
        repaired_mask=repaired_mask,
        q_before_repair=q_before_repair,
        include_text_in_long=args.include_text_in_long,
    )

    log("writing group features and files")
    write_group_features(
        out_dir=out_dir,
        h=h,
        column_meta_df=column_meta_df,
        diag_df=diag_df,
        top_features_per_group=args.top_features_per_group,
    )
    write_group_files(
        out_dir=out_dir,
        records=records,
        scores=scores,
        q=q,
        group_ids=group_ids,
        repaired_mask=repaired_mask,
        q_before_repair=q_before_repair,
    )
    item_summary = write_item_membership_summary(
        out_dir=out_dir,
        records=records,
        scores=scores,
        q=q,
        group_ids=group_ids,
        repaired_mask=repaired_mask,
        q_before_repair=q_before_repair,
    )

    np.savez_compressed(
        out_dir / "ard_nmf_matrices.npz",
        W=w.astype(np.float32),
        H=h.astype(np.float32),
        scores=scores.astype(np.float32),
        Q=q.astype(np.uint8),
        Q_before_repair=q_before_repair.astype(np.uint8),
        repaired_mask=repaired_mask.astype(np.uint8),
    )

    write_summary_and_report(
        out_dir=out_dir,
        args=args,
        records=records,
        column_meta_df=column_meta_df,
        diag_df=diag_df,
        nmf_diag=nmf_diag,
        h=h,
        item_summary=item_summary,
        coverage_report=coverage_report,
    )

    log("DONE rerun SAE-ARD-NMF multi-hot grouping from cached matrix")
    log(f"output={out_dir}")


if __name__ == "__main__":
    main()
