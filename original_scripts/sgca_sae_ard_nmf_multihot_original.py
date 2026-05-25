"""
SGCA SAE-ARD-NMF Multi-hot Capability Grouping
==============================================

This script implements SAE-only overlapping group discovery with an
ARD-style Non-negative Matrix Factorization (ARD-NMF). It does NOT re-run Qwen
or SAE extraction. It reads an existing SGCA output directory containing:

  <output_dir>/run_config.json
  <output_dir>/sae_vector_chunks/chunk_*.npz

It follows the same chunk/memmap read-write pattern as
`sgca_three_level_topdiff_classifier.py`:

  1. stream chunk_*.npz files;
  2. select SAE features from every view-layer block;
  3. build/reuse a selected_matrix_nxD.f32.dat memmap;
  4. convert activations into a sparse IDF-weighted item-by-feature matrix;
  5. run overcomplete ARD-NMF: X ~= W @ H with K_max components;
  6. automatically prune weak/redundant components;
  7. interpret W as a soft multi-hot item-by-group matrix;
  8. interpret H as each group's SAE feature signature.

Important constraints
---------------------
- The grouping algorithm does not use dataset labels, auto_family, human labels,
  GT labels, templates, or metadata to create groups.
- Dataset/sample/text/metadata fields are only carried into output files for
  inspection and diagnosis.
- You do NOT preset the final number of groups. You only set `--n-groups-max`,
  an overcomplete upper bound. Weak components are suppressed by ARD-style
  component penalties and final gates.
- One item can belong to multiple retained groups after thresholding W.

Typical usage
-------------
cd /home/jiangbaoyang/GitHub/QwenScope

CUDA_VISIBLE_DEVICES=0 nohup python sgca_sae_ard_nmf_multihot.py \
  --output-dir /home/jiangbaoyang/GitHub/QwenScope/sgca_results_all_layers \
  --features-per-block 512 \
  --feature-selection variance \
  --n-groups-max 256 \
  --sample-topk-features 256 \
  --df-min-count 5 \
  --df-max-frac 0.40 \
  --ard-max-iter 500 \
  --ard-warmup-iter 60 \
  --ard-lambda 0.08 \
  --membership-quantile 0.90 \
  --min-group-size 10 \
  > sgca_sae_ard_nmf_multihot.log 2>&1 &

Main outputs
------------
  <output_dir>/ard_nmf_sae_multihot_groups/
    q_matrix_soft_ard_nmf_sae.csv
    q_matrix_hard_nmf_sae.csv
    q_matrix_long_ard_nmf_sae.csv
    ard_nmf_group_summary.csv
    ard_nmf_group_features.csv
    ard_nmf_component_diagnostics.csv
    item_group_membership_summary.csv
    group_files/ard_nmf_group_XXXX.csv
    selected_sae_features_for_ard_nmf.csv
    selected_column_df_idf.csv
    ard_nmf_matrices.npz
    ARD_ARD_NMF_SAE_MULTIHOT_REPORT.md
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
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


# -----------------------------------------------------------------------------
# Basic utilities
# -----------------------------------------------------------------------------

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


def safe_name(value: str) -> str:
    value = str(value)
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_") or "unknown"


def read_records_from_chunk_data(data: Any) -> list[dict[str, Any]]:
    return [json.loads(str(x)) for x in data["records"].tolist()]


def get_chunk_paths(output_dir: Path) -> list[Path]:
    chunk_dir = output_dir / "sae_vector_chunks"
    chunks = sorted(chunk_dir.glob("chunk_*.npz"))
    if not chunks:
        raise RuntimeError(f"No chunk_*.npz found in {chunk_dir}")
    return chunks


def format_group_id(k: int) -> str:
    return f"ard_nmf_group_{k:04d}"


# -----------------------------------------------------------------------------
# SAE feature selection and selected matrix construction
# -----------------------------------------------------------------------------

def select_features_from_stats(
    mode: str,
    global_sum: np.ndarray,
    global_sumsq: np.ndarray,
    global_df: np.ndarray,
    n: int,
    count: int,
    df_min_count: int,
    df_max_frac: float,
) -> np.ndarray:
    """Select columns inside one view-layer block without using labels/metadata."""
    width = global_sum.shape[0]
    count = min(max(1, int(count)), width)

    df_min = max(1, int(df_min_count))
    df_max = max(df_min, int(math.floor(float(df_max_frac) * max(1, n))))
    valid = (global_df >= df_min) & (global_df <= df_max)

    if not np.any(valid):
        # Fall back to nonzero features if df gates are too strict.
        valid = global_df > 0
    if not np.any(valid):
        # Degenerate fallback.
        return np.arange(min(count, width), dtype=np.int64)

    if mode == "global":
        score = global_sum.copy()
    elif mode == "variance":
        mean = global_sum / max(1, n)
        var = global_sumsq / max(1, n) - mean * mean
        score = var
    elif mode == "idf_mean":
        mean = global_sum / max(1, n)
        idf = np.log((n + 1.0) / (global_df + 1.0)) + 1.0
        score = mean * idf
    elif mode == "df_mid":
        # Prefer features neither too rare nor too frequent.
        frac = global_df / max(1, n)
        score = 1.0 - np.abs(frac - 0.10)
    else:
        raise ValueError(f"Unsupported feature selection mode: {mode}")

    score = np.asarray(score, dtype=np.float64)
    score[~valid] = -np.inf
    order = np.argsort(score)[::-1]
    order = order[np.isfinite(score[order])]
    if order.size < count:
        extra = np.setdiff1d(np.where(valid)[0], order, assume_unique=False)
        order = np.concatenate([order, extra])
    return order[:count].astype(np.int64)


def streaming_select_features(
    output_dir: Path,
    layers: list[int],
    views: list[str],
    features_per_block: int,
    feature_selection: str,
    fire_threshold: float,
    df_min_count: int,
    df_max_frac: float,
) -> tuple[list[Path], list[dict[str, Any]], dict[tuple[str, int], np.ndarray], list[dict[str, Any]]]:
    """Stream chunk stats and select SAE features per view-layer block.

    This uses only SAE activations. Dataset names are not used for selection.
    """
    chunks = get_chunk_paths(output_dir)
    block_keys = [(view, int(layer)) for view in views for layer in layers]

    global_sums: dict[tuple[str, int], np.ndarray] = {}
    global_sumsq: dict[tuple[str, int], np.ndarray] = {}
    global_df: dict[tuple[str, int], np.ndarray] = {}
    global_counts: dict[tuple[str, int], int] = {}
    records_all: list[dict[str, Any]] = []

    log(f"pass 1/2: streaming SAE feature statistics from {len(chunks)} chunks")
    for ci, chunk in enumerate(chunks):
        if ci % 10 == 0 or ci == len(chunks) - 1:
            log(f"stats chunk {ci + 1}/{len(chunks)}: {chunk.name}")
        with np.load(chunk, allow_pickle=True) as data:
            records = read_records_from_chunk_data(data)
            records_all.extend(records)

            for view, layer in block_keys:
                key = f"act__{view}__layer{layer}"
                if key not in data:
                    continue
                arr = data[key].astype(np.float32)
                bkey = (view, int(layer))
                if bkey not in global_sums:
                    width = arr.shape[1]
                    global_sums[bkey] = np.zeros(width, dtype=np.float64)
                    global_sumsq[bkey] = np.zeros(width, dtype=np.float64)
                    global_df[bkey] = np.zeros(width, dtype=np.int64)
                    global_counts[bkey] = 0
                global_sums[bkey] += arr.sum(axis=0, dtype=np.float64)
                global_sumsq[bkey] += np.square(arr, dtype=np.float64).sum(axis=0, dtype=np.float64)
                global_df[bkey] += (arr > fire_threshold).sum(axis=0).astype(np.int64)
                global_counts[bkey] += arr.shape[0]

    selected: dict[tuple[str, int], np.ndarray] = {}
    column_meta: list[dict[str, Any]] = []
    global_col = 0

    for bkey in block_keys:
        if bkey not in global_sums:
            continue
        feats = select_features_from_stats(
            mode=feature_selection,
            global_sum=global_sums[bkey],
            global_sumsq=global_sumsq[bkey],
            global_df=global_df[bkey],
            n=global_counts[bkey],
            count=features_per_block,
            df_min_count=df_min_count,
            df_max_frac=df_max_frac,
        )
        selected[bkey] = feats
        view, layer = bkey
        for local_rank, f in enumerate(feats, start=1):
            df = int(global_df[bkey][int(f)])
            idf = float(np.log((global_counts[bkey] + 1.0) / (df + 1.0)) + 1.0)
            column_meta.append(
                {
                    "column": int(global_col),
                    "view": view,
                    "layer": int(layer),
                    "feature": int(f),
                    "rank_in_block": int(local_rank),
                    "block": f"{view}:layer{int(layer)}",
                    "block_feature_name": f"{view}:layer{int(layer)}:feature{int(f)}",
                    "features_per_block": int(features_per_block),
                    "selection_mode": feature_selection,
                    "df_in_block": int(df),
                    "idf_in_block": float(idf),
                }
            )
            global_col += 1

    log(f"selected blocks: {len(selected)}")
    log(f"selected total features: {len(column_meta)}")
    log(f"records: {len(records_all)}")
    return chunks, records_all, selected, column_meta


def build_selected_matrix(
    chunks: list[Path],
    selected: dict[tuple[str, int], np.ndarray],
    column_meta: list[dict[str, Any]],
    cache_dir: Path,
    use_memmap: bool,
    force_rebuild: bool,
) -> np.ndarray:
    """Build/reuse dense selected SAE matrix as memmap.

    This mirrors the read/write pattern of the three-level classifier.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    d = len(column_meta)
    matrix_path = cache_dir / f"selected_matrix_nx{d}.f32.dat"
    meta_path = cache_dir / f"selected_matrix_nx{d}.json"

    n = 0
    chunk_sizes: list[int] = []
    for c in chunks:
        with np.load(c, allow_pickle=True) as data:
            m = len(data["records"])
            n += m
            chunk_sizes.append(m)

    if matrix_path.exists() and meta_path.exists() and not force_rebuild:
        meta = read_json(meta_path)
        if int(meta.get("n", -1)) == n and int(meta.get("d", -1)) == d:
            log(f"reuse selected matrix: {matrix_path} shape=({n}, {d})")
            return np.memmap(matrix_path, dtype=np.float32, mode="r+", shape=(n, d))

    log(f"pass 2/2: building selected matrix X shape=({n}, {d}), memmap={use_memmap}")
    if use_memmap:
        x = np.memmap(matrix_path, dtype=np.float32, mode="w+", shape=(n, d))
    else:
        x = np.empty((n, d), dtype=np.float32)

    block_offsets: dict[tuple[str, int], tuple[int, int]] = {}
    col0 = 0
    for bkey, feats in selected.items():
        block_offsets[bkey] = (col0, col0 + len(feats))
        col0 += len(feats)

    row0 = 0
    for ci, chunk in enumerate(chunks):
        if ci % 10 == 0 or ci == len(chunks) - 1:
            log(f"matrix chunk {ci + 1}/{len(chunks)}: {chunk.name}")
        with np.load(chunk, allow_pickle=True) as data:
            m = chunk_sizes[ci]
            row1 = row0 + m
            for (view, layer), feats in selected.items():
                key = f"act__{view}__layer{layer}"
                if key not in data:
                    continue
                c0, c1 = block_offsets[(view, layer)]
                x[row0:row1, c0:c1] = data[key][:, feats].astype(np.float32)
            row0 = row1

    if isinstance(x, np.memmap):
        x.flush()
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"n": int(n), "d": int(d), "dtype": "float32", "path": str(matrix_path)}, f, indent=2)
    return x


# -----------------------------------------------------------------------------
# Sparse IDF matrix for NMF
# -----------------------------------------------------------------------------

def compute_selected_df(
    x: np.ndarray,
    fire_threshold: float,
    batch_size: int,
) -> np.ndarray:
    n, d = x.shape
    df = np.zeros(d, dtype=np.int64)
    log(f"computing selected-column df: shape=({n}, {d}), batch_size={batch_size}")
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        if start == 0 or end == n or (start // batch_size) % 20 == 0:
            log(f"df batch rows {start}:{end}")
        arr = np.asarray(x[start:end], dtype=np.float32)
        df += (arr > fire_threshold).sum(axis=0).astype(np.int64)
    return df


def build_sparse_idf_matrix(
    x: np.ndarray,
    column_meta: list[dict[str, Any]],
    out_dir: Path,
    fire_threshold: float,
    df_min_count: int,
    df_max_frac: float,
    sample_topk_features: int,
    row_normalize: str,
    batch_size: int,
    force_rebuild: bool,
) -> tuple[Any, pd.DataFrame]:
    """Build/reuse CSR matrix with log1p activation and IDF weighting."""
    if sp is None:
        raise RuntimeError(f"scipy is required for sparse NMF input: {_SCIPY_IMPORT_ERROR}")

    n, d = x.shape
    csr_path = out_dir / f"ard_nmf_input_n{n}_d{d}_top{sample_topk_features}.npz"
    df_path = out_dir / "selected_column_df_idf.csv"

    if csr_path.exists() and df_path.exists() and not force_rebuild:
        log(f"reuse sparse NMF input: {csr_path}")
        return sp.load_npz(csr_path), pd.read_csv(df_path)

    df = compute_selected_df(x, fire_threshold=fire_threshold, batch_size=batch_size)
    idf = np.log((n + 1.0) / (df + 1.0)) + 1.0

    df_min = max(1, int(df_min_count))
    df_max = max(df_min, int(math.floor(float(df_max_frac) * max(1, n))))
    valid = (df >= df_min) & (df <= df_max)

    meta_df = pd.DataFrame(column_meta).copy()
    meta_df["df"] = df.astype(np.int64)
    meta_df["df_frac"] = df / max(1, n)
    meta_df["idf"] = idf.astype(np.float32)
    meta_df["valid_for_nmf"] = valid
    meta_df.to_csv(df_path, index=False)

    indptr = [0]
    indices: list[np.ndarray] = []
    data_vals: list[np.ndarray] = []
    nnz_total = 0

    log(
        f"building sparse NMF matrix: df_min={df_min}, df_max={df_max}, "
        f"sample_topk_features={sample_topk_features}, row_normalize={row_normalize}"
    )
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        if start == 0 or end == n or (start // batch_size) % 20 == 0:
            log(f"sparse batch rows {start}:{end}")
        arr = np.asarray(x[start:end], dtype=np.float32)
        arr[:, ~valid] = 0.0

        for r in range(arr.shape[0]):
            row = arr[r]
            cols = np.flatnonzero(row > fire_threshold)
            if cols.size == 0:
                indptr.append(nnz_total)
                continue

            vals = np.log1p(row[cols]) * idf[cols]
            if sample_topk_features and vals.size > sample_topk_features:
                keep = np.argpartition(vals, -sample_topk_features)[-sample_topk_features:]
                cols = cols[keep]
                vals = vals[keep]

            order = np.argsort(cols)
            cols = cols[order].astype(np.int32)
            vals = vals[order].astype(np.float32)

            if row_normalize == "l1":
                denom = float(vals.sum())
                if denom > 0:
                    vals = vals / denom
            elif row_normalize == "l2":
                denom = float(np.sqrt(np.square(vals).sum()))
                if denom > 0:
                    vals = vals / denom
            elif row_normalize == "max":
                denom = float(vals.max())
                if denom > 0:
                    vals = vals / denom
            elif row_normalize == "none":
                pass
            else:
                raise ValueError(f"Unsupported row_normalize={row_normalize}")

            indices.append(cols)
            data_vals.append(vals)
            nnz_total += int(cols.size)
            indptr.append(nnz_total)

    if nnz_total == 0:
        raise RuntimeError("Sparse NMF matrix has no nonzero entries. Loosen df/fire thresholds.")

    indices_arr = np.concatenate(indices).astype(np.int32) if indices else np.zeros(0, dtype=np.int32)
    data_arr = np.concatenate(data_vals).astype(np.float32) if data_vals else np.zeros(0, dtype=np.float32)
    indptr_arr = np.asarray(indptr, dtype=np.int64)

    x_csr = sp.csr_matrix((data_arr, indices_arr, indptr_arr), shape=(n, d), dtype=np.float32)
    x_csr.eliminate_zeros()

    log(f"sparse matrix nnz={x_csr.nnz}, density={x_csr.nnz / max(1, n * d):.6f}")
    sp.save_npz(csr_path, x_csr)
    return x_csr, meta_df


# -----------------------------------------------------------------------------
# NMF and grouping
# -----------------------------------------------------------------------------


def _sparse_frobenius_norm_sq(x_csr: Any) -> float:
    return float(x_csr.multiply(x_csr).sum())


def _dense_frobenius_error_from_factors(x_csr: Any, w: np.ndarray, h: np.ndarray, x_norm_sq: float | None = None) -> float:
    """Compute ||X - W@H||_F without materializing W@H."""
    if x_norm_sq is None:
        x_norm_sq = _sparse_frobenius_norm_sq(x_csr)
    wtw = w.T @ w
    hht = h @ h.T
    wh_norm_sq = float(np.sum(wtw * hht))
    # W.T @ X = (X.T @ W).T, shape K x D
    wtx = (x_csr.T @ w).T
    cross = float(np.sum(wtx * h))
    err_sq = max(0.0, float(x_norm_sq + wh_norm_sq - 2.0 * cross))
    return float(np.sqrt(err_sq))


def _balance_components(w: np.ndarray, h: np.ndarray, eps: float = 1e-12) -> None:
    """Resolve NMF scale ambiguity so component strengths are comparable."""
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
        rows.append(
            {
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
            }
        )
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
    """ARD-style Euclidean NMF using multiplicative updates.

    This is an overcomplete NMF. The user specifies K_max, not the final K.
    Component-specific ARD penalties are increased for weak components after a
    warmup period. Weak components are then suppressed and later removed by
    quality gates. The objective is approximately:

        0.5 ||X - W H||_F^2 + 0.5 * sum_k alpha_k (||W_k||_2^2 + ||H_k||_2^2)

    where alpha_k is updated from the current component strength.
    """
    if sp is None:
        raise RuntimeError(f"scipy is required for ARD-NMF input: {_SCIPY_IMPORT_ERROR}")

    n, d = x_csr.shape
    kmax = max(1, int(n_groups_max))
    rng = np.random.default_rng(int(random_state))
    eps = 1e-10

    log(
        f"running ARD-NMF: shape=({n},{d}), K_max={kmax}, max_iter={max_iter}, "
        f"ard_lambda={ard_lambda}, warmup={ard_warmup_iter}"
    )

    # Gamma initialization gives strictly positive factors, avoiding dead starts.
    w = rng.gamma(shape=1.0, scale=float(init_scale), size=(n, kmax)).astype(np.float32)
    h = rng.gamma(shape=1.0, scale=float(init_scale), size=(kmax, d)).astype(np.float32)

    _balance_components(w, h)
    x_norm_sq = _sparse_frobenius_norm_sq(x_csr)
    last_err: float | None = None
    loss_rows: list[dict[str, Any]] = []
    last_alpha = np.zeros(kmax, dtype=np.float32)

    for it in range(1, int(max_iter) + 1):
        # Component-specific ARD penalty. Weak components get larger alpha.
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

        # W update: W *= (X H^T) / (W H H^T + alpha_k W)
        xht = x_csr @ h.T
        hht = h @ h.T
        denom_w = w @ hht
        if np.any(alpha > 0):
            denom_w += w * alpha[None, :]
        denom_w += eps
        w *= (np.asarray(xht, dtype=np.float32) / denom_w.astype(np.float32))
        np.maximum(w, eps, out=w)

        # H update: H *= (W^T X) / (W^T W H + alpha_k H)
        wtx = (x_csr.T @ w).T
        wtw = w.T @ w
        denom_h = wtw @ h
        if np.any(alpha > 0):
            denom_h += alpha[:, None] * h
        denom_h += eps
        h *= (np.asarray(wtx, dtype=np.float32) / denom_h.astype(np.float32))
        np.maximum(h, eps, out=h)

        _balance_components(w, h)

        # Optional hard suppression of clearly weak components.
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
            loss_rows.append(
                {
                    "iteration": int(it),
                    "frobenius_error": float(err),
                    "active_by_strength": int(active),
                    "relative_improvement": float(rel_improve) if rel_improve is not None else np.nan,
                    "mean_alpha": float(np.mean(last_alpha)),
                    "max_alpha": float(np.max(last_alpha)),
                }
            )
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
    log(
        f"ARD-NMF done: iter={nmf_diag['n_iter']}, "
        f"final_frobenius_error={nmf_diag['final_frobenius_error']:.6f}"
    )
    return w.astype(np.float32), h.astype(np.float32), nmf_diag, comp_diag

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
            threshold = float("inf")
            q[:, g] = 0
            rows.append(
                {
                    "component": int(g),
                    "threshold": threshold,
                    "member_count": 0,
                    "member_frac": 0.0,
                    "max_score": 0.0,
                    "mean_score": float(col.mean()),
                    "accepted": False,
                    "reject_reason": "zero_component",
                }
            )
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
        elif count > max_count:
            # Tighten threshold to cap very broad factors.
            order = np.argsort(col)[::-1]
            keep = order[:max_count]
            members[:] = False
            members[keep] = True
            count = int(members.sum())
            threshold = float(col[keep[-1]]) if keep.size else float("inf")
            reason = "capped_by_max_group_frac"

        q[:, g] = members.astype(np.uint8)
        rows.append(
            {
                "component": int(g),
                "threshold": float(threshold),
                "member_count": int(count),
                "member_frac": float(count / max(1, n)),
                "max_score": float(col.max()),
                "mean_score": float(col.mean()),
                "accepted": bool(accepted),
                "reject_reason": reason,
            }
        )

    return q, pd.DataFrame(rows)


def cosine_similarity_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)
    a_norm[a_norm == 0] = 1.0
    b_norm[b_norm == 0] = 1.0
    return (a / a_norm) @ (b / b_norm).T


def prune_redundant_groups(
    q: np.ndarray,
    scores: np.ndarray,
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
    q2[:, [g for g in range(k) if g not in keep_set]] = 0

    diag_df = diag_df.copy()
    diag_df["kept_after_redundancy_pruning"] = diag_df["component"].map(lambda x: int(x) in keep_set)
    diag_df["redundancy_reject_reason"] = diag_df["component"].map(lambda x: reject.get(int(x), ""))
    diag_df["final_member_count"] = [int(q2[:, int(g)].sum()) for g in diag_df["component"].tolist()]
    diag_df["group_id"] = diag_df["component"].map(lambda g: format_group_id(int(g)))
    return q2, diag_df


# -----------------------------------------------------------------------------
# Output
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
    include_text_in_long: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = records_base_df(records, include_text=False)
    soft_df = base.copy()
    hard_df = base.copy()

    for j, gid in enumerate(group_ids):
        soft_df[gid] = scores[:, j].astype(np.float32)
        hard_df[gid] = q[:, j].astype(np.uint8)

    soft_df.to_csv(out_dir / "q_matrix_soft_ard_nmf_sae.csv", index=False)
    hard_df.to_csv(out_dir / "q_matrix_hard_nmf_sae.csv", index=False)

    long_rows: list[dict[str, Any]] = []
    for j, gid in enumerate(group_ids):
        idx = np.where(q[:, j] > 0)[0]
        for i in idx.tolist():
            r = records[i]
            obj = {
                "run_row_id": int(r["run_row_id"]),
                "dataset": r.get("dataset"),
                "sample_id": r.get("sample_id"),
                "group_id": gid,
                "score": float(scores[i, j]),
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


def write_group_features(
    out_dir: Path,
    h: np.ndarray,
    column_meta_df: pd.DataFrame,
    diag_df: pd.DataFrame,
    top_features_per_group: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    kept_components = diag_df[diag_df["kept_after_redundancy_pruning"]]["component"].astype(int).tolist()
    for g in kept_components:
        gid = format_group_id(g)
        row = h[g]
        order = np.argsort(row)[::-1]
        order = order[row[order] > 0]
        for rank, col in enumerate(order[:top_features_per_group], start=1):
            meta = column_meta_df.iloc[int(col)].to_dict()
            rows.append(
                {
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
                }
            )
    feat_df = pd.DataFrame(rows)
    feat_df.to_csv(out_dir / "ard_nmf_group_features.csv", index=False)
    return feat_df


def write_group_files(
    out_dir: Path,
    records: list[dict[str, Any]],
    scores: np.ndarray,
    q: np.ndarray,
    group_ids: list[str],
) -> None:
    group_dir = out_dir / "group_files"
    group_dir.mkdir(parents=True, exist_ok=True)

    for j, gid in enumerate(group_ids):
        idx = np.where(q[:, j] > 0)[0]
        rows = []
        for i in idx.tolist():
            r = records[i]
            rows.append(
                {
                    "run_row_id": int(r["run_row_id"]),
                    "dataset": r.get("dataset"),
                    "sample_id": r.get("sample_id"),
                    "group_id": gid,
                    "score": float(scores[i, j]),
                    "text": str(r.get("text", "")),
                    "metadata": json.dumps(parse_json_maybe(r.get("metadata", {})), ensure_ascii=False),
                }
            )
        pd.DataFrame(rows).sort_values("score", ascending=False).to_csv(group_dir / f"{gid}.csv", index=False)


def write_item_membership_summary(
    out_dir: Path,
    records: list[dict[str, Any]],
    scores: np.ndarray,
    q: np.ndarray,
    group_ids: list[str],
) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(records):
        gids = [group_ids[j] for j in np.where(q[i] > 0)[0].tolist()]
        vals = [float(scores[i, j]) for j in np.where(q[i] > 0)[0].tolist()]
        rows.append(
            {
                "run_row_id": int(r["run_row_id"]),
                "dataset": r.get("dataset"),
                "sample_id": r.get("sample_id"),
                "num_groups": int(len(gids)),
                "groups": ";".join(gids),
                "scores": ";".join([f"{v:.6g}" for v in vals]),
            }
        )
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
) -> None:
    summary_rows = []
    for r in diag_df.itertuples():
        g = int(r.component)
        summary_rows.append(
            {
                "group_id": format_group_id(g),
                "component": g,
                "kept": bool(r.kept_after_redundancy_pruning),
                "threshold": float(r.threshold) if np.isfinite(r.threshold) else np.inf,
                "member_count": int(r.final_member_count),
                "initial_member_count": int(r.member_count),
                "member_frac": float(r.final_member_count) / max(1, len(records)),
                "max_score": float(r.max_score),
                "mean_score": float(r.mean_score),
                "reject_reason": str(r.reject_reason or ""),
                "redundancy_reject_reason": str(r.redundancy_reject_reason or ""),
                "top_blocks": top_blocks_for_component(h[g], column_meta_df, top_n=8),
                "h_l1": float(h[g].sum()),
                "h_nonzero": int((h[g] > 0).sum()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "ard_nmf_group_summary.csv", index=False)

    component_diag = diag_df.copy()
    component_diag.to_csv(out_dir / "ard_nmf_component_diagnostics.csv", index=False)

    taxonomy = {
        "method": "SAE-ARD-NMF overlapping capability candidate grouping",
        "group_semantics": "Each ARD-NMF factor is an SAE-discovered latent group; human naming/validation is still required.",
        "q_matrix": "q_matrix_soft_ard_nmf_sae.csv and q_matrix_hard_nmf_sae.csv",
        "n_groups_max": int(args.n_groups_max),
        "n_groups_kept": int(summary_df["kept"].sum()) if "kept" in summary_df else 0,
        "groups": summary_df[summary_df["kept"]][["group_id", "member_count", "top_blocks"]].to_dict(orient="records"),
    }
    with open(out_dir / "capability_taxonomy_ard_nmf_inferred.json", "w", encoding="utf-8") as f:
        json.dump(taxonomy, f, ensure_ascii=False, indent=2)

    report = out_dir / "ARD_NMF_SAE_MULTIHOT_REPORT.md"
    with open(report, "w", encoding="utf-8") as f:
        f.write("# SAE-ARD-NMF Multi-hot Capability Grouping Report\n\n")
        f.write("## Method\n\n")
        f.write(
            "This run treats the benchmark as a non-negative item-by-SAE-feature matrix. "
            "ARD-NMF decomposes the matrix into `X ≈ W H`, where `W` is a soft item-by-group "
            "matrix and `H` is a group-by-SAE-feature signature matrix. Thresholding `W` "
            "produces a multi-hot Q-matrix; one item may belong to multiple groups.\n\n"
        )
        f.write("No human labels, auto-family labels, dataset labels, GT fields, or templates are used to discover the groups. "
                "Dataset/text/metadata fields are only written for inspection after grouping.\n\n")
        f.write("## Configuration\n\n")
        f.write(f"- Samples: {len(records)}\n")
        f.write(f"- Selected SAE columns: {len(column_meta_df)}\n")
        f.write(f"- K_max groups: {args.n_groups_max}\n")
        f.write(f"- Kept groups after pruning: {int(summary_df['kept'].sum()) if 'kept' in summary_df else 0}\n")
        f.write(f"- Features per view-layer block: {args.features_per_block}\n")
        f.write(f"- Feature selection: {args.feature_selection}\n")
        f.write(f"- Sample top-k features: {args.sample_topk_features}\n")
        f.write(f"- ARD penalty lambda: {args.ard_lambda}\n")
        f.write(f"- ARD warmup iterations: {args.ard_warmup_iter}\n")
        f.write(f"- ARD-NMF iterations: {nmf_diag.get('n_iter')}\n")
        f.write(f"- Final Frobenius error: {nmf_diag.get('final_frobenius_error')}\n\n")
        f.write("## Output files\n\n")
        f.write("- `q_matrix_soft_ard_nmf_sae.csv`: soft item-by-group scores.\n")
        f.write("- `q_matrix_hard_nmf_sae.csv`: multi-hot item-by-group membership.\n")
        f.write("- `q_matrix_long_ard_nmf_sae.csv`: long-form item-group memberships.\n")
        f.write("- `ard_nmf_group_summary.csv`: group sizes and top view-layer blocks.\n")
        f.write("- `ard_nmf_group_features.csv`: top SAE features defining each group.\n")
        f.write("- `group_files/`: one CSV per group.\n")
        f.write("- `item_group_membership_summary.csv`: number and IDs of groups per item.\n\n")
        f.write("## Important interpretation\n\n")
        f.write(
            "ARD-NMF groups are SAE-discovered overlapping capability candidates, not final human-named abilities. "
            "Use the SAE feature signatures and sampled group items to name, validate, merge, or reject groups.\n"
        )

    log(f"report={report}")


# -----------------------------------------------------------------------------
# CLI / main
# -----------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SAE-only ARD-NMF multi-hot grouping for SGCA feature chunks.")

    p.add_argument("--output-dir", required=True, help="SGCA output dir with run_config.json and sae_vector_chunks/.")
    p.add_argument("--features-per-block", type=int, default=512)
    p.add_argument("--feature-selection", choices=["variance", "global", "idf_mean", "df_mid"], default="variance")

    p.add_argument("--fire-threshold", type=float, default=0.0)
    p.add_argument("--df-min-count", type=int, default=5)
    p.add_argument("--df-max-frac", type=float, default=0.40)

    p.add_argument("--sample-topk-features", type=int, default=256)
    p.add_argument("--row-normalize", choices=["l1", "l2", "max", "none"], default="l1")
    p.add_argument("--batch-size", type=int, default=1024)

    # ARD-NMF: set an overcomplete upper bound, not the final group count.
    p.add_argument("--n-groups-max", type=int, default=256, help="Overcomplete K_max. Final retained groups are determined by ARD gates.")
    p.add_argument("--ard-max-iter", type=int, default=500)
    p.add_argument("--ard-init-scale", type=float, default=0.10)
    p.add_argument("--ard-lambda", type=float, default=0.08, help="Component-wise ARD penalty strength. Larger values prune more aggressively.")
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
    p.add_argument("--min-component-strength-frac", type=float, default=0.005, help="Final ARD gate: remove components weaker than this fraction of max strength.")
    p.add_argument("--max-h-cosine", type=float, default=0.90)
    p.add_argument("--max-membership-jaccard", type=float, default=0.85)

    p.add_argument("--top-features-per-group", type=int, default=128)
    p.add_argument("--include-text-in-long", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache-dir", default="", help="Default: <output-dir>/precluster_cache_sae_ard_nmf")
    p.add_argument("--no-memmap", action="store_true")
    p.add_argument("--force-rebuild-matrix", action="store_true")
    p.add_argument("--force-rebuild-sparse", action="store_true")
    return p

def main() -> None:
    args = build_arg_parser().parse_args()

    if sp is None:
        raise RuntimeError(f"scipy is required: {_SCIPY_IMPORT_ERROR}")
    output_dir = Path(args.output_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else output_dir / "precluster_cache_sae_ard_nmf"
    cache_dir.mkdir(parents=True, exist_ok=True)

    out_dir = output_dir / "ard_nmf_sae_multihot_groups"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = read_json(output_dir / "run_config.json")
    layers = [int(x) for x in cfg["effective_layers"]]
    views = list(cfg["effective_views"])

    log(f"output_dir={output_dir}")
    log(f"out_dir={out_dir}")
    log(f"layers={len(layers)} {layers}")
    log(f"views={views}")
    log(f"features_per_block={args.features_per_block}")
    log(f"n_groups_max={args.n_groups_max}")

    chunks, records, selected, column_meta = streaming_select_features(
        output_dir=output_dir,
        layers=layers,
        views=views,
        features_per_block=args.features_per_block,
        feature_selection=args.feature_selection,
        fire_threshold=args.fire_threshold,
        df_min_count=args.df_min_count,
        df_max_frac=args.df_max_frac,
    )
    column_meta_df = pd.DataFrame(column_meta)
    column_meta_df.to_csv(out_dir / "selected_sae_features_for_ard_nmf.csv", index=False)

    x = build_selected_matrix(
        chunks=chunks,
        selected=selected,
        column_meta=column_meta,
        cache_dir=cache_dir,
        use_memmap=not args.no_memmap,
        force_rebuild=args.force_rebuild_matrix,
    )

    x_csr, column_df = build_sparse_idf_matrix(
        x=x,
        column_meta=column_meta,
        out_dir=out_dir,
        fire_threshold=args.fire_threshold,
        df_min_count=args.df_min_count,
        df_max_frac=args.df_max_frac,
        sample_topk_features=args.sample_topk_features,
        row_normalize=args.row_normalize,
        batch_size=args.batch_size,
        force_rebuild=args.force_rebuild_sparse,
    )

    # Ensure NMF and selected-feature metadata share df/idf fields.
    if "df" in column_df.columns:
        column_meta_df = column_df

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

    # Merge ARD component diagnostics and remove automatically irrelevant factors.
    diag_df = diag_df.merge(ard_component_df, on="component", how="left", suffixes=("", "_ard"))
    weak_mask = diag_df["component_strength_frac"].fillna(0.0).to_numpy() < float(args.min_component_strength_frac)
    if np.any(weak_mask):
        weak_components = diag_df.loc[weak_mask, "component"].astype(int).tolist()
        log(f"final ARD strength gate removes {len(weak_components)} components")
        q[:, weak_components] = 0
        diag_df.loc[weak_mask, "accepted"] = False
        diag_df.loc[weak_mask, "reject_reason"] = diag_df.loc[weak_mask, "reject_reason"].replace("", "ard_weak_component")
        diag_df.loc[weak_mask & diag_df["reject_reason"].isna(), "reject_reason"] = "ard_weak_component"

    q, diag_df = prune_redundant_groups(
        q=q,
        scores=scores,
        h=h,
        diag_df=diag_df,
        max_h_cosine=args.max_h_cosine,
        max_membership_jaccard=args.max_membership_jaccard,
    )
    group_ids = [format_group_id(j) for j in range(args.n_groups_max)]

    log("writing Q-matrices")
    write_q_matrices(
        out_dir=out_dir,
        records=records,
        scores=scores,
        q=q,
        group_ids=group_ids,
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
    )
    item_summary = write_item_membership_summary(
        out_dir=out_dir,
        records=records,
        scores=scores,
        q=q,
        group_ids=group_ids,
    )

    np.savez_compressed(
        out_dir / "ard_nmf_matrices.npz",
        W=w.astype(np.float32),
        H=h.astype(np.float32),
        scores=scores.astype(np.float32),
        Q=q.astype(np.uint8),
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
    )

    log("DONE SAE-ARD-NMF multi-hot grouping")
    log(f"output={out_dir}")


if __name__ == "__main__":
    main()
