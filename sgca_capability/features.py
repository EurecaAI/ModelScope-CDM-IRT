from __future__ import annotations

import json
import math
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

from .utils import get_chunk_paths, log, read_json, read_records_from_chunk_data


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
        valid = global_df > 0
    if not np.any(valid):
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
    """Stream chunk stats and select SAE features per view-layer block."""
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
    """Build/reuse dense selected SAE matrix as memmap."""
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

    log(f"pass 2/2: building selected matrix U shape=({n}, {d}), memmap={use_memmap}")
    if use_memmap:
        x = np.memmap(matrix_path, dtype=np.float32, mode="w+", shape=(n, d))
    else:
        x = np.zeros((n, d), dtype=np.float32)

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


def compute_selected_df(x: np.ndarray, fire_threshold: float, batch_size: int) -> np.ndarray:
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
    out_dir.mkdir(parents=True, exist_ok=True)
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
        arr = np.asarray(x[start:end], dtype=np.float32).copy()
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
