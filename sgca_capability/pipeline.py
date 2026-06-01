from __future__ import annotations

import argparse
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

from .features import build_selected_matrix, build_sparse_idf_matrix, streaming_select_features
from .grouping import apply_coverage_repair, compute_group_membership, normalize_w_scores, prune_redundant_groups
from .nmf import run_ard_nmf
from .outputs import (
    write_group_features,
    write_group_files,
    write_item_membership_summary,
    write_q_matrices,
    write_summary_and_report,
)
from .utils import find_cached_sparse_matrix, format_group_id, load_records_from_chunks, log, read_json


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SAE-only ARD-NMF multi-hot capability grouping.")
    p.add_argument("--output-dir", required=True, help="SGCA output dir with run_config.json and sae_vector_chunks/.")
    p.add_argument("--mode", choices=["full", "rerun-cached"], default="full")

    p.add_argument("--features-per-block", type=int, default=512)
    p.add_argument("--feature-selection", choices=["variance", "global", "idf_mean", "df_mid"], default="variance")
    p.add_argument("--fire-threshold", type=float, default=0.0)
    p.add_argument("--df-min-count", type=int, default=5)
    p.add_argument("--df-max-frac", type=float, default=0.40)
    p.add_argument("--sample-topk-features", type=int, default=256)
    p.add_argument("--row-normalize", choices=["l1", "l2", "max", "none"], default="l1")
    p.add_argument("--batch-size", type=int, default=1024)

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

    p.add_argument("--coverage-repair", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--coverage-repair-topk-min", type=int, default=1)
    p.add_argument("--coverage-repair-topk-max", type=int, default=3)
    p.add_argument("--coverage-repair-close-ratio", type=float, default=0.92)

    p.add_argument("--top-features-per-group", type=int, default=128)
    p.add_argument("--include-text-in-long", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cache-dir", default="", help="Default: <output-dir>/precluster_cache_sae_ard_nmf")
    p.add_argument("--matrix-path", default="", help="rerun-cached only: exact cached sparse matrix path. Default: auto-detect in <out-dir>.")
    p.add_argument("--out-dir", default="", help="Default: <output-dir>/ard_nmf_sae_multihot_groups")
    p.add_argument("--selected-column-meta", default="", help="rerun-cached only: Default: <out-dir>/selected_column_df_idf.csv")
    p.add_argument("--no-memmap", action="store_true")
    p.add_argument("--force-rebuild-matrix", action="store_true")
    p.add_argument("--force-rebuild-sparse", action="store_true")
    return p


def _build_or_load_sparse(args: argparse.Namespace, output_dir: Path, out_dir: Path) -> tuple[Any, pd.DataFrame, list[dict[str, Any]]]:
    if sp is None:
        raise RuntimeError(f"scipy is required: {_SCIPY_IMPORT_ERROR}")

    if args.mode == "rerun-cached":
        matrix_path = Path(args.matrix_path).resolve() if args.matrix_path else find_cached_sparse_matrix(out_dir, sample_topk_features=args.sample_topk_features)
        column_meta_path = Path(args.selected_column_meta).resolve() if args.selected_column_meta else out_dir / "selected_column_df_idf.csv"
        if not column_meta_path.exists():
            raise FileNotFoundError(f"selected column metadata not found: {column_meta_path}")
        log(f"loading cached sparse matrix: {matrix_path}")
        log(f"loading selected column metadata: {column_meta_path}")
        x_csr = sp.load_npz(matrix_path).astype(np.float32)
        column_meta_df = pd.read_csv(column_meta_path)
        records = load_records_from_chunks(output_dir)
        if len(records) != x_csr.shape[0]:
            raise RuntimeError(f"record count {len(records)} != sparse matrix rows {x_csr.shape[0]}")
        if len(column_meta_df) != x_csr.shape[1]:
            raise RuntimeError(f"column metadata rows {len(column_meta_df)} != sparse matrix cols {x_csr.shape[1]}")
        return x_csr, column_meta_df, records

    cfg = read_json(output_dir / "run_config.json")
    layers = [int(x) for x in cfg["effective_layers"]]
    views = list(cfg["effective_views"])

    log(f"layers={len(layers)} {layers}")
    log(f"views={views}")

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
    out_dir.mkdir(parents=True, exist_ok=True)
    column_meta_df.to_csv(out_dir / "selected_sae_features_for_ard_nmf.csv", index=False)

    cache_dir = Path(args.cache_dir).resolve() if args.cache_dir else output_dir / "precluster_cache_sae_ard_nmf"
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
    return x_csr, column_df, records


def run_pipeline(args: argparse.Namespace) -> Path:
    output_dir = Path(args.output_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else output_dir / "ard_nmf_sae_multihot_groups"
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"output_dir={output_dir}")
    log(f"out_dir={out_dir}")
    log(f"mode={args.mode}")
    log(f"n_groups_max={args.n_groups_max}")

    x_csr, column_meta_df, records = _build_or_load_sparse(args, output_dir, out_dir)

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
        diag_df.loc[weak_mask, "reject_reason"] = diag_df.loc[weak_mask, "reject_reason"].replace("", "ard_weak_component")
        diag_df.loc[weak_mask & diag_df["reject_reason"].isna(), "reject_reason"] = "ard_weak_component"

    q_before_repair, diag_df = prune_redundant_groups(
        q=q,
        h=h,
        diag_df=diag_df,
        max_h_cosine=args.max_h_cosine,
        max_membership_jaccard=args.max_membership_jaccard,
    )

    repaired_mask = np.zeros(q_before_repair.shape[0], dtype=bool)
    coverage_report = None
    q_final = q_before_repair
    if args.coverage_repair:
        q_final, repaired_mask, diag_df, coverage_report = apply_coverage_repair(
            q=q_before_repair,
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
        q=q_final,
        group_ids=group_ids,
        repaired_mask=repaired_mask,
        q_before_repair=q_before_repair,
        include_text_in_long=args.include_text_in_long,
    )

    log("writing group features and files")
    write_group_features(out_dir=out_dir, h=h, column_meta_df=column_meta_df, diag_df=diag_df, top_features_per_group=args.top_features_per_group)
    write_group_files(out_dir=out_dir, records=records, scores=scores, q=q_final, group_ids=group_ids, repaired_mask=repaired_mask, q_before_repair=q_before_repair)
    item_summary = write_item_membership_summary(out_dir=out_dir, records=records, scores=scores, q=q_final, group_ids=group_ids, repaired_mask=repaired_mask, q_before_repair=q_before_repair)

    np.savez_compressed(
        out_dir / "ard_nmf_matrices.npz",
        W=w.astype(np.float32),
        H=h.astype(np.float32),
        scores=scores.astype(np.float32),
        Q=q_final.astype(np.uint8),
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

    log("DONE SAE-ARD-NMF multi-hot grouping")
    log(f"output={out_dir}")
    return out_dir


def main() -> None:
    args = build_arg_parser().parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
