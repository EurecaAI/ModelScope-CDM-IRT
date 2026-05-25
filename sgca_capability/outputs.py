from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .utils import format_group_id, parse_json_maybe, log


def records_base_df(records: list[dict[str, Any]], include_text: bool = False) -> pd.DataFrame:
    rows = []
    for idx, r in enumerate(records):
        row = {
            "run_row_id": int(r.get("run_row_id", idx)),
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
    repaired_mask: np.ndarray | None = None,
    q_before_repair: np.ndarray | None = None,
    include_text_in_long: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = records_base_df(records, include_text=False)
    soft_values = pd.DataFrame(scores.astype(np.float32), columns=group_ids)
    hard_values = pd.DataFrame(q.astype(np.uint8), columns=group_ids)
    soft_df = pd.concat([base, soft_values], axis=1)
    hard_df = pd.concat([base, hard_values], axis=1)

    soft_df.to_csv(out_dir / "q_matrix_soft_ard_nmf_sae.csv", index=False)
    hard_df.to_csv(out_dir / "q_matrix_hard_nmf_sae.csv", index=False)

    if repaired_mask is None:
        repaired_mask = np.zeros(q.shape[0], dtype=bool)
    if q_before_repair is None:
        q_before_repair = q.copy()

    long_rows: list[dict[str, Any]] = []
    for j, gid in enumerate(group_ids):
        idx = np.where(q[:, j] > 0)[0]
        for i in idx.tolist():
            r = records[i] if i < len(records) else {"run_row_id": i}
            repaired_assignment = bool(repaired_mask[i] and q_before_repair[i, j] == 0)
            obj = {
                "run_row_id": int(r.get("run_row_id", i)),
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
    repaired_mask: np.ndarray | None = None,
    q_before_repair: np.ndarray | None = None,
) -> None:
    group_dir = out_dir / "group_files"
    group_dir.mkdir(parents=True, exist_ok=True)
    if repaired_mask is None:
        repaired_mask = np.zeros(q.shape[0], dtype=bool)
    if q_before_repair is None:
        q_before_repair = q.copy()

    for j, gid in enumerate(group_ids):
        idx = np.where(q[:, j] > 0)[0]
        rows = []
        for i in idx.tolist():
            r = records[i] if i < len(records) else {"run_row_id": i}
            repaired_assignment = bool(repaired_mask[i] and q_before_repair[i, j] == 0)
            rows.append({
                "run_row_id": int(r.get("run_row_id", i)),
                "dataset": r.get("dataset"),
                "sample_id": r.get("sample_id"),
                "group_id": gid,
                "score": float(scores[i, j]),
                "membership_source": "coverage_repair" if repaired_assignment else "threshold",
                "text": str(r.get("text", "")),
                "metadata": json.dumps(parse_json_maybe(r.get("metadata", {})), ensure_ascii=False),
            })
        columns = ["run_row_id", "dataset", "sample_id", "group_id", "score", "membership_source", "text", "metadata"]
        if rows:
            pd.DataFrame(rows).sort_values("score", ascending=False).to_csv(group_dir / f"{gid}.csv", index=False)
        else:
            pd.DataFrame(columns=columns).to_csv(group_dir / f"{gid}.csv", index=False)


def write_item_membership_summary(
    out_dir: Path,
    records: list[dict[str, Any]],
    scores: np.ndarray,
    q: np.ndarray,
    group_ids: list[str],
    repaired_mask: np.ndarray | None = None,
    q_before_repair: np.ndarray | None = None,
) -> pd.DataFrame:
    if repaired_mask is None:
        repaired_mask = np.zeros(q.shape[0], dtype=bool)
    if q_before_repair is None:
        q_before_repair = q.copy()

    rows = []
    for i, r in enumerate(records):
        js = np.where(q[i] > 0)[0].tolist()
        gids = [group_ids[j] for j in js]
        vals = [float(scores[i, j]) for j in js]
        sources = ["coverage_repair" if bool(repaired_mask[i] and q_before_repair[i, j] == 0) else "threshold" for j in js]
        rows.append({
            "run_row_id": int(r.get("run_row_id", i)),
            "dataset": r.get("dataset"),
            "sample_id": r.get("sample_id"),
            "num_groups": int(len(gids)),
            "coverage_repaired": bool(repaired_mask[i]),
            "groups": ";".join(gids),
            "scores": ";".join([f"{v:.6g}" for v in vals]),
            "membership_sources": ";".join(sources),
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
    coverage_report: dict[str, Any] | None = None,
) -> None:
    summary_rows = []
    for r in diag_df.itertuples():
        g = int(r.component)
        final_member_count = int(getattr(r, "final_member_count", 0))
        threshold = float(r.threshold) if np.isfinite(r.threshold) else np.inf
        summary_rows.append({
            "group_id": format_group_id(g),
            "component": g,
            "kept": bool(getattr(r, "kept_after_redundancy_pruning", False)),
            "threshold": threshold,
            "member_count": final_member_count,
            "initial_member_count": int(getattr(r, "member_count", 0)),
            "member_frac": float(final_member_count) / max(1, len(records)),
            "max_score": float(getattr(r, "max_score", 0.0)),
            "mean_score": float(getattr(r, "mean_score", 0.0)),
            "reject_reason": str(getattr(r, "reject_reason", "") or ""),
            "redundancy_reject_reason": str(getattr(r, "redundancy_reject_reason", "") or ""),
            "coverage_repair_added_count": int(getattr(r, "coverage_repair_added_count", 0)),
            "top_blocks": top_blocks_for_component(h[g], column_meta_df, top_n=8),
            "h_l1": float(h[g].sum()),
            "h_nonzero": int((h[g] > 0).sum()),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "ard_nmf_group_summary.csv", index=False)
    diag_df.to_csv(out_dir / "ard_nmf_component_diagnostics.csv", index=False)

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
        f.write("## Configuration\n\n")
        f.write(f"- Samples: {len(records)}\n")
        f.write(f"- Selected SAE columns: {len(column_meta_df)}\n")
        f.write(f"- K_max groups: {args.n_groups_max}\n")
        f.write(f"- Kept groups after pruning: {int(summary_df['kept'].sum()) if 'kept' in summary_df else 0}\n")
        f.write(f"- Feature selection: {getattr(args, 'feature_selection', 'cached')}\n")
        f.write(f"- Sample top-k features: {getattr(args, 'sample_topk_features', 'cached')}\n")
        f.write(f"- ARD penalty lambda: {args.ard_lambda}\n")
        f.write(f"- ARD warmup iterations: {args.ard_warmup_iter}\n")
        f.write(f"- ARD-NMF iterations: {nmf_diag.get('n_iter')}\n")
        f.write(f"- Final Frobenius error: {nmf_diag.get('final_frobenius_error')}\n")
        if coverage_report is not None:
            f.write(f"- Coverage repair unassigned before: {coverage_report.get('unassigned_before')}\n")
            f.write(f"- Coverage repair unassigned after: {coverage_report.get('unassigned_after')}\n")
        f.write("\n## Output files\n\n")
        f.write("- `q_matrix_soft_ard_nmf_sae.csv`: soft item-by-group scores.\n")
        f.write("- `q_matrix_hard_nmf_sae.csv`: multi-hot item-by-group membership.\n")
        f.write("- `q_matrix_long_ard_nmf_sae.csv`: long-form item-group memberships.\n")
        f.write("- `ard_nmf_group_summary.csv`: group sizes and top view-layer blocks.\n")
        f.write("- `ard_nmf_group_features.csv`: top SAE features defining each group.\n")
        f.write("- `coverage_repair_audit.csv`: low-confidence repair assignments, when any.\n")
        f.write("\n## Interpretation\n\n")
        f.write(
            "ARD-NMF groups are SAE-discovered overlapping capability candidates, not final human-named abilities. "
            "Use the SAE feature signatures and sampled group items to name, validate, merge, or reject groups.\n"
        )
    log(f"report={report}")
