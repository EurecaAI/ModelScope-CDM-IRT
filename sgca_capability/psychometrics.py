from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .cdm import fit_cdm, write_cdm_outputs
from .evaluation import align_q_to_items, infer_group_columns, load_q_matrix, load_responses, make_response_matrix, write_json
from .irt import fit_irt, write_irt_outputs
from .utils import log


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="CDM/IRT post-hoc analysis for generated benchmark items.")
    p.add_argument("--q-matrix", required=True, help="Hard Q-matrix CSV, usually q_matrix_hard_nmf_sae.csv.")
    p.add_argument("--responses", required=True, help="Long response CSV with respondent_id,item_id,score by default.")
    p.add_argument("--out-dir", required=True, help="Output directory for psychometric analysis.")
    p.add_argument("--analysis", choices=["irt", "cdm", "all"], default="all")

    p.add_argument("--q-item-col", default="run_row_id", help="Item id column in Q-matrix.")
    p.add_argument("--response-respondent-col", default="respondent_id")
    p.add_argument("--response-item-col", default="item_id")
    p.add_argument("--response-score-col", default="score")
    p.add_argument("--binarize-threshold", type=float, default=0.5)
    p.add_argument("--group-prefix", default="ard_nmf_group_")
    p.add_argument("--group-cols", default="", help="Comma-separated Q-matrix group columns. Default: infer by prefix.")

    p.add_argument("--irt-model", choices=["1pl", "2pl"], default="2pl")
    p.add_argument("--irt-l2", type=float, default=0.01)
    p.add_argument("--irt-max-iter", type=int, default=1000)

    p.add_argument("--cdm-model", choices=["dina", "dino"], default="dina")
    p.add_argument("--cdm-max-attributes", type=int, default=12, help="CDM enumerates 2^K latent classes. Keep K small.")
    p.add_argument("--cdm-min-items-per-attribute", type=int, default=1)
    p.add_argument("--cdm-max-iter", type=int, default=500)
    p.add_argument("--cdm-tol", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    return p


def _select_cdm_attributes(q_df: pd.DataFrame, group_cols: list[str], max_attributes: int, min_items: int) -> list[str]:
    counts = q_df[group_cols].fillna(0).astype(int).sum(axis=0).sort_values(ascending=False)
    counts = counts[counts >= int(min_items)]
    selected = counts.head(int(max_attributes)).index.tolist()
    if not selected:
        raise ValueError("No CDM attributes selected. Lower --cdm-min-items-per-attribute or check Q-matrix.")
    return selected


def run_psychometrics(args: argparse.Namespace) -> Path:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    group_cols_arg = [x.strip() for x in args.group_cols.split(",") if x.strip()] or None
    q_df, group_cols = load_q_matrix(
        args.q_matrix,
        item_col=args.q_item_col,
        group_prefix=args.group_prefix,
        group_cols=group_cols_arg,
        keep_only_nonempty=True,
    )
    responses = load_responses(
        args.responses,
        respondent_col=args.response_respondent_col,
        item_col=args.response_item_col,
        score_col=args.response_score_col,
        binarize_threshold=args.binarize_threshold,
    )

    q_item_ids = q_df[args.q_item_col].astype(str).tolist()
    y, person_ids, item_ids = make_response_matrix(responses, item_ids=q_item_ids)
    # Drop items that have no observed response.
    obs_item_mask = ~np.all(np.isnan(y), axis=0)
    if not np.any(obs_item_mask):
        raise ValueError("No response items overlap with Q-matrix items. Check item id columns.")
    y = y[:, obs_item_mask]
    item_ids = [item_ids[i] for i, ok in enumerate(obs_item_mask) if ok]
    q_arr_all = align_q_to_items(q_df, args.q_item_col, group_cols, item_ids)

    manifest = {
        "q_matrix": str(Path(args.q_matrix).resolve()),
        "responses": str(Path(args.responses).resolve()),
        "analysis": args.analysis,
        "n_respondents": len(person_ids),
        "n_items_with_responses": len(item_ids),
        "n_q_attributes": len(group_cols),
    }

    if args.analysis in {"irt", "all"}:
        log("fitting IRT")
        irt_out = out_dir / "irt"
        fit = fit_irt(
            y=y,
            model=args.irt_model,
            threshold=args.binarize_threshold,
            l2=args.irt_l2,
            max_iter=args.irt_max_iter,
            seed=args.seed,
        )
        write_irt_outputs(irt_out, fit, y, person_ids, item_ids, q_arr=q_arr_all, group_cols=group_cols)
        manifest["irt_out_dir"] = str(irt_out)

    if args.analysis in {"cdm", "all"}:
        log("fitting CDM")
        cdm_group_cols = _select_cdm_attributes(q_df, group_cols, args.cdm_max_attributes, args.cdm_min_items_per_attribute)
        q_arr_cdm = align_q_to_items(q_df, args.q_item_col, cdm_group_cols, item_ids)
        # CDM needs at least one attribute per item. All-zero items are retained with ideal response=1 by implementation,
        # but that is usually not meaningful; flag them in manifest.
        zero_q_items = [item_ids[i] for i in np.where(q_arr_cdm.sum(axis=1) == 0)[0].tolist()]
        cdm_out = out_dir / "cdm"
        fit = fit_cdm(
            y=y,
            q=q_arr_cdm,
            model=args.cdm_model,
            threshold=args.binarize_threshold,
            max_iter=args.cdm_max_iter,
            tol=args.cdm_tol,
        )
        write_cdm_outputs(cdm_out, fit, y, q_arr_cdm, person_ids, item_ids, cdm_group_cols)
        manifest["cdm_out_dir"] = str(cdm_out)
        manifest["cdm_attributes_used"] = cdm_group_cols
        manifest["cdm_all_zero_q_items"] = zero_q_items[:100]
        manifest["cdm_all_zero_q_items_count"] = len(zero_q_items)

    write_json(out_dir / "psychometrics_manifest.json", manifest)
    log(f"DONE psychometrics: {out_dir}")
    return out_dir


def main() -> None:
    args = build_arg_parser().parse_args()
    run_psychometrics(args)


if __name__ == "__main__":
    main()
