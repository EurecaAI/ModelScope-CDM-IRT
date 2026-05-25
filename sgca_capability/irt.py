from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .evaluation import point_biserial_by_item, sigmoid, write_json


@dataclass
class IRTFit:
    model: str
    theta: np.ndarray
    difficulty: np.ndarray
    discrimination: np.ndarray
    log_likelihood: float
    converged: bool
    n_iter: int


def _binary_matrix(y: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    out = y.copy().astype(float)
    mask = ~np.isnan(out)
    out[mask] = (out[mask] >= threshold).astype(float)
    return out


def _neg_loglik_1pl(params: np.ndarray, y: np.ndarray, l2: float) -> float:
    p_count, i_count = y.shape
    theta_raw = params[:p_count]
    b_raw = params[p_count:p_count + i_count]
    theta = theta_raw - theta_raw.mean()
    b = b_raw - b_raw.mean()
    eta = theta[:, None] - b[None, :]
    prob = sigmoid(eta)
    mask = ~np.isnan(y)
    yy = np.nan_to_num(y, nan=0.0)
    ll = yy * np.log(prob + 1e-12) + (1.0 - yy) * np.log(1.0 - prob + 1e-12)
    penalty = 0.5 * l2 * (float(np.sum(theta * theta)) + float(np.sum(b * b)))
    return float(-np.sum(ll[mask]) + penalty)


def _neg_loglik_2pl(params: np.ndarray, y: np.ndarray, l2: float) -> float:
    p_count, i_count = y.shape
    theta_raw = params[:p_count]
    b_raw = params[p_count:p_count + i_count]
    log_a = params[p_count + i_count:p_count + 2 * i_count]
    theta = theta_raw - theta_raw.mean()
    b = b_raw - b_raw.mean()
    a = np.exp(np.clip(log_a, -4.0, 4.0))
    eta = (theta[:, None] - b[None, :]) * a[None, :]
    prob = sigmoid(eta)
    mask = ~np.isnan(y)
    yy = np.nan_to_num(y, nan=0.0)
    ll = yy * np.log(prob + 1e-12) + (1.0 - yy) * np.log(1.0 - prob + 1e-12)
    penalty = 0.5 * l2 * (
        float(np.sum(theta * theta)) + float(np.sum(b * b)) + float(np.sum(log_a * log_a))
    )
    return float(-np.sum(ll[mask]) + penalty)


def fit_irt(y: np.ndarray, model: str = "2pl", threshold: float = 0.5, l2: float = 0.01, max_iter: int = 1000, seed: int = 42) -> IRTFit:
    y_bin = _binary_matrix(y, threshold=threshold)
    p_count, i_count = y_bin.shape
    if p_count < 3 or i_count < 3:
        raise ValueError("IRT fitting needs at least 3 respondents and 3 items for a meaningful estimate.")
    rng = np.random.default_rng(seed)
    person_mean = np.nanmean(y_bin, axis=1)
    item_mean = np.nanmean(y_bin, axis=0)
    person_mean = np.clip(np.nan_to_num(person_mean, nan=np.nanmean(y_bin)), 1e-3, 1 - 1e-3)
    item_mean = np.clip(np.nan_to_num(item_mean, nan=np.nanmean(y_bin)), 1e-3, 1 - 1e-3)
    theta0 = np.log(person_mean / (1 - person_mean))
    b0 = -np.log(item_mean / (1 - item_mean))
    theta0 += rng.normal(0, 0.01, size=theta0.shape)
    b0 += rng.normal(0, 0.01, size=b0.shape)

    if model.lower() == "1pl":
        x0 = np.concatenate([theta0, b0])
        res = minimize(_neg_loglik_1pl, x0, args=(y_bin, l2), method="L-BFGS-B", options={"maxiter": max_iter})
        params = res.x
        theta = params[:p_count]
        b = params[p_count:p_count + i_count]
        theta = theta - theta.mean()
        b = b - b.mean()
        a = np.ones(i_count, dtype=float)
    elif model.lower() == "2pl":
        x0 = np.concatenate([theta0, b0, np.zeros(i_count, dtype=float)])
        bounds = [(None, None)] * (p_count + i_count) + [(-4.0, 4.0)] * i_count
        res = minimize(_neg_loglik_2pl, x0, args=(y_bin, l2), method="L-BFGS-B", bounds=bounds, options={"maxiter": max_iter})
        params = res.x
        theta = params[:p_count]
        b = params[p_count:p_count + i_count]
        log_a = params[p_count + i_count:p_count + 2 * i_count]
        theta = theta - theta.mean()
        b = b - b.mean()
        a = np.exp(np.clip(log_a, -4.0, 4.0))
    else:
        raise ValueError("model must be '1pl' or '2pl'.")

    if model.lower() == "1pl":
        nll = _neg_loglik_1pl(np.concatenate([theta, b]), y_bin, l2=0.0)
    else:
        nll = _neg_loglik_2pl(np.concatenate([theta, b, np.log(a)]), y_bin, l2=0.0)
    return IRTFit(model=model.lower(), theta=theta, difficulty=b, discrimination=a, log_likelihood=-float(nll), converged=bool(res.success), n_iter=int(getattr(res, "nit", -1)))


def write_irt_outputs(
    out_dir: str | Path,
    fit: IRTFit,
    y: np.ndarray,
    person_ids: list[str],
    item_ids: list[str],
    q_arr: np.ndarray | None = None,
    group_cols: list[str] | None = None,
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    y_bin = _binary_matrix(y)
    item_mean = np.nanmean(y_bin, axis=0)
    item_missing = np.isnan(y).mean(axis=0)
    item_total_corr = point_biserial_by_item(y_bin)
    p0 = sigmoid(fit.discrimination * (0.0 - fit.difficulty))
    fisher0 = fit.discrimination ** 2 * p0 * (1.0 - p0)

    item_df = pd.DataFrame({
        "item_id": item_ids,
        "irt_model": fit.model,
        "difficulty_b": fit.difficulty,
        "discrimination_a": fit.discrimination,
        "mean_correct": item_mean,
        "missing_rate": item_missing,
        "item_total_corr": item_total_corr,
        "fisher_info_theta0": fisher0,
    })
    if q_arr is not None and group_cols is not None:
        item_df["num_q_attributes"] = q_arr.sum(axis=1).astype(int)
        item_df["q_attributes"] = [";".join([group_cols[k] for k in np.where(row > 0)[0]]) for row in q_arr]
    item_df.to_csv(out / "irt_item_parameters.csv", index=False)

    ability_df = pd.DataFrame({"respondent_id": person_ids, "theta": fit.theta, "mean_score": np.nanmean(y_bin, axis=1)})
    ability_df.to_csv(out / "irt_respondent_abilities.csv", index=False)

    n_obs = int(np.sum(~np.isnan(y_bin)))
    n_params = len(fit.theta) + len(fit.difficulty) + (len(fit.discrimination) if fit.model == "2pl" else 0)
    summary = {
        "model": fit.model,
        "n_respondents": len(person_ids),
        "n_items": len(item_ids),
        "n_observed_responses": n_obs,
        "log_likelihood": fit.log_likelihood,
        "aic": float(2 * n_params - 2 * fit.log_likelihood),
        "bic": float(np.log(max(1, n_obs)) * n_params - 2 * fit.log_likelihood),
        "converged": fit.converged,
        "n_iter": fit.n_iter,
        "mean_discrimination": float(np.mean(fit.discrimination)),
        "median_discrimination": float(np.median(fit.discrimination)),
        "mean_abs_difficulty": float(np.mean(np.abs(fit.difficulty))),
    }
    write_json(out / "irt_summary.json", summary)

    with open(out / "IRT_REPORT.md", "w", encoding="utf-8") as f:
        f.write("# IRT Item Analysis Report\n\n")
        f.write(f"- Model: {fit.model.upper()}\n")
        f.write(f"- Respondents: {len(person_ids)}\n")
        f.write(f"- Items: {len(item_ids)}\n")
        f.write(f"- Observed responses: {n_obs}\n")
        f.write(f"- Log-likelihood: {fit.log_likelihood:.4f}\n")
        f.write(f"- Converged: {fit.converged}\n\n")
        f.write("## Main outputs\n\n")
        f.write("- `irt_item_parameters.csv`: item difficulty, discrimination, item-total correlation, and Fisher information.\n")
        f.write("- `irt_respondent_abilities.csv`: estimated respondent/model ability scores.\n")
        f.write("- `irt_summary.json`: model-level fit summary.\n")
