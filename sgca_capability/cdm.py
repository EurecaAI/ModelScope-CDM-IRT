from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import write_json


@dataclass
class CDMFit:
    model: str
    pi: np.ndarray
    states: np.ndarray
    slip: np.ndarray
    guess: np.ndarray
    posterior: np.ndarray
    log_likelihood: float
    n_iter: int
    converged: bool


def _binary_matrix(y: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    out = y.copy().astype(float)
    mask = ~np.isnan(out)
    out[mask] = (out[mask] >= threshold).astype(float)
    return out


def enumerate_states(k: int) -> np.ndarray:
    if k <= 0:
        raise ValueError("CDM requires at least one attribute.")
    return np.asarray(list(product([0, 1], repeat=k)), dtype=np.int8)


def ideal_response(states: np.ndarray, q: np.ndarray, model: str) -> np.ndarray:
    # states: C x K, q: J x K -> eta: C x J
    q = (q > 0).astype(np.int8)
    if model.lower() == "dina":
        # mastered all required attributes; items with all-zero q are treated as requiring none -> eta=1.
        missing = (states[:, None, :] < q[None, :, :]) & (q[None, :, :] > 0)
        return (~missing.any(axis=2)).astype(np.float64)
    if model.lower() == "dino":
        required = q.sum(axis=1)
        overlap = (states[:, None, :] * q[None, :, :]).sum(axis=2)
        eta = (overlap > 0).astype(np.float64)
        eta[:, required == 0] = 1.0
        return eta
    raise ValueError("model must be 'dina' or 'dino'.")


def _logsumexp(a: np.ndarray, axis: int = 1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True) + 1e-300), axis=axis)


def fit_cdm(
    y: np.ndarray,
    q: np.ndarray,
    model: str = "dina",
    threshold: float = 0.5,
    max_iter: int = 500,
    tol: float = 1e-5,
    min_prob: float = 1e-4,
) -> CDMFit:
    y_bin = _binary_matrix(y, threshold=threshold)
    p_count, j_count = y_bin.shape
    if q.shape[0] != j_count:
        raise ValueError(f"Q rows ({q.shape[0]}) must match number of items ({j_count}).")
    k = q.shape[1]
    if k > 15:
        raise ValueError(
            f"CDM enumerates 2^K mastery states; K={k} is too large. "
            "Use --max-attributes or pass a reduced Q-matrix."
        )
    states = enumerate_states(k)
    c_count = states.shape[0]
    eta = ideal_response(states, q, model=model)
    mask = ~np.isnan(y_bin)
    yy = np.nan_to_num(y_bin, nan=0.0)

    pi = np.ones(c_count, dtype=float) / c_count
    slip = np.full(j_count, 0.2, dtype=float)
    guess = np.full(j_count, 0.2, dtype=float)
    last_ll = -np.inf
    posterior = np.ones((p_count, c_count), dtype=float) / c_count
    converged = False

    for it in range(1, int(max_iter) + 1):
        prob_cj = eta * (1.0 - slip[None, :]) + (1.0 - eta) * guess[None, :]
        prob_cj = np.clip(prob_cj, min_prob, 1.0 - min_prob)
        log_prob_cj = np.log(prob_cj)
        log_1m_prob_cj = np.log(1.0 - prob_cj)

        log_post = np.log(pi + 1e-300)[None, :].repeat(p_count, axis=0)
        for p in range(p_count):
            obs = mask[p]
            if not np.any(obs):
                continue
            log_post[p] += (yy[p, obs][None, :] * log_prob_cj[:, obs] + (1.0 - yy[p, obs][None, :]) * log_1m_prob_cj[:, obs]).sum(axis=1)
        log_norm = _logsumexp(log_post, axis=1)
        ll = float(np.sum(log_norm))
        posterior = np.exp(log_post - log_norm[:, None])

        pi = posterior.mean(axis=0)
        pi = np.clip(pi, 1e-12, None)
        pi = pi / pi.sum()

        # M-step for slip and guess with expected counts.
        for j in range(j_count):
            obs = mask[:, j]
            if obs.sum() == 0:
                continue
            weights = posterior[obs]
            yj = yy[obs, j]
            eta_j = eta[:, j]
            master_w = weights * eta_j[None, :]
            nonmaster_w = weights * (1.0 - eta_j[None, :])
            denom_master = float(master_w.sum())
            denom_nonmaster = float(nonmaster_w.sum())
            if denom_master > 0:
                # slip = P(incorrect | ideal response = 1)
                slip[j] = float((master_w * (1.0 - yj[:, None])).sum() / denom_master)
            if denom_nonmaster > 0:
                # guess = P(correct | ideal response = 0)
                guess[j] = float((nonmaster_w * yj[:, None]).sum() / denom_nonmaster)
        slip = np.clip(slip, min_prob, 1.0 - min_prob)
        guess = np.clip(guess, min_prob, 1.0 - min_prob)

        if abs(ll - last_ll) < float(tol):
            converged = True
            last_ll = ll
            break
        last_ll = ll

    return CDMFit(model=model.lower(), pi=pi, states=states, slip=slip, guess=guess, posterior=posterior, log_likelihood=last_ll, n_iter=it, converged=converged)


def write_cdm_outputs(
    out_dir: str | Path,
    fit: CDMFit,
    y: np.ndarray,
    q: np.ndarray,
    person_ids: list[str],
    item_ids: list[str],
    group_cols: list[str],
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    y_bin = _binary_matrix(y)
    eta = ideal_response(fit.states, q, model=fit.model)
    class_mastery_rate = fit.pi @ fit.states
    expected_eta = fit.pi @ eta
    item_df = pd.DataFrame({
        "item_id": item_ids,
        "cdm_model": fit.model,
        "slip": fit.slip,
        "guess": fit.guess,
        "one_minus_slip": 1.0 - fit.slip,
        "guess_minus_slip_risk": fit.guess - fit.slip,
        "mean_correct": np.nanmean(y_bin, axis=0),
        "expected_ideal_mastery_rate": expected_eta,
        "num_q_attributes": q.sum(axis=1).astype(int),
        "q_attributes": [";".join([group_cols[k] for k in np.where(row > 0)[0]]) for row in q],
    })
    item_df.to_csv(out / "cdm_item_parameters.csv", index=False)

    mastery_prob = fit.posterior @ fit.states
    mastery_df = pd.DataFrame(mastery_prob, columns=group_cols)
    mastery_df.insert(0, "respondent_id", person_ids)
    mastery_df.to_csv(out / "cdm_respondent_mastery_probabilities.csv", index=False)

    attr_df = pd.DataFrame({
        "attribute": group_cols,
        "population_mastery_rate": class_mastery_rate,
        "q_item_count": q.sum(axis=0).astype(int),
    })
    attr_df.to_csv(out / "cdm_attribute_summary.csv", index=False)

    state_df = pd.DataFrame(fit.states, columns=group_cols)
    state_df.insert(0, "class_id", np.arange(fit.states.shape[0]))
    state_df["prior_probability"] = fit.pi
    state_df.to_csv(out / "cdm_latent_classes.csv", index=False)

    n_obs = int(np.sum(~np.isnan(y_bin)))
    n_params = len(fit.pi) - 1 + 2 * len(item_ids)
    summary = {
        "model": fit.model,
        "n_respondents": len(person_ids),
        "n_items": len(item_ids),
        "n_attributes": len(group_cols),
        "n_latent_classes": int(fit.states.shape[0]),
        "n_observed_responses": n_obs,
        "log_likelihood": fit.log_likelihood,
        "aic": float(2 * n_params - 2 * fit.log_likelihood),
        "bic": float(np.log(max(1, n_obs)) * n_params - 2 * fit.log_likelihood),
        "converged": fit.converged,
        "n_iter": fit.n_iter,
        "mean_slip": float(np.mean(fit.slip)),
        "mean_guess": float(np.mean(fit.guess)),
    }
    write_json(out / "cdm_summary.json", summary)

    with open(out / "CDM_REPORT.md", "w", encoding="utf-8") as f:
        f.write("# CDM Diagnostic Analysis Report\n\n")
        f.write(f"- Model: {fit.model.upper()}\n")
        f.write(f"- Respondents: {len(person_ids)}\n")
        f.write(f"- Items: {len(item_ids)}\n")
        f.write(f"- Attributes: {len(group_cols)}\n")
        f.write(f"- Latent classes: {fit.states.shape[0]}\n")
        f.write(f"- Log-likelihood: {fit.log_likelihood:.4f}\n")
        f.write(f"- Converged: {fit.converged}\n\n")
        f.write("## Main outputs\n\n")
        f.write("- `cdm_item_parameters.csv`: item slip/guess and Q-attribute coverage.\n")
        f.write("- `cdm_respondent_mastery_probabilities.csv`: respondent/model mastery probabilities for each attribute.\n")
        f.write("- `cdm_attribute_summary.csv`: population mastery rate and number of items per attribute.\n")
        f.write("- `cdm_latent_classes.csv`: estimated latent mastery class prior probabilities.\n")
