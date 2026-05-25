from __future__ import annotations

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

from .utils import format_group_id, log


def _sparse_frobenius_norm_sq(x_csr: Any) -> float:
    return float(x_csr.multiply(x_csr).sum())


def _dense_frobenius_error_from_factors(x_csr: Any, w: np.ndarray, h: np.ndarray, x_norm_sq: float | None = None) -> float:
    """Compute ||X - W@H||_F without materializing W@H."""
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
    """ARD-style Euclidean NMF using multiplicative updates."""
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
