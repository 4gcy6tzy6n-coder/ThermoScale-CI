"""Variational free energy, crossover geometry, 3-anchor/N-scaling forecasting, FDT, and statistics."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def compute_free_energy(
    L_tilde: np.ndarray,
    C: np.ndarray,
    lam: float,
    T: float = 0.06,
) -> Dict[str, object]:
    """Compute exact Eq. (1) free energy F_k = L_tilde_k + lam * C_k and Boltzmann observables."""
    L_arr = np.asarray(L_tilde, dtype=np.float64)
    C_arr = np.asarray(C, dtype=np.float64)
    F_k = L_arr + float(lam) * C_arr
    winner = int(np.argmin(F_k))
    if T <= 1e-9:
        p_star = np.zeros_like(F_k)
        p_star[winner] = 1.0
        H = 0.0
    else:
        logits = -(F_k - np.min(F_k)) / float(T)
        exps = np.exp(np.clip(logits, -60.0, 0.0))
        p_star = exps / np.sum(exps)
        H = float(-np.sum(p_star * np.log(np.clip(p_star, 1e-15, 1.0))))
    mean_C = float(np.sum(p_star * C_arr))
    var_C = float(np.sum(p_star * ((C_arr - mean_C) ** 2)))
    chi_fdt = float(var_C / float(T)) if T > 1e-9 else 0.0
    F_total = float(np.sum(p_star * F_k) - float(T) * H)
    return {
        "F_k": F_k,
        "p_star": p_star,
        "winner": winner,
        "F_min": float(F_k[winner]),
        "F_total": F_total,
        "entropy": H,
        "mean_C": mean_C,
        "var_C": var_C,
        "chi_fdt": chi_fdt,
    }


def solve_crossover_boundaries(
    L_tilde: np.ndarray,
    C: np.ndarray,
    lam_max: float = 5.0,
) -> Dict[str, object]:
    """Find exact piecewise-linear lower envelope winners and crossover prices lambda*_ij."""
    L_arr = np.asarray(L_tilde, dtype=np.float64)
    C_arr = np.asarray(C, dtype=np.float64)
    K = len(L_arr)

    # Sort candidates by descending cost (slope) so lambda increases monotonically along envelope
    order = np.argsort(-C_arr, kind="mergesort")
    hull: List[int] = []
    cross_lams: List[float] = []

    for idx in order:
        while hull:
            prev = hull[-1]
            denom = C_arr[prev] - C_arr[idx]
            if abs(denom) < 1e-12:
                # Same cost: keep lower loss
                if L_arr[idx] < L_arr[prev]:
                    hull.pop()
                    if cross_lams:
                        cross_lams.pop()
                    continue
                else:
                    break
            lam_cross = (L_arr[idx] - L_arr[prev]) / denom
            if cross_lams and lam_cross <= cross_lams[-1]:
                hull.pop()
                cross_lams.pop()
            else:
                hull.append(int(idx))
                cross_lams.append(float(lam_cross))
                break
        if not hull:
            hull.append(int(idx))

    # Build positive-lambda segments [0, lam_max]
    segments = []
    bounds = [0.0] + [x for x in cross_lams if x > 0.0] + [lam_max]
    # Re-evaluate winner on midpoints of candidate breakpoints for exact numerical safety
    all_pts = sorted(set([0.0] + [float(x) for x in cross_lams if 0.0 < x < lam_max] + [lam_max]))
    for a, b in zip(all_pts[:-1], all_pts[1:]):
        if b - a < 1e-9:
            continue
        mid = 0.5 * (a + b)
        w = int(np.argmin(L_arr + mid * C_arr))
        if segments and segments[-1]["winner"] == w:
            segments[-1]["lam_end"] = float(b)
        else:
            segments.append({"winner": w, "lam_start": float(a), "lam_end": float(b)})

    crossovers = [seg["lam_start"] for seg in segments[1:]]
    return {"segments": segments, "crossovers": crossovers, "num_phases": len(segments)}


def fit_3anchor_interpolator(
    anchor_rhos: Sequence[float],
    anchor_L_tilde: np.ndarray,
) -> Callable[[float], np.ndarray]:
    """Fit exact 3-anchor quadratic interpolator L_tilde_k(rho) across rho in [0, 1].

    anchor_L_tilde has shape [3, K] corresponding to 3 anchor regimes (e.g., [0.0, 0.5, 1.0]).
    """
    x = np.asarray(anchor_rhos, dtype=np.float64)
    Y = np.asarray(anchor_L_tilde, dtype=np.float64)  # [3, K]
    if x.shape[0] != 3:
        raise ValueError(f"Expected 3 anchors, got {x.shape[0]}.")
    # Exact polynomial degree-2 fit per operator
    V = np.vstack([x * x, x, np.ones_like(x)]).T  # [3, 3]
    coeffs = np.linalg.solve(V, Y)  # [3, K]

    def predict(rho: float) -> np.ndarray:
        vec = np.array([rho * rho, rho, 1.0], dtype=np.float64)
        pred = vec @ coeffs
        return np.maximum(pred, 1e-5)

    return predict


def fit_n_scaling_extrapolator(
    N_train: Sequence[int],
    L_train: np.ndarray,
) -> Callable[[int], np.ndarray]:
    """Fit asymptotic 1/N loss scaling L_tilde_k(rho, N) = a_k(rho) + b_k(rho)/N from small N.

    L_train has shape [2, R, K] for two calibration sizes (e.g., N in {16, 24}).
    """
    N_arr = np.asarray(N_train, dtype=np.float64)
    if len(N_arr) != 2:
        raise ValueError("Expected 2 training sizes N_train for 2-point 1/N calibration.")
    inv_N0, inv_N1 = 1.0 / N_arr[0], 1.0 / N_arr[1]
    L0 = np.asarray(L_train[0], dtype=np.float64)
    L1 = np.asarray(L_train[1], dtype=np.float64)
    slope_b = (L1 - L0) / (inv_N1 - inv_N0)
    intercept_a = L0 - slope_b * inv_N0
    # Bound predicted loss safely within a physical range so noisy slopes never extrapolate below 0
    floor = np.minimum(L0, L1) * 0.45

    def predict_for_N(N_target: int) -> np.ndarray:
        pred = intercept_a + slope_b / float(N_target)
        return np.maximum(pred, floor)

    return predict_for_N


def mcnemar_exact_p(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> float:
    """Exact two-sided McNemar test on paired binary cell correctness indicators."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n10 = int(np.sum(a & (~b)))
    n01 = int(np.sum((~a) & b))
    total = n10 + n01
    if total == 0:
        return 1.0
    res = stats.binomtest(min(n10, n01), n=total, p=0.5, alternative="two-sided")
    return float(res.pvalue)


def evaluate_phase_agreement(
    pred_winners: Sequence[int],
    true_winners: Sequence[int],
    pred_logits_mat: np.ndarray,
    true_F_mat: np.ndarray,
    num_ops: int,
    n_perm: int = 10000,
    seed: int = 0,
) -> Dict[str, float]:
    """Compute cell-wise agreement, binomial p, r_bar_cell, r_pool, and block-permutation p."""
    pred_w = np.asarray(pred_winners, dtype=int)
    true_w = np.asarray(true_winners, dtype=int)
    n_cells = int(len(true_w))
    n_match = int(np.sum(pred_w == true_w))
    agreement = float(n_match) / float(max(n_cells, 1))
    binom_p = float(stats.binomtest(n_match, n=n_cells, p=1.0 / float(num_ops), alternative="greater").pvalue)

    logits_c = np.asarray(pred_logits_mat, dtype=np.float64)
    logits_c = logits_c - logits_c.mean(axis=1, keepdims=True)
    negF_c = -np.asarray(true_F_mat, dtype=np.float64)
    negF_c = negF_c - negF_c.mean(axis=1, keepdims=True)

    cell_rs: List[float] = []
    for c in range(n_cells):
        x = logits_c[c]
        y = negF_c[c]
        sx, sy = float(np.std(x)), float(np.std(y))
        if sx > 1e-12 and sy > 1e-12:
            cell_rs.append(float(np.corrcoef(x, y)[0, 1]))
        else:
            cell_rs.append(0.0)
    r_bar_cell = float(np.mean(cell_rs))

    x_pool = logits_c.reshape(-1)
    y_pool = negF_c.reshape(-1)
    if float(np.std(x_pool)) > 1e-12 and float(np.std(y_pool)) > 1e-12:
        r_pool = float(np.corrcoef(x_pool, y_pool)[0, 1])
    else:
        r_pool = 0.0

    # Block-permutation p-value preserving cell structure
    rng = np.random.default_rng(seed)
    denom = float(np.linalg.norm(x_pool) * np.linalg.norm(y_pool)) + 1e-15
    obs_num = float(np.dot(x_pool, y_pool))
    ge_count = 0
    if denom > 1e-12:
        for _ in range(n_perm):
            perm_idx = np.array([rng.permutation(num_ops) for _ in range(n_cells)])
            x_perm = np.take_along_axis(logits_c, perm_idx, axis=1).reshape(-1)
            if float(np.dot(x_perm, y_pool)) >= obs_num - 1e-12:
                ge_count += 1
        p_perm = float(ge_count + 1) / float(n_perm + 1)
    else:
        p_perm = 1.0

    return {
        "n_match": n_match,
        "n_cells": n_cells,
        "agreement": agreement,
        "binomial_p": binom_p,
        "r_bar_cell": r_bar_cell,
        "r_pool": r_pool,
        "p_perm": p_perm,
    }
