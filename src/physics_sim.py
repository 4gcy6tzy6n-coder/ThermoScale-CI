"""Exact 3D particle and coarse-grained polymer physics simulators."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch


def generate_particle_configs(
    num_samples: int,
    N: int,
    seed: int,
    r_min: float = 0.88,
    base_R: float = 2.35,
    base_N: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate non-overlapping 3D particle clouds at constant number density R(N) ~ N^(1/3)."""
    rng = np.random.default_rng(seed)
    box_R = base_R * ((float(N) / float(base_N)) ** (1.0 / 3.0))
    pos = rng.uniform(-box_R, box_R, size=(num_samples, N, 3)).astype(np.float32)

    eye = np.eye(N, dtype=bool)[None, :, :]
    for _ in range(24):
        diff = pos[:, :, None, :] - pos[:, None, :, :]
        dist = np.sqrt((diff * diff).sum(axis=-1) + 1e-12)
        dist = np.where(eye, 10.0, dist)
        mask = dist < r_min
        if not np.any(mask):
            break
        push_mag = np.where(mask, (r_min + 0.02 - dist), 0.0)
        push = (push_mag[:, :, :, None] * diff / (dist[:, :, :, None] + 1e-6)).sum(axis=2)
        pos = np.clip(pos + 0.35 * push, -box_R, box_R)

    pos = pos - pos.mean(axis=1, keepdims=True)
    charges = np.zeros((num_samples, N), dtype=np.float32)
    half = N // 2
    base_q = np.array([1.0] * half + [-1.0] * (N - half), dtype=np.float32)
    for b in range(num_samples):
        q_b = base_q.copy()
        rng.shuffle(q_b)
        charges[b] = q_b
    return pos, charges


def _compute_pair_force_screened_powerlaw(
    pos: np.ndarray,
    charges: np.ndarray,
    lam_D: float,
    alpha: float,
    sigma: float = 0.85,
) -> np.ndarray:
    """Exact analytical -grad V(r) for V(r) = q_i q_j exp(-r/lam_D) / (r^2 + sigma^2)^(alpha/2)."""
    B, N, _ = pos.shape
    diff = pos[:, :, None, :] - pos[:, None, :, :]  # x_i - x_j
    r2 = (diff * diff).sum(axis=-1)
    r = np.sqrt(r2 + 1e-12)
    eye = np.eye(N, dtype=bool)[None, :, :]
    r_safe = np.where(eye, 1.0, r)
    d2 = r_safe * r_safe + sigma * sigma
    qq = charges[:, :, None] * charges[:, None, :]
    decay = np.exp(-r_safe / lam_D)
    radial_coeff = qq * decay * (
        alpha / (d2 ** (0.5 * alpha + 1.0)) + 1.0 / (lam_D * r_safe * (d2 ** (0.5 * alpha)))
    )
    radial_coeff = np.where(eye, 0.0, radial_coeff)
    forces = (radial_coeff[:, :, :, None] * diff).sum(axis=2)
    return forces.astype(np.float32)


def generate_screened_powerlaw_dataset(
    num_samples: int,
    N: int,
    seed: int,
    rho: Optional[float] = None,
    lam_D: Optional[float] = None,
    alpha: Optional[float] = None,
    sigma: float = 0.85,
) -> Dict[str, object]:
    """Generate 3D particle force dataset parameterized by non-locality rho or (lam_D, alpha)."""
    if lam_D is None or alpha is None:
        if rho is None:
            raise ValueError("Provide either rho or explicit (lam_D, alpha).")
        lam_D = float(0.45 * math.exp(4.2 * rho))
        alpha = float(3.5 - 2.5 * rho)

    pos, charges = generate_particle_configs(num_samples=num_samples, N=N, seed=seed)
    forces = _compute_pair_force_screened_powerlaw(pos, charges, lam_D=lam_D, alpha=alpha, sigma=sigma)

    # 6-dim E(3)-invariant node features: [charge, tag(4)=0, constant=1]
    feats = np.zeros((num_samples, N, 6), dtype=np.float32)
    feats[:, :, 0] = charges
    feats[:, :, 5] = 1.0

    l_null = float(np.mean(forces * forces))
    return {
        "pos": torch.from_numpy(pos),
        "node_feats": torch.from_numpy(feats),
        "forces": torch.from_numpy(forces),
        "L_null": l_null,
        "lam_D": float(lam_D),
        "alpha": float(alpha),
        "N": int(N),
    }


def generate_coulomb_allostery_dataset(
    num_samples: int,
    N: int,
    gamma_allo: float,
    seed: int,
    sigma: float = 0.85,
    min_allo_dist: float = 2.65,
) -> Dict[str, object]:
    """Blend smooth 1/r Coulomb electrostatics with sparse content-addressed conformational allostery."""
    pos, charges = generate_particle_configs(num_samples=num_samples, N=N, seed=seed)
    f_coul = _compute_pair_force_screened_powerlaw(pos, charges, lam_D=1e6, alpha=1.0, sigma=sigma)

    rng = np.random.default_rng(seed + 999)
    # 4D spherical conformational fingerprints z_i in S^3 (no binary active-site cheat!)
    # Only matching distant pairs share identical z_i == z_j; all other particles are well-separated on S^3
    conf_vecs = np.zeros((num_samples, N, 4), dtype=np.float32)
    f_allo = np.zeros((num_samples, N, 3), dtype=np.float32)

    for b in range(num_samples):
        diff = pos[b, :, None, :] - pos[b, None, :, :]
        dist = np.sqrt((diff * diff).sum(axis=-1) + 1e-12)
        used = set()
        # Sample orthogonal pair prototypes on S^3
        pair_protos = []
        for pair_idx in range(2):
            v_p = rng.normal(size=4)
            v_p /= np.linalg.norm(v_p) + 1e-8
            pair_protos.append(v_p)
            cand = dist.copy()
            for u in used:
                cand[u, :] = -1.0
                cand[:, u] = -1.0
            i_max, j_max = np.unravel_index(np.argmax(cand), cand.shape)
            best_d = float(cand[i_max, j_max])
            if best_d >= min_allo_dist:
                i_p, j_p = int(i_max), int(j_max)
                used.add(i_p)
                used.add(j_p)
                conf_vecs[b, i_p] = v_p.astype(np.float32)
                conf_vecs[b, j_p] = v_p.astype(np.float32)
                r_vec = pos[b, i_p] - pos[b, j_p]
                r_hat = r_vec / (best_d + 1e-6)
                mag = 0.8 * (best_d - 1.8)
                f_allo[b, i_p] += mag * r_hat
                f_allo[b, j_p] -= mag * r_hat
        for node_i in range(N):
            if node_i not in used:
                v_bg = rng.normal(size=4)
                v_bg /= np.linalg.norm(v_bg) + 1e-8
                while max(abs(float(np.dot(v_bg, vp))) for vp in pair_protos) > 0.65:
                    v_bg = rng.normal(size=4)
                    v_bg /= np.linalg.norm(v_bg) + 1e-8
                conf_vecs[b, node_i] = v_bg.astype(np.float32)

    rms_coul = float(np.sqrt(np.mean(f_coul * f_coul)) + 1e-8)
    rms_allo = float(np.sqrt(np.mean(f_allo * f_allo)) + 1e-8)
    f_coul_norm = f_coul / rms_coul
    f_allo_norm = f_allo / rms_allo

    w_c = math.sqrt(max(1.0 - gamma_allo, 0.0))
    w_a = math.sqrt(max(gamma_allo, 0.0))
    forces = (w_c * f_coul_norm + w_a * f_allo_norm).astype(np.float32)

    feats = np.zeros((num_samples, N, 6), dtype=np.float32)
    feats[:, :, 0] = charges
    feats[:, :, 1:5] = conf_vecs
    feats[:, :, 5] = 1.0
    l_null = float(np.mean(forces * forces))
    return {
        "pos": torch.from_numpy(pos),
        "node_feats": torch.from_numpy(feats),
        "forces": torch.from_numpy(forces),
        "L_null": l_null,
        "gamma_allo": float(gamma_allo),
        "N": int(N),
    }


def generate_polymer_dataset(
    num_samples: int,
    N: int = 28,
    regime: str = "electrostatic",
    seed: int = 0,
) -> Dict[str, object]:
    """Generate 3D folded globular polymer chains with local covalent+steric and long-range forces.

    regimes:
      - 'pure_local': short-range steric + bonded soft potential (r < 1.65)
      - 'pure_electrostatic': smooth 1/r Coulomb (sigma=1.10) over |i-j| >= 4 only
      - 'pure_allosteric': 2 distant complementary S^3 conformational pairs (|i-j| >= 8, r > 2.6) only
      - 'electrostatic': 50% local + 50% electrostatic (by RMS variance)
      - 'allosteric': 50% local + 50% allosteric (by RMS variance)
    """
    rng = np.random.default_rng(seed)
    pos = np.zeros((num_samples, N, 3), dtype=np.float32)
    charges = np.zeros((num_samples, N), dtype=np.float32)
    motifs = np.zeros((num_samples, N, 4), dtype=np.float32)

    for b in range(num_samples):
        chain = np.zeros((N, 3), dtype=np.float32)
        d_prev = rng.normal(size=3)
        d_prev /= np.linalg.norm(d_prev) + 1e-8
        for i in range(1, N):
            for _attempt in range(25):
                # Folded globular random walk biased slightly toward origin
                to_center = -0.22 * chain[i - 1]
                step = d_prev + 1.45 * rng.normal(size=3) + to_center
                step /= np.linalg.norm(step) + 1e-8
                bl = rng.normal(1.05, 0.06)
                cand = chain[i - 1] + bl * step
                if i < 2:
                    chain[i] = cand
                    d_prev = step
                    break
                dists = np.linalg.norm(chain[:i] - cand[None, :], axis=-1)
                if np.min(dists[:-1]) >= 0.88:
                    chain[i] = cand
                    d_prev = step
                    break
            else:
                chain[i] = cand
                d_prev = step
        # Soft globular relaxation + bond length maintenance
        for _ in range(10):
            diff = chain[:, None, :] - chain[None, :, :]
            dist = np.sqrt((diff * diff).sum(-1) + 1e-12)
            np.fill_diagonal(dist, 10.0)
            rep_m = dist < 0.90
            f_rep = np.where(rep_m[:, :, None], (0.92 - dist[:, :, None]) * diff / (dist[:, :, None] + 1e-6), 0.0).sum(1)
            chain = chain + 0.25 * f_rep - 0.03 * chain
            for i in range(N - 1):
                dv = chain[i + 1] - chain[i]
                d_b = np.linalg.norm(dv) + 1e-6
                corr = 0.25 * (d_b - 1.05) * (dv / d_b)
                chain[i] += corr
                chain[i + 1] -= corr
        pos[b] = chain - chain.mean(axis=0, keepdims=True)
        q_b = np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(N)], dtype=np.float32)
        rng.shuffle(q_b)
        charges[b] = q_b

    # Compute local force strictly inside r < 1.65 (short-range covalent+steric Morse-like pair kernel)
    f_local = np.zeros_like(pos)
    idx = np.arange(N)
    is_bonded = (np.abs(idx[:, None] - idx[None, :]) == 1)[None, :, :]
    for b in range(num_samples):
        chain = pos[b]
        diff = chain[:, None, :] - chain[None, :, :]
        dist = np.sqrt((diff * diff).sum(-1) + 1e-12)
        for i in range(N):
            for j in range(i + 1, N):
                r_ij = float(dist[i, j])
                if j == i + 1:
                    # Bonded spring force strictly inside r_short
                    mag = -4.5 * (r_ij - 1.05) / (r_ij + 1e-6)
                    f_b = mag * diff[i, j]
                    f_local[b, i] += f_b
                    f_local[b, j] -= f_b
                elif r_ij < 1.60:
                    # Smooth short-range steric repulsion (cosine cutoff)
                    w = 0.5 * (1.0 + math.cos(math.pi * r_ij / 1.60))
                    mag = 2.8 * w * (1.60 - r_ij) / (r_ij + 1e-6)
                    f_s = mag * diff[i, j]
                    f_local[b, i] += f_s
                    f_local[b, j] -= f_s

    # Compute smooth long-range electrostatic (|i-j| >= 4, sigma=1.10)
    nonlocal_mask = (np.abs(idx[:, None] - idx[None, :]) >= 4)[None, :, :]
    diff_all = pos[:, :, None, :] - pos[:, None, :, :]
    r2_all = (diff_all * diff_all).sum(-1) + 1.10 * 1.10
    qq_all = charges[:, :, None] * charges[:, None, :]
    coeff_e = np.where(nonlocal_mask, qq_all / (r2_all ** 1.5), 0.0)
    f_elec = (coeff_e[:, :, :, None] * diff_all).sum(axis=2).astype(np.float32)

    # Compute sparse distant allosteric site coupling (2 active pairs with |i-j| >= 8, r > 2.6)
    f_allo = np.zeros_like(pos)
    seq_sep = np.abs(idx[:, None] - idx[None, :]) >= 8
    for b in range(num_samples):
        dist = np.sqrt(((pos[b, :, None, :] - pos[b, None, :, :]) ** 2).sum(-1) + 1e-12)
        cand = np.where(seq_sep, dist, -1.0)
        used = set()
        pair_protos = []
        for tag_idx in range(2):
            v_p = rng.normal(size=4)
            v_p /= np.linalg.norm(v_p) + 1e-8
            pair_protos.append(v_p)
            c_mat = cand.copy()
            for u in used:
                c_mat[u, :] = -1.0
                c_mat[:, u] = -1.0
            i_m, j_m = np.unravel_index(np.argmax(c_mat), c_mat.shape)
            d_m = float(c_mat[i_m, j_m])
            if d_m > 2.60:
                used.add(int(i_m))
                used.add(int(j_m))
                motifs[b, i_m] = v_p.astype(np.float32)
                motifs[b, j_m] = v_p.astype(np.float32)
                r_vec = pos[b, i_m] - pos[b, j_m]
                r_hat = r_vec / (d_m + 1e-6)
                mag = 1.2 * (d_m - 2.0)
                f_allo[b, i_m] += mag * r_hat
                f_allo[b, j_m] -= mag * r_hat
        for i in range(N):
            if i not in used:
                v_bg = rng.normal(size=4)
                v_bg /= np.linalg.norm(v_bg) + 1e-8
                while max(abs(float(np.dot(v_bg, vp))) for vp in pair_protos) > 0.65:
                    v_bg = rng.normal(size=4)
                    v_bg /= np.linalg.norm(v_bg) + 1e-8
                motifs[b, i] = v_bg.astype(np.float32)

    # Standardize each component to unit RMS before mixing
    f_local_u = f_local / (np.sqrt(np.mean(f_local * f_local)) + 1e-8)
    f_elec_u = f_elec / (np.sqrt(np.mean(f_elec * f_elec)) + 1e-8)
    f_allo_u = f_allo / (np.sqrt(np.mean(f_allo * f_allo)) + 1e-8)

    if regime == "pure_local":
        forces = f_local_u
    elif regime == "pure_electrostatic":
        forces = f_elec_u
    elif regime == "pure_allosteric":
        forces = f_allo_u
    elif regime == "electrostatic":
        forces = math.sqrt(0.5) * f_local_u + math.sqrt(0.5) * f_elec_u
    elif regime == "allosteric":
        forces = math.sqrt(0.5) * f_local_u + math.sqrt(0.5) * f_allo_u
    else:
        raise ValueError(f"Unknown polymer regime: {regime}")

    forces = forces.astype(np.float32)
    seq_norm = np.linspace(-1.0, 1.0, N, dtype=np.float32)
    feats = np.zeros((num_samples, N, 8), dtype=np.float32)
    feats[:, :, 0] = charges
    # Chain coordinate + alternating parity so local message passing cleanly distinguishes covalent bonds (|i-j|=1)
    feats[:, :, 1] = seq_norm[None, :]
    feats[:, :, 2] = np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(N)], dtype=np.float32)[None, :]
    feats[:, :, 3:7] = motifs
    feats[0:, 0, 7] = 1.0
    feats[0:, -1, 7] = 1.0

    l_null = float(np.mean(forces * forces))
    return {
        "pos": torch.from_numpy(pos),
        "node_feats": torch.from_numpy(feats),
        "forces": torch.from_numpy(forces),
        "L_null": l_null,
        "regime": regime,
        "N": int(N),
    }
