"""Geometric primitives, sparse neighbor graphs, and E(3)-equivariant reciprocal shells."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


class GaussianRBF(nn.Module):
    """Smooth Gaussian radial basis expansion over scalar distances."""

    def __init__(self, num_rbf: int = 16, r_min: float = 0.0, r_max: float = 4.5) -> None:
        super().__init__()
        self.num_rbf = num_rbf
        self.r_min = r_min
        self.r_max = r_max
        centers = torch.linspace(r_min, r_max, num_rbf)
        step = max(float(centers[1] - centers[0]), 1e-4) if num_rbf > 1 else 1.0
        gamma = 0.5 / (step * step)
        self.register_buffer("centers", centers)
        self.register_buffer("gamma", torch.tensor(gamma, dtype=torch.float32))

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        diff = r.unsqueeze(-1) - self.centers
        return torch.exp(-self.gamma * (diff * diff))


def cosine_cutoff(r: torch.Tensor, r_cut: float) -> torch.Tensor:
    """Smooth C^1 cosine cutoff envelope vanishing for r >= r_cut."""
    mask = (r < r_cut).to(r.dtype)
    return 0.5 * (1.0 + torch.cos(math.pi * (r / r_cut).clamp(max=1.0))) * mask


@torch.no_grad()
def compute_principal_frame(pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute centered coordinates, PCA frame [B, 3, 3], and invariant radius [B].

    Note: torch.linalg.eigh is not natively implemented on PyTorch 2.11 MPS, so the
    tiny [B, 3, 3] covariance eigendecomposition is executed on CPU and transferred back.
    """
    pos_centered = pos - pos.mean(dim=1, keepdim=True)
    n_nodes = max(pos.shape[1], 1)
    cov = torch.bmm(pos_centered.transpose(1, 2), pos_centered) / float(n_nodes)
    # Symmetrize explicitly and run eigh on CPU for MPS compatibility
    cov_cpu = 0.5 * (cov + cov.transpose(-1, -2)).detach().cpu().to(torch.float64)
    _, eigvecs_cpu = torch.linalg.eigh(cov_cpu)
    u_frame = eigvecs_cpu.to(dtype=pos.dtype, device=pos.device)
    r_bound = pos_centered.norm(dim=-1).amax(dim=-1).clamp_min(1e-4)
    return pos_centered, u_frame, r_bound


def build_cubic_ewald_shells(
    kmax2: int = 18,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build canonical half-space reciprocal integer vectors grouped by isotropic |n|^2 shell.

    Canonical half-space condition: (nx > 0) or (nx == 0 and ny > 0) or (nx == 0 and ny == 0 and nz > 0).
    Combined with even/odd parity of cos(k.r) and k*sin(k.r) and shared per-shell isotropic weights,
    rotating k_m by the PCA frame U preserves exact O(3) invariance/equivariance under sign flips and reflections.
    """
    kmax = int(math.isqrt(kmax2))
    vecs = []
    n2_list = []
    for nx in range(-kmax, kmax + 1):
        for ny in range(-kmax, kmax + 1):
            for nz in range(-kmax, kmax + 1):
                n2 = nx * nx + ny * ny + nz * nz
                if 0 < n2 <= kmax2:
                    if (nx > 0) or (nx == 0 and ny > 0) or (nx == 0 and ny == 0 and nz > 0):
                        vecs.append((nx, ny, nz))
                        n2_list.append(n2)
    unique_n2 = sorted(set(n2_list))
    n2_to_shell = {n2: idx for idx, n2 in enumerate(unique_n2)}
    shell_idx = [n2_to_shell[n2] for n2 in n2_list]

    n_vec_t = torch.tensor(vecs, dtype=torch.float32, device=device)
    shell_idx_t = torch.tensor(shell_idx, dtype=torch.long, device=device)
    shell_n2_t = torch.tensor(unique_n2, dtype=torch.float32, device=device)
    return n_vec_t, shell_idx_t, shell_n2_t


@torch.no_grad()
def build_sparse_radius_graph(
    pos: torch.Tensor,
    r_cut: float,
    pair_dist: Optional[torch.Tensor] = None,
    pair_dir: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """Build batched sparse directed edge lists (0 < r_ij < r_cut) flattened over B*N nodes."""
    B, N, _ = pos.shape
    if pair_dist is None or pair_dir is None:
        diff = pos.unsqueeze(2) - pos.unsqueeze(1)  # r_i - r_j
        dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12)
        pair_dir = diff / dist.unsqueeze(-1).clamp_min(1e-6)
        pair_dist = dist

    eye = torch.eye(N, dtype=torch.bool, device=pos.device).unsqueeze(0)
    mask = (pair_dist < r_cut) & (~eye)
    b_idx, dst_local, src_local = mask.nonzero(as_tuple=True)

    dst = b_idx * N + dst_local
    src = b_idx * N + src_local
    r_ij = pair_dist[b_idx, dst_local, src_local]
    r_hat = pair_dir[b_idx, dst_local, src_local]
    w_cut = cosine_cutoff(r_ij, r_cut)
    mean_deg = float(dst.numel()) / float(max(B * N, 1))
    return {
        "src": src,
        "dst": dst,
        "r_ij": r_ij,
        "r_hat": r_hat,
        "w_cut": w_cut,
        "mean_deg": mean_deg,
        "num_edges": int(dst.numel()),
    }


@torch.no_grad()
def precompute_geometry_cache(
    pos: torch.Tensor,
    r_short: float = 1.75,
    r_mid: float = 2.40,
    kmax2: int = 18,
    ewald_shells: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Dict[str, object]:
    """Precompute shared pairwise, sparse-radius, and reciprocal geometry cache once per batch."""
    B, N, _ = pos.shape
    diff = pos.unsqueeze(2) - pos.unsqueeze(1)  # x_i - x_j, [B, N, N, 3]
    pair_dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12)
    pair_dir = diff / pair_dist.unsqueeze(-1).clamp_min(1e-6)
    eye = torch.eye(N, dtype=torch.bool, device=pos.device).unsqueeze(0)
    pair_mask = ~eye

    short_edges = build_sparse_radius_graph(pos, r_short, pair_dist=pair_dist, pair_dir=pair_dir)
    mid_edges = build_sparse_radius_graph(pos, r_mid, pair_dist=pair_dist, pair_dir=pair_dir)
    pos_centered, u_frame, r_bound = compute_principal_frame(pos)

    if ewald_shells is None:
        n_vec, shell_idx, shell_n2 = build_cubic_ewald_shells(kmax2=kmax2, device=pos.device)
    else:
        n_vec, shell_idx, shell_n2 = ewald_shells
        if n_vec.device != pos.device:
            n_vec = n_vec.to(pos.device)
            shell_idx = shell_idx.to(pos.device)
            shell_n2 = shell_n2.to(pos.device)

    return {
        "B": B,
        "N": N,
        "r_short": r_short,
        "r_mid": r_mid,
        "pos_centered": pos_centered,
        "u_frame": u_frame,
        "r_bound": r_bound,
        "pair_dist": pair_dist,
        "pair_dir": pair_dir,
        "pair_mask": pair_mask,
        "short_edges": short_edges,
        "mid_edges": mid_edges,
        "mean_deg_short": short_edges["mean_deg"],
        "mean_deg_mid": mid_edges["mean_deg"],
        "ewald_n_vec": n_vec,
        "ewald_shell_idx": shell_idx,
        "ewald_shell_n2": shell_n2,
    }
