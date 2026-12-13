"""Conservative E(3)-invariant potential heads (F = -grad E), solid-harmonic Ewald, NVE Verlet, and real-molecule search."""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .geometry import GaussianRBF
from .operators import OP_NAMES_3D, SafeLayerNorm, _mlp

# Unit conversions for kcal/mol, Angstrom, femtosecond, amu
ACCEL_CONV = 4.184e-4  # (Angstrom / fs^2) per (kcal / (mol * Angstrom * amu))
K_TO_KCAL = 1.0 / ACCEL_CONV  # 0.5 * sum(m * v^2) * K_TO_KCAL -> kcal/mol
KB_KCAL = 1.987204259e-3  # kcal / (mol * K)


def poly_c2_cutoff(r: torch.Tensor, r_cut: float) -> torch.Tensor:
    """Smooth C^2 quintic polynomial cutoff vanishing with 0, 1st, 2nd derivatives at r_cut."""
    u = (r / r_cut).clamp(0.0, 1.0)
    w = 1.0 - 10.0 * (u ** 3) + 15.0 * (u ** 4) - 6.0 * (u ** 5)
    return torch.where(r < r_cut, w, torch.zeros_like(w))


def build_diff_geometry(
    pos: torch.Tensor,
    r_short: float = 2.6,
    r_mid: float = 4.2,
) -> Dict[str, object]:
    """Differentiable pairwise & sparse-radius geometry cache for conservative F = -grad E."""
    B, N, _ = pos.shape
    diff = pos.unsqueeze(2) - pos.unsqueeze(1)  # x_i - x_j, [B, N, N, 3]
    eye = torch.eye(N, dtype=torch.bool, device=pos.device).unsqueeze(0)
    r2 = (diff * diff).sum(dim=-1)
    r2_safe = torch.where(eye, torch.ones_like(r2), r2)
    pair_dist = torch.where(eye, torch.zeros_like(r2), torch.sqrt(r2_safe + 1e-12))
    denom = torch.where(eye, torch.ones_like(pair_dist), pair_dist).clamp_min(1e-6).unsqueeze(-1)
    pair_dir = diff / denom  # zero on diagonal because diff == 0 there

    def _edges(r_cut: float) -> Dict[str, object]:
        with torch.no_grad():
            mask = (pair_dist.detach() < r_cut) & (~eye)
            b_idx, dst_local, src_local = mask.nonzero(as_tuple=True)
            mean_deg = float(dst_local.numel()) / float(max(B * N, 1))
        dst = b_idx * N + dst_local
        src = b_idx * N + src_local
        r_ij = pair_dist[b_idx, dst_local, src_local]
        r_hat = pair_dir[b_idx, dst_local, src_local]
        w_cut = poly_c2_cutoff(r_ij, r_cut)
        return {
            "src": src,
            "dst": dst,
            "r_ij": r_ij,
            "r_hat": r_hat,
            "w_cut": w_cut,
            "mean_deg": mean_deg,
            "num_edges": int(dst.numel()),
        }

    pos_centered = pos - pos.mean(dim=1, keepdim=True)
    short_edges = _edges(r_short)
    mid_edges = _edges(r_mid)
    return {
        "B": B,
        "N": N,
        "r_short": r_short,
        "r_mid": r_mid,
        "pos_centered": pos_centered,
        "pair_dist": pair_dist,
        "pair_dir": pair_dir,
        "pair_mask": ~eye,
        "short_edges": short_edges,
        "mid_edges": mid_edges,
        "mean_deg_short": short_edges["mean_deg"],
        "mean_deg_mid": mid_edges["mean_deg"],
    }


class MultiScaleRBF(nn.Module):
    """Geometric multi-scale radial basis covering stiff covalent bonds and diffuse nonbonded shells."""

    def __init__(self, num_rbf: int = 24, r_min: float = 0.5, r_max: float = 4.4) -> None:
        super().__init__()
        self.num_rbf = num_rbf
        self.r_min = r_min
        self.r_max = r_max
        centers = torch.tensor(np.geomspace(r_min, r_max, num_rbf), dtype=torch.float32)
        diffs = torch.diff(centers)
        widths = torch.cat([diffs[:1], 0.5 * (diffs[:-1] + diffs[1:]), diffs[-1:]]).clamp_min(0.10)
        self.register_buffer("centers", centers)
        self.register_buffer("gamma", 0.5 / (widths * widths))

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        diff = r.unsqueeze(-1) - self.centers
        return torch.exp(-self.gamma * (diff * diff))


class ConservativeShortMPNN3D(nn.Module):
    """Sparse local C^2-cutoff MPNN with O(3)-invariant 3-body directional norms."""

    def __init__(self, hidden_dim: int, num_rbf: int = 20, r_short: float = 2.6, vec_dim: int = 12) -> None:
        super().__init__()
        self.vec_dim = vec_dim
        self.norm = SafeLayerNorm(hidden_dim)
        half_d = max(hidden_dim // 2, 16)
        self.rbf = MultiScaleRBF(num_rbf=num_rbf, r_min=0.5, r_max=r_short + 0.2)
        self.edge_mlp = _mlp(2 * hidden_dim + num_rbf, half_d, half_d)
        self.vec_mlp = nn.Linear(half_d, vec_dim)
        self.node_mlp = _mlp(hidden_dim + half_d + vec_dim, hidden_dim, hidden_dim)
        self.pair_e_mlp = _mlp(half_d, half_d // 2, 1)

    def forward(
        self, h: torch.Tensor, geom: Dict[str, object]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, d = h.shape
        edges = geom["short_edges"]
        if int(edges["num_edges"]) == 0:
            return torch.zeros_like(h), torch.zeros(B, device=h.device, dtype=h.dtype)

        h_n = self.norm(h).reshape(B * N, d)
        src = edges["src"]
        dst = edges["dst"]
        r_ij = edges["r_ij"]
        r_hat = edges["r_hat"]
        w_cut = edges["w_cut"].unsqueeze(-1)

        msg = w_cut * self.edge_mlp(torch.cat([h_n[dst], h_n[src], self.rbf(r_ij)], dim=-1))
        agg = torch.zeros(B * N, msg.shape[-1], device=h.device, dtype=h.dtype).index_add(0, dst, msg)

        # Invariant 3-body directional moments: sum_c || sum_j w_ij phi_c(msg) r_hat_ij ||^2
        vec_w = w_cut * self.vec_mlp(msg)  # [E, dv]
        vec_edge = vec_w.unsqueeze(-1) * r_hat.unsqueeze(1)  # [E, dv, 3]
        vec_agg = torch.zeros(B * N, self.vec_dim, 3, device=h.device, dtype=h.dtype).index_add(0, dst, vec_edge)
        vec_inv = (vec_agg * vec_agg).sum(dim=-1)  # [B*N, dv]

        dh = self.node_mlp(torch.cat([h_n, agg, vec_inv], dim=-1)).view(B, N, d)

        e_edge = (w_cut * self.pair_e_mlp(msg)).squeeze(-1)  # [E]
        e_node = torch.zeros(B * N, device=h.device, dtype=h.dtype).index_add(0, dst, e_edge)
        dE = 0.5 * e_node.view(B, N).sum(dim=-1)
        return dh, dE


class ConservativeMultiHop3D(nn.Module):
    """Two-hop C^2-cutoff directional message passing capturing 1-3 angles, 1-4 torsions, and H-bonds."""

    def __init__(self, hidden_dim: int, num_rbf: int = 24, r_mid: float = 4.2, vec_dim: int = 12) -> None:
        super().__init__()
        self.vec_dim = vec_dim
        self.norm1 = SafeLayerNorm(hidden_dim)
        self.norm2 = SafeLayerNorm(hidden_dim)
        half_d = max(hidden_dim // 2, 16)
        self.rbf = MultiScaleRBF(num_rbf=num_rbf, r_min=0.5, r_max=r_mid + 0.2)
        self.edge_mlp1 = _mlp(2 * hidden_dim + num_rbf, half_d, half_d)
        self.vec_mlp1 = nn.Linear(half_d, vec_dim)
        self.node_mlp1 = _mlp(hidden_dim + half_d + vec_dim, hidden_dim, hidden_dim)
        self.pair_e1 = _mlp(half_d, half_d // 2, 1)

        # Hop 2: edge distance + invariant directional contractions across neighbors
        self.edge_mlp2 = _mlp(2 * hidden_dim + num_rbf + 2, half_d, half_d)
        self.node_mlp2 = _mlp(hidden_dim + half_d + 2, hidden_dim, hidden_dim)
        self.pair_e2 = _mlp(half_d, half_d // 2, 1)

    def forward(
        self, h: torch.Tensor, geom: Dict[str, object]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, d = h.shape
        edges = geom["mid_edges"]
        if int(edges["num_edges"]) == 0:
            return torch.zeros_like(h), torch.zeros(B, device=h.device, dtype=h.dtype)

        src = edges["src"]
        dst = edges["dst"]
        r_ij = edges["r_ij"]
        r_hat = edges["r_hat"]
        w_cut = edges["w_cut"].unsqueeze(-1)
        rbf_e = self.rbf(r_ij)

        # Hop 1
        h1_in = self.norm1(h).reshape(B * N, d)
        msg1 = w_cut * self.edge_mlp1(torch.cat([h1_in[dst], h1_in[src], rbf_e], dim=-1))
        agg1 = torch.zeros(B * N, msg1.shape[-1], device=h.device, dtype=h.dtype).index_add(0, dst, msg1)
        vec_edge1 = (w_cut * self.vec_mlp1(msg1)).unsqueeze(-1) * r_hat.unsqueeze(1)
        u1 = torch.zeros(B * N, self.vec_dim, 3, device=h.device, dtype=h.dtype).index_add(0, dst, vec_edge1)
        u1_norm2 = (u1 * u1).sum(dim=-1)
        h1 = h1_in + self.node_mlp1(torch.cat([h1_in, agg1, u1_norm2], dim=-1))
        e1_node = torch.zeros(B * N, device=h.device, dtype=h.dtype).index_add(
            0, dst, (w_cut * self.pair_e1(msg1)).squeeze(-1)
        )

        # Hop 2 with explicit pair RBF + geometric inner-product invariants (captures torsions/H-bond geometry)
        h2_in = self.norm2(h1).reshape(B * N, d)
        dot_uu = (u1[dst] * u1[src]).sum(dim=(1, 2), keepdim=False).unsqueeze(-1) / float(self.vec_dim)
        dot_ur = (u1[src].mean(dim=1) * r_hat).sum(dim=-1, keepdim=True)
        msg2 = w_cut * self.edge_mlp2(torch.cat([h2_in[dst], h2_in[src], rbf_e, dot_uu, dot_ur], dim=-1))
        agg2 = torch.zeros(B * N, msg2.shape[-1], device=h.device, dtype=h.dtype).index_add(0, dst, msg2)
        geom_inv = w_cut * torch.cat([dot_uu, dot_ur], dim=-1)
        geom_agg = torch.zeros(B * N, 2, device=h.device, dtype=h.dtype).index_add(0, dst, geom_inv)
        dh = self.node_mlp2(torch.cat([h2_in, agg2, geom_agg], dim=-1)).view(B, N, d)

        e2_edge = (w_cut * self.pair_e2(msg2)).squeeze(-1)
        e2_node = torch.zeros(B * N, device=h.device, dtype=h.dtype).index_add(0, dst, e2_edge)
        dE = 0.5 * (e1_node + e2_node).view(B, N).sum(dim=-1)
        return dh, dE


class ConservativeSpectralEwald3D(nn.Module):
    """O(N M) exact O(3)-invariant Solid-Harmonic Spherical-Bessel Multipole Ewald (l=0,1,2).

    Completely immune to PCA inertia eigenvalue degeneracies (e.g., Benzene C6H6, CH4) and C^inf smooth.
    """

    def __init__(
        self,
        hidden_dim: int,
        spec_dim: int = 24,
        num_k: int = 24,
        k_min: float = 0.35,
        k_max: float = 7.5,
    ) -> None:
        super().__init__()
        self.spec_dim = spec_dim
        self.num_k = num_k
        k_vals = torch.tensor(np.geomspace(k_min, k_max, num_k), dtype=torch.float32)
        self.register_buffer("k_vals", k_vals)
        self.norm = SafeLayerNorm(hidden_dim)
        self.src_proj = nn.Linear(hidden_dim, spec_dim)
        # Learns smooth wavenumber weights per multipole order l in {0, 1, 2}
        self.k_mlp = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * spec_dim),
        )
        self.node_mlp = _mlp(hidden_dim + spec_dim, hidden_dim, hidden_dim)
        self.e_scale = nn.Parameter(torch.tensor(1.0))

    def forward(
        self, h: torch.Tensor, geom: Dict[str, object]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, d = h.shape
        pos_c = geom["pos_centered"]  # [B, N, 3]
        x = pos_c[..., 0]
        y = pos_c[..., 1]
        z = pos_c[..., 2]
        r2 = x * x + y * y + z * z  # [B, N]

        M = self.num_k
        k_b = self.k_vals.view(1, 1, M)
        u2 = (k_b * k_b) * r2.unsqueeze(-1)  # [B, N, M]
        u2_safe = u2.clamp_min(0.04)
        u_s = torch.sqrt(u2_safe)
        sin_u = torch.sin(u_s)
        cos_u = torch.cos(u_s)

        # Exact C^inf spherical Bessel radial factors j_l(kr) / (kr)^l with Taylor branch near u=0
        f0_ex = sin_u / u_s
        f0_ty = 1.0 - u2 / 6.0 + (u2 * u2) / 120.0 - (u2 * u2 * u2) / 5040.0
        f0 = torch.where(u2 < 0.04, f0_ty, f0_ex)  # [B, N, M]

        f1_ex = (sin_u - u_s * cos_u) / (u2_safe * u_s)
        f1_ty = (1.0 / 3.0) - u2 / 30.0 + (u2 * u2) / 840.0 - (u2 * u2 * u2) / 45360.0
        f1 = torch.where(u2 < 0.09, f1_ty, f1_ex) * k_b  # multiplied by k^1

        f2_ex = ((3.0 - u2_safe) * sin_u - 3.0 * u_s * cos_u) / (u2_safe * u2_safe * u_s)
        f2_ty = (1.0 / 15.0) - u2 / 210.0 + (u2 * u2) / 7560.0 - (u2 * u2 * u2) / 498960.0
        f2 = torch.where(u2 < 0.16, f2_ty, f2_ex) * (k_b * k_b)  # multiplied by k^2

        # Real solid harmonics R_0 [B, N, 1], R_1 [B, N, 3], R_2 [B, N, 5]
        s3 = math.sqrt(3.0)
        R1 = pos_c  # [B, N, 3]
        R2 = torch.stack(
            [
                0.5 * s3 * (x * x - y * y),
                0.5 * (3.0 * z * z - r2),
                s3 * x * y,
                s3 * x * z,
                s3 * y * z,
            ],
            dim=-1,
        )  # [B, N, 5]

        # Basis tensor B_all: [B, N, M, 9] = [B0 (1), B1 (3), B2 (5)]
        B0 = f0.unsqueeze(-1)  # [B, N, M, 1]
        B1 = f1.unsqueeze(-1) * R1.unsqueeze(2)  # [B, N, M, 3]
        B2 = f2.unsqueeze(-1) * R2.unsqueeze(2)  # [B, N, M, 5]
        B_all = torch.cat([B0, B1, B2], dim=-1).reshape(B, N, M * 9)  # [B, N, 9M]

        # Isotropic per-(k, l) spectral kernel (same weight across 2l+1 components -> exact O(3) invariance)
        k_feat = torch.stack([torch.log(self.k_vals), 1.0 / (self.k_vals * self.k_vals + 0.25)], dim=-1)  # [M, 2]
        base_decay = (1.0 / (0.25 * self.k_vals + 1.0)).view(M, 1, 1)
        w_l = base_decay * self.k_mlp(k_feat).view(M, 3, self.spec_dim)  # [M, 3, d_s]
        w_comp = torch.cat(
            [
                w_l[:, 0:1, :],                    # 1 component for l=0
                w_l[:, 1:2, :].expand(M, 3, -1),   # 3 components for l=1
                w_l[:, 2:3, :].expand(M, 5, -1),   # 5 components for l=2
            ],
            dim=1,
        ).reshape(1, M * 9, self.spec_dim)  # [1, 9M, d_s]

        h_n = self.norm(h)
        u_src = self.src_proj(h_n)  # [B, N, d_s]

        # Structure factors Q: [B, 9M, d_s] in O(N M)
        Q = torch.bmm(B_all.transpose(1, 2), u_src)
        Q_w = w_comp * Q
        # Self-interaction subtraction using exact norm^2 per basis channel
        self_corr = torch.matmul(B_all * B_all, w_comp.squeeze(0)) * u_src  # [B, N, d_s]
        denom = math.sqrt(float(max(N, 1) * M))
        phi = (torch.bmm(B_all, Q_w) - self_corr) / denom

        dh = self.node_mlp(torch.cat([h_n, phi], dim=-1))
        dE = 0.5 * self.e_scale * (u_src * phi).sum(dim=(1, 2)) / float(self.spec_dim)
        return dh, dE


class ConservativeGlobalAttn3D(nn.Module):
    """O(N^2) all-pairs E(3)-invariant conservative geometric attention."""

    def __init__(self, hidden_dim: int, num_heads: int = 4, num_rbf: int = 24, r_max: float = 14.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.norm = SafeLayerNorm(hidden_dim)
        self.rbf = MultiScaleRBF(num_rbf=num_rbf, r_min=0.5, r_max=r_max)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.rbf_proj = nn.Sequential(
            nn.Linear(num_rbf, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * num_heads),
        )
        self.rbf_e = nn.Sequential(
            nn.Linear(num_rbf, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, num_heads),
        )
        self.node_mlp = _mlp(2 * hidden_dim + num_heads, hidden_dim, hidden_dim)
        self.e_scale = nn.Parameter(torch.tensor(1.0))

    def forward(
        self, h: torch.Tensor, geom: Dict[str, object]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, d = h.shape
        H, dh_dim = self.num_heads, self.head_dim
        pair_dist = geom["pair_dist"]  # [B, N, N]
        pair_dir = geom["pair_dir"]    # [B, N, N, 3]
        pair_mask = geom["pair_mask"]  # [1, N, N]

        h_n = self.norm(h)
        q = self.q_proj(h_n).view(B, N, H, dh_dim)
        k = self.k_proj(h_n).view(B, N, H, dh_dim)
        val = self.v_proj(h_n).view(B, N, H, dh_dim)

        dot_ij = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dh_dim)
        rf = self.rbf(pair_dist)
        bias_ij, gate_ij, sc_ij = torch.split(self.rbf_proj(rf).permute(0, 3, 1, 2), H, dim=1)
        re_ij = self.rbf_e(rf).permute(0, 3, 1, 2)

        logits = (dot_ij + bias_ij).masked_fill(~pair_mask.unsqueeze(1), -1e4)
        alpha = torch.softmax(logits, dim=-1) * pair_mask.unsqueeze(1).to(h.dtype)

        w_attn = alpha * torch.sigmoid(gate_ij)  # [B, H, N, N]
        val_agg = torch.einsum("bhij,bjhd->bihd", w_attn, val).reshape(B, N, d)
        dir_vec = torch.einsum("bhij,bijd->bihd", w_attn, pair_dir)  # [B, N, H, 3]
        dir_inv = (dir_vec * dir_vec).sum(dim=-1)  # [B, N, H]
        dh = self.node_mlp(torch.cat([h_n, val_agg, dir_inv], dim=-1))

        e_ij = w_attn * (dot_ij * re_ij + sc_ij) * pair_mask.unsqueeze(1).to(h.dtype)
        dE = self.e_scale * e_ij.sum(dim=(1, 2, 3))
        return dh, dE


class ConservativeIdentity3D(nn.Module):
    """Coordinate-independent atomic-dress baseline (F = 0 strictly, learns E_0(Z))."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self, h: torch.Tensor, geom: Dict[str, object]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = h.shape[0]
        dh = 0.05 * self.proj(h)
        dE = torch.zeros(B, device=h.device, dtype=h.dtype)
        return dh, dE


def build_conservative_operator(
    name: str,
    hidden_dim: int = 48,
    r_short: float = 2.6,
    r_mid: float = 4.2,
    spec_dim: int = 24,
) -> nn.Module:
    if name == "short_mpnn":
        return ConservativeShortMPNN3D(hidden_dim=hidden_dim, r_short=r_short)
    if name == "multihop_graph":
        return ConservativeMultiHop3D(hidden_dim=hidden_dim, r_mid=r_mid)
    if name == "spectral_ewald":
        return ConservativeSpectralEwald3D(hidden_dim=hidden_dim, spec_dim=spec_dim)
    if name == "global_equiv_attn":
        return ConservativeGlobalAttn3D(hidden_dim=hidden_dim)
    if name == "identity":
        return ConservativeIdentity3D(hidden_dim=hidden_dim)
    raise ValueError(f"Unknown conservative operator '{name}'.")


class ConservativeInterPhaseModel(nn.Module):
    """Scalar E(3)-invariant energy model yielding exact curl-free forces F = -grad_X E(X)."""

    def __init__(
        self,
        op_names: Sequence[str] = OP_NAMES_3D,
        num_layers: int = 1,
        in_dim: int = 6,
        hidden_dim: int = 48,
        r_short: float = 2.6,
        r_mid: float = 4.2,
        spec_dim: int = 24,
        use_per_op_adapter: bool = True,
        energy_scale_init: float = 15.0,
    ) -> None:
        super().__init__()
        self.op_names = list(op_names)
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.r_short = r_short
        self.r_mid = r_mid
        self.use_per_op_adapter = use_per_op_adapter

        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        if use_per_op_adapter:
            self.op_adapters = nn.ModuleList(
                [
                    nn.ModuleDict({op: _mlp(in_dim, hidden_dim, hidden_dim) for op in self.op_names})
                    for _ in range(num_layers)
                ]
            )
            self.adapter_gates = nn.ParameterDict(
                {
                    f"L{ell}_{op}": nn.Parameter(torch.tensor(0.0))
                    for ell in range(num_layers)
                    for op in self.op_names
                }
            )
            self.op_energy_heads = nn.ModuleDict(
                {
                    op: nn.Sequential(
                        SafeLayerNorm(hidden_dim),
                        nn.Linear(hidden_dim, hidden_dim),
                        nn.SiLU(),
                        nn.Linear(hidden_dim, 1),
                    )
                    for op in self.op_names
                }
            )
            for head in self.op_energy_heads.values():
                nn.init.zeros_(head[-1].bias)
                head[-1].weight.data.mul_(0.1)
            self.op_energy_scales = nn.ParameterDict(
                {op: nn.Parameter(torch.tensor(energy_scale_init)) for op in self.op_names}
            )
            self.op_energy_biases = nn.ParameterDict(
                {op: nn.Parameter(torch.tensor(0.0)) for op in self.op_names}
            )
            self.energy_head = None
            self.energy_scale = None
            self.energy_bias = None
        else:
            self.op_adapters = None
            self.adapter_gates = None
            self.op_energy_heads = None
            self.op_energy_scales = None
            self.op_energy_biases = None
            self.energy_head = nn.Sequential(
                SafeLayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, 1),
            )
            nn.init.zeros_(self.energy_head[-1].bias)
            self.energy_head[-1].weight.data.mul_(0.1)
            self.energy_scale = nn.Parameter(torch.tensor(energy_scale_init))
            self.energy_bias = nn.Parameter(torch.tensor(0.0))

        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        op: build_conservative_operator(
                            op,
                            hidden_dim=hidden_dim,
                            r_short=r_short,
                            r_mid=r_mid,
                            spec_dim=spec_dim,
                        )
                        for op in self.op_names
                    }
                )
                for _ in range(num_layers)
            ]
        )

    def forward_energy_single_path(
        self,
        pos: torch.Tensor,
        node_feats: torch.Tensor,
        path_indices: Sequence[int],
        geom: Optional[Dict[str, object]] = None,
    ) -> torch.Tensor:
        if geom is None:
            geom = build_diff_geometry(pos, r_short=self.r_short, r_mid=self.r_mid)
        E_total = 0.0 * pos.sum(dim=(1, 2))
        h = self.encoder(node_feats)
        if not self.use_per_op_adapter:
            for ell, op_idx in enumerate(path_indices):
                op_name = self.op_names[op_idx]
                dh, dE = self.layers[ell][op_name](h, geom)
                h = h + dh
                E_total = E_total + dE
            E_node = self.energy_head(h).squeeze(-1).sum(dim=-1)
            return self.energy_scale * (E_total + E_node) + self.energy_bias

        for ell, op_idx in enumerate(path_indices):
            op_name = self.op_names[op_idx]
            gate = torch.sigmoid(self.adapter_gates[f"L{ell}_{op_name}"])
            h_in = gate * h + self.op_adapters[ell][op_name](node_feats)
            dh, dE = self.layers[ell][op_name](h_in, geom)
            h = h_in + dh
            E_total = E_total + dE
        last_op = self.op_names[path_indices[-1]]
        E_node = self.op_energy_heads[last_op](h).squeeze(-1).sum(dim=-1)
        return self.op_energy_scales[last_op] * (E_total + E_node) + self.op_energy_biases[last_op]

    def forward_single_path(
        self,
        pos: torch.Tensor,
        node_feats: torch.Tensor,
        path_indices: Sequence[int],
        create_graph: bool = True,
        geom: Optional[Dict[str, object]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        E = self.forward_energy_single_path(pos, node_feats, path_indices, geom=geom)
        grad_pos = torch.autograd.grad(
            E.sum(), pos, create_graph=create_graph, retain_graph=create_graph, allow_unused=True
        )[0]
        F = -grad_pos if grad_pos is not None else torch.zeros_like(pos)
        return E, F

    def forward_energy_coupled_mixture(
        self,
        pos: torch.Tensor,
        node_feats: torch.Tensor,
        probs_per_layer: torch.Tensor,
        geom: Optional[Dict[str, object]] = None,
    ) -> torch.Tensor:
        if geom is None:
            geom = build_diff_geometry(pos, r_short=self.r_short, r_mid=self.r_mid)
        B, N, _ = node_feats.shape
        E_total = 0.0 * pos.sum(dim=(1, 2))
        h = self.encoder(node_feats)

        if not self.use_per_op_adapter:
            for ell in range(self.num_layers):
                probs = probs_per_layer[ell]
                dh_mix = torch.zeros_like(h)
                for k, op_name in enumerate(self.op_names):
                    pk = probs[k]
                    dh_k, dE_k = self.layers[ell][op_name](h, geom)
                    dh_mix = dh_mix + pk * dh_k
                    E_total = E_total + pk * dE_k
                h = h + dh_mix
            E_node = self.energy_head(h).squeeze(-1).sum(dim=-1)
            return self.energy_scale * (E_total + E_node) + self.energy_bias

        for ell in range(self.num_layers):
            probs = probs_per_layer[ell]
            h_mix = torch.zeros(B, N, self.hidden_dim, device=pos.device, dtype=pos.dtype)
            is_last = ell == (self.num_layers - 1)
            for k, op_name in enumerate(self.op_names):
                pk = probs[k]
                gate = torch.sigmoid(self.adapter_gates[f"L{ell}_{op_name}"])
                h_k_in = gate * h + self.op_adapters[ell][op_name](node_feats)
                dh_k, dE_k = self.layers[ell][op_name](h_k_in, geom)
                h_k_out = h_k_in + dh_k
                h_mix = h_mix + pk * h_k_out
                if is_last:
                    E_node_k = self.op_energy_heads[op_name](h_k_out).squeeze(-1).sum(dim=-1)
                    E_k_total = self.op_energy_scales[op_name] * (dE_k + E_node_k) + self.op_energy_biases[op_name]
                    E_total = E_total + pk * E_k_total
                else:
                    E_total = E_total + pk * dE_k
            h = h_mix
        return E_total

    def forward_coupled_mixture(
        self,
        pos: torch.Tensor,
        node_feats: torch.Tensor,
        probs_per_layer: torch.Tensor,
        create_graph: bool = True,
        geom: Optional[Dict[str, object]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        E_mix = self.forward_energy_coupled_mixture(pos, node_feats, probs_per_layer, geom=geom)
        grad_pos = torch.autograd.grad(
            E_mix.sum(), pos, create_graph=create_graph, retain_graph=create_graph, allow_unused=True
        )[0]
        F_mix = -grad_pos if grad_pos is not None else torch.zeros_like(pos)
        return E_mix, F_mix

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ---------------------------------------------------------------------------
# Physics Diagnostics: Force Jacobian Asymmetry, Closed-Loop Work & NVE Verlet
# ---------------------------------------------------------------------------


def compute_force_jacobian_asymmetry(
    force_fn: Callable[[torch.Tensor], torch.Tensor],
    pos_single: torch.Tensor,
    fd_eps: float = 2e-3,
    use_autograd: bool = False,
) -> float:
    """Measure curl asymmetry ||J - J^T||_F / ||J||_F of force field F(X) in R^{3N}."""
    pos0 = pos_single.detach().clone()
    assert pos0.ndim == 3 and pos0.shape[0] == 1
    N = pos0.shape[1]
    D = 3 * N
    J = torch.zeros(D, D, dtype=torch.float64)
    if use_autograd:
        p_req = pos0.requires_grad_(True)
        F_flat = force_fn(p_req).reshape(-1)
        if not F_flat.requires_grad:
            return 0.0
        for i in range(D):
            g = torch.autograd.grad(F_flat[i], p_req, retain_graph=(i < D - 1), allow_unused=True)[0]
            if g is not None:
                J[i] = g.detach().cpu().reshape(-1).to(torch.float64)
    else:
        pos_flat = pos0.reshape(-1)
        for j in range(D):
            delta = torch.zeros_like(pos_flat)
            delta[j] = fd_eps
            p_plus = (pos_flat + delta).view(1, N, 3)
            p_minus = (pos_flat - delta).view(1, N, 3)
            f_plus = force_fn(p_plus).detach().cpu().reshape(-1).to(torch.float64)
            f_minus = force_fn(p_minus).detach().cpu().reshape(-1).to(torch.float64)
            J[:, j] = (f_plus - f_minus) / (2.0 * fd_eps)
    asym = torch.linalg.norm(J - J.T).item()
    norm_j = torch.linalg.norm(J).item()
    if norm_j < 1e-12:
        return 0.0
    return float(asym / norm_j)


def compute_closed_loop_work(
    force_fn: Callable[[torch.Tensor], torch.Tensor],
    pos_single: torch.Tensor,
    amp: float = 0.06,
    n_steps: int = 64,
    seed: int = 7,
) -> float:
    """Integrate work W = oint F(X) . dX around a smooth closed 2-mode loop in 3N space."""
    rng = np.random.default_rng(seed)
    pos0 = pos_single.detach().clone()
    N = pos0.shape[1]
    u1 = torch.tensor(rng.normal(size=(1, N, 3)), dtype=pos0.dtype, device=pos0.device)
    u2 = torch.tensor(rng.normal(size=(1, N, 3)), dtype=pos0.dtype, device=pos0.device)
    u1 = u1 - u1.mean(dim=1, keepdim=True)
    u2 = u2 - u2.mean(dim=1, keepdim=True)
    u1 = u1 / (u1.norm() + 1e-12)
    u2 = u2 - (u1 * u2).sum() * u1
    u2 = u2 / (u2.norm() + 1e-12)

    thetas = np.linspace(0.0, 2.0 * math.pi, n_steps + 1)
    pts = [pos0 + amp * (math.cos(th) * u1 + math.sin(th) * u2) for th in thetas]
    forces = [force_fn(p).detach() for p in pts]
    work = 0.0
    for i in range(n_steps):
        dx = pts[i + 1] - pts[i]
        f_mid = 0.5 * (forces[i] + forces[i + 1])
        work += float((f_mid * dx).sum().item())
    return float(abs(work))


def run_nve_velocity_verlet(
    energy_force_fn: Callable[[torch.Tensor], Tuple[Optional[float], torch.Tensor]],
    pos0: torch.Tensor,
    masses_amu: np.ndarray,
    dt_fs: float = 0.5,
    n_steps: int = 500,
    temp_K: float = 300.0,
    seed: int = 42,
) -> Dict[str, object]:
    """Run NVE Velocity-Verlet MD rollout and log exact total-energy drift & temperature."""
    rng = np.random.default_rng(seed)
    N = pos0.shape[1]
    masses_t = torch.tensor(masses_amu, dtype=torch.float32, device=pos0.device).view(1, N, 1)

    # Sample Maxwell-Boltzmann initial velocities in Angstrom/fs and zero COM momentum
    sigma_v = np.sqrt(KB_KCAL * temp_K * ACCEL_CONV / masses_amu)  # A / fs
    v_np = rng.normal(size=(1, N, 3)).astype(np.float32) * sigma_v[None, :, None].astype(np.float32)
    v = torch.tensor(v_np, dtype=torch.float32, device=pos0.device)
    v = v - (masses_t * v).sum(dim=1, keepdim=True) / masses_t.sum(dim=1, keepdim=True)

    # Rescale exact kinetic temperature to temp_K
    dof = max(3 * N - 3, 1)
    ke0 = 0.5 * float((masses_t * (v * v)).sum().item()) * K_TO_KCAL
    T0 = (2.0 * ke0) / (dof * KB_KCAL)
    if T0 > 1e-8:
        v = v * math.sqrt(temp_K / T0)

    pos = pos0.detach().clone()
    E_pot_val, F = energy_force_fn(pos)
    is_conservative = E_pot_val is not None
    e_pot = float(E_pot_val) if is_conservative else 0.0

    t_list, e_tot_list, k_list, epot_list, tkin_list, com_mom_list = [], [], [], [], [], []
    e0_tot: Optional[float] = None

    for step in range(n_steps + 1):
        ke = 0.5 * float((masses_t * (v * v)).sum().item()) * K_TO_KCAL
        t_kin = (2.0 * ke) / (dof * KB_KCAL)
        etot = ke + e_pot
        if e0_tot is None:
            e0_tot = etot
        p_com = float((masses_t * v).sum(dim=1).norm().item())

        t_list.append(float(step * dt_fs))
        e_tot_list.append(float(etot))
        k_list.append(float(ke))
        epot_list.append(float(e_pot))
        tkin_list.append(float(t_kin))
        com_mom_list.append(float(p_com))

        if step == n_steps:
            break

        # Velocity-Verlet half-kick + drift
        acc = F * (ACCEL_CONV / masses_t)
        v_half = v + 0.5 * dt_fs * acc
        pos_next = pos + dt_fs * v_half
        E_pot_next, F_next = energy_force_fn(pos_next)
        acc_next = F_next * (ACCEL_CONV / masses_t)
        v = v_half + 0.5 * dt_fs * acc_next

        if is_conservative:
            e_pot = float(E_pot_next)
        else:
            # For non-conservative direct force, integrate work -integral F.dX as pseudo-potential
            e_pot -= float((0.5 * (F + F_next) * (pos_next - pos)).sum().item())

        pos = pos_next
        F = F_next

    e_arr = np.asarray(e_tot_list, dtype=np.float64)
    t_arr = np.asarray(t_list, dtype=np.float64)
    drift_arr = np.abs(e_arr - e_arr[0])
    slope_ps = float(np.polyfit(t_arr / 1000.0, e_arr, 1)[0])  # kcal / (mol * ps)
    return {
        "max_energy_drift_kcal": float(np.max(drift_arr)),
        "final_energy_drift_kcal": float(drift_arr[-1]),
        "rms_energy_fluct_kcal": float(np.std(e_arr)),
        "drift_slope_kcal_per_ps": float(abs(slope_ps)),
        "t_kin_mean_K": float(np.mean(tkin_list)),
        "t_kin_std_K": float(np.std(tkin_list)),
        "t_kin_max_K": float(np.max(tkin_list)),
        "max_com_momentum": float(np.max(com_mom_list)),
        "trace": {
            "t_fs": t_list,
            "e_tot_kcal": e_tot_list,
            "e_drift_kcal": (e_arr - e_arr[0]).tolist(),
            "ke_kcal": k_list,
            "e_pot_kcal": epot_list,
            "t_kin_K": tkin_list,
        },
    }


# ---------------------------------------------------------------------------
# Conservative Training, Evaluation & Search Helpers (with E + F autograd)
# ---------------------------------------------------------------------------


def prepare_conservative_batches(
    dataset: Dict[str, object],
    batch_size: int,
    device: torch.device,
) -> Dict[str, object]:
    """Build train/val/test batch lists for conservative energy+force datasets."""
    pos = dataset["pos"].to(device)
    feats = dataset["node_feats"].to(device)
    forces = dataset["forces"].to(device)
    energies = dataset["energies"].to(device)
    tr_end = int(dataset["train_end"])
    va_end = int(dataset["val_end"])

    def make_split(a: int, b: int) -> List[Dict[str, torch.Tensor]]:
        batches = []
        for s in range(a, b, batch_size):
            e = min(s + batch_size, b)
            batches.append(
                {
                    "pos": pos[s:e],
                    "node_feats": feats[s:e],
                    "forces": forces[s:e],
                    "energies": energies[s:e],
                }
            )
        return batches

    return {
        "train": make_split(0, tr_end),
        "val": make_split(tr_end, va_end),
        "test": make_split(va_end, pos.shape[0]),
        "L_null_F": float(dataset["L_null_F"]),
        "L_null_E": float(dataset["L_null_E"]),
        "in_dim": int(feats.shape[-1]),
        "N": int(pos.shape[1]),
        "mean_deg_short": float(dataset["mean_deg_short"]),
        "mean_deg_mid": float(dataset["mean_deg_mid"]),
    }


def evaluate_conservative_single_path(
    model: ConservativeInterPhaseModel,
    batches: List[Dict[str, torch.Tensor]],
    L_null_F: float,
    L_null_E: float,
    path_indices: Sequence[int],
) -> Dict[str, float]:
    """Evaluate Force nMSE, Force MAE (kcal/(mol*A)), Force RMSE, and Energy MAE (kcal/mol)."""
    model.eval()
    sq_f, abs_f, n_f = 0.0, 0.0, 0
    sq_e, abs_e, n_e = 0.0, 0.0, 0
    with torch.enable_grad():
        for b in batches:
            pos_b = b["pos"].detach().clone().requires_grad_(True)
            E_pred, F_pred = model.forward_single_path(pos_b, b["node_feats"], path_indices, create_graph=False)
            df = (F_pred - b["forces"]).detach()
            de = (E_pred - b["energies"]).detach()
            sq_f += float((df * df).sum().item())
            abs_f += float(df.abs().sum().item())
            n_f += int(df.numel())
            sq_e += float((de * de).sum().item())
            abs_e += float(de.abs().sum().item())
            n_e += int(de.numel())
    model.train()
    mse_f = sq_f / float(max(n_f, 1))
    mse_e = sq_e / float(max(n_e, 1))
    return {
        "force_nmse": float(mse_f / max(L_null_F, 1e-12)),
        "force_mae": float(abs_f / float(max(n_f, 1))),
        "force_rmse": float(math.sqrt(mse_f)),
        "energy_nmse": float(mse_e / max(L_null_E, 1e-12)),
        "energy_mae": float(abs_e / float(max(n_e, 1))),
    }


def evaluate_conservative_coupled(
    model: ConservativeInterPhaseModel,
    batches: List[Dict[str, torch.Tensor]],
    L_null_F: float,
    L_null_E: float,
    probs_per_layer: torch.Tensor,
) -> Dict[str, float]:
    model.eval()
    sq_f, abs_f, n_f = 0.0, 0.0, 0
    sq_e, abs_e, n_e = 0.0, 0.0, 0
    with torch.enable_grad():
        for b in batches:
            pos_b = b["pos"].detach().clone().requires_grad_(True)
            E_pred, F_pred = model.forward_coupled_mixture(pos_b, b["node_feats"], probs_per_layer, create_graph=False)
            df = (F_pred - b["forces"]).detach()
            de = (E_pred - b["energies"]).detach()
            sq_f += float((df * df).sum().item())
            abs_f += float(df.abs().sum().item())
            n_f += int(df.numel())
            sq_e += float((de * de).sum().item())
            abs_e += float(de.abs().sum().item())
            n_e += int(de.numel())
    model.train()
    mse_f = sq_f / float(max(n_f, 1))
    mse_e = sq_e / float(max(n_e, 1))
    return {
        "force_nmse": float(mse_f / max(L_null_F, 1e-12)),
        "force_mae": float(abs_f / float(max(n_f, 1))),
        "force_rmse": float(math.sqrt(mse_f)),
        "energy_nmse": float(mse_e / max(L_null_E, 1e-12)),
        "energy_mae": float(abs_e / float(max(n_e, 1))),
    }


def train_conservative_isolated(
    op_names: Sequence[str],
    path_indices: Sequence[int],
    splits: Dict[str, object],
    device: torch.device,
    hidden_dim: int = 48,
    steps: int = 320,
    lr: float = 3e-3,
    e_weight: float = 0.05,
    r_short: float = 2.6,
    r_mid: float = 4.2,
    seed: int = 42,
    use_per_op_adapter: bool = True,
    return_model: bool = False,
) -> Dict[str, object]:
    """Train an isolated conservative potential operator with exact F = -grad E."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    unique_ops, remap = [], {}
    for idx in path_indices:
        name = op_names[idx]
        if name not in remap:
            remap[name] = len(unique_ops)
            unique_ops.append(name)
    remapped = [remap[op_names[idx]] for idx in path_indices]

    model = ConservativeInterPhaseModel(
        op_names=unique_ops,
        num_layers=len(path_indices),
        in_dim=splits["in_dim"],
        hidden_dim=hidden_dim,
        r_short=r_short,
        r_mid=r_mid,
        use_per_op_adapter=use_per_op_adapter,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)

    train_b = splits["train"]
    Lf = splits["L_null_F"]
    Le = splits["L_null_E"]
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()

    model.train()
    for step in range(steps):
        b = train_b[step % len(train_b)]
        pos_b = b["pos"].detach().clone().requires_grad_(True)
        opt.zero_grad(set_to_none=True)
        E_pred, F_pred = model.forward_single_path(pos_b, b["node_feats"], remapped, create_graph=True)
        loss_f = ((F_pred - b["forces"]) ** 2).mean() / Lf
        loss_e = ((E_pred - b["energies"]) ** 2).mean() / Le
        loss = loss_f + e_weight * loss_e
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

    if device.type == "mps":
        torch.mps.synchronize()
    wall_s = time.perf_counter() - t0
    val_m = evaluate_conservative_single_path(model, splits["val"], Lf, Le, remapped)
    test_m = evaluate_conservative_single_path(model, splits["test"], Lf, Le, remapped)
    mem_mb = float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0) if device.type == "mps" else 0.0
    n_params = model.count_params()

    out: Dict[str, object] = {
        "val": val_m,
        "test": test_m,
        "wall_s": float(wall_s),
        "params": int(n_params),
        "mps_mb": float(mem_mb),
    }
    if return_model:
        out["model"] = model
        out["remapped_path"] = remapped
    else:
        del model, opt, sched
    return out


def run_conservative_supernet_sweep(
    op_names: Sequence[str],
    costs_vec: Sequence[float],
    lams: Sequence[float],
    T_ent: float,
    splits: Dict[str, object],
    device: torch.device,
    hidden_dim: int = 48,
    warmup_steps: int = 750,
    select_steps: int = 80,
    finetune_steps: int = 60,
    lr_w: float = 3e-3,
    lr_theta: float = 0.25,
    mc_samples: int = 4,
    e_weight: float = 0.05,
    r_short: float = 2.6,
    r_mid: float = 4.2,
    seed: int = 42,
    use_per_op_adapter: bool = True,
) -> Dict[str, object]:
    """Conservative 1L single-path supernet warmup -> per-lambda REINFORCE + FairNAS val + Top-1 finetune."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    K = len(op_names)
    model = ConservativeInterPhaseModel(
        op_names=op_names,
        num_layers=1,
        in_dim=splits["in_dim"],
        hidden_dim=hidden_dim,
        r_short=r_short,
        r_mid=r_mid,
        use_per_op_adapter=use_per_op_adapter,
    ).to(device)
    opt_w = torch.optim.AdamW(model.parameters(), lr=lr_w, weight_decay=1e-4)
    sched_w = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, T_max=max(warmup_steps, 1), eta_min=lr_w * 0.2)

    train_b = splits["train"]
    val_b = splits["val"]
    Lf = splits["L_null_F"]
    Le = splits["L_null_E"]
    rng_w = np.random.default_rng(seed + 17)

    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()

    model.train()
    perm_buf: List[int] = []
    for step in range(warmup_steps):
        if not perm_buf:
            perm_buf = list(rng_w.permutation(K))
        op_idx = int(perm_buf.pop())
        b = train_b[step % len(train_b)]
        pos_b = b["pos"].detach().clone().requires_grad_(True)
        opt_w.zero_grad(set_to_none=True)
        E_pred, F_pred = model.forward_single_path(pos_b, b["node_feats"], [op_idx], create_graph=True)
        loss = ((F_pred - b["forces"]) ** 2).mean() / Lf + e_weight * ((E_pred - b["energies"]) ** 2).mean() / Le
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt_w.step()
        sched_w.step()

    if device.type == "mps":
        torch.mps.synchronize()
    warmup_wall_s = time.perf_counter() - t0
    warmup_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Precompute exact per-val-batch force nMSE per operator
    model.eval()
    val_batch_L = np.zeros((len(val_b), K), dtype=np.float64)
    with torch.enable_grad():
        for bi, b_va in enumerate(val_b):
            for k in range(K):
                pos_b = b_va["pos"].detach().clone().requires_grad_(True)
                _, F_va = model.forward_single_path(pos_b, b_va["node_feats"], [k], create_graph=False)
                val_batch_L[bi, k] = float((((F_va.detach() - b_va["forces"]) ** 2).mean() / Lf).item())
    val_L_mean = val_batch_L.mean(axis=0)
    c_arr = np.asarray(costs_vec, dtype=np.float64)

    per_lam = []
    peak_mps = float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0) if device.type == "mps" else 0.0

    for l_i, lam in enumerate(lams):
        t_sel = time.perf_counter()
        rng_sel = np.random.default_rng(seed + 100 + l_i)
        theta = nn.Parameter(torch.zeros(K, device=device))
        opt_theta = torch.optim.Adam([theta], lr=lr_theta)
        baseline: Optional[float] = None

        for step in range(select_steps):
            bi = step % len(val_b)
            probs = torch.softmax(theta, dim=-1)
            sampled_k, rewards = [], []
            with torch.no_grad():
                p_cpu = probs.clamp_min(1e-9).cpu().numpy()
                p_cpu /= p_cpu.sum()
                for _ in range(mc_samples):
                    ks = int(rng_sel.choice(K, p=p_cpu))
                    sampled_k.append(ks)
                    rewards.append(float(val_batch_L[bi, ks] + lam * c_arr[ks]))
            mr = float(np.mean(rewards))
            baseline = mr if baseline is None else (0.85 * baseline + 0.15 * mr)

            opt_theta.zero_grad(set_to_none=True)
            lp = torch.log_softmax(theta, dim=-1)
            p_now = torch.exp(lp)
            rf_loss = sum(((rv - baseline) / float(mc_samples)) * lp[ks] for ks, rv in zip(sampled_k, rewards))
            ent_loss = float(T_ent) * (p_now * lp).sum()
            (rf_loss + ent_loss).backward()
            opt_theta.step()

        with torch.no_grad():
            probs_f = torch.softmax(theta, dim=-1)
            winner = int(torch.argmax(theta).item())
            logits_np = theta.detach().cpu().numpy()
            probs_np = probs_f.detach().cpu().numpy()

        fair_winner = int(np.argmin(val_L_mean + lam * c_arr))

        if finetune_steps > 0:
            model.load_state_dict({k: v.to(device) for k, v in warmup_state.items()})
            model.train()
            opt_ft = torch.optim.AdamW(model.parameters(), lr=lr_w * 0.4, weight_decay=1e-4)
            for fstep in range(finetune_steps):
                b = train_b[fstep % len(train_b)]
                pos_b = b["pos"].detach().clone().requires_grad_(True)
                opt_ft.zero_grad(set_to_none=True)
                E_pred, F_pred = model.forward_single_path(pos_b, b["node_feats"], [winner], create_graph=True)
                loss = ((F_pred - b["forces"]) ** 2).mean() / Lf + e_weight * ((E_pred - b["energies"]) ** 2).mean() / Le
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt_ft.step()
            del opt_ft

        if device.type == "mps":
            torch.mps.synchronize()
        sel_wall = time.perf_counter() - t_sel
        test_m = evaluate_conservative_single_path(model, splits["test"], Lf, Le, [winner])
        if device.type == "mps":
            peak_mps = max(peak_mps, float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0))
        per_lam.append(
            {
                "lam": float(lam),
                "winner": winner,
                "fairnas_supernet_winner": fair_winner,
                "logits": logits_np.tolist(),
                "probs": probs_np.tolist(),
                "test": test_m,
                "wall_s": float(sel_wall),
            }
        )
        del theta, opt_theta

    del model, opt_w, sched_w, warmup_state
    return {
        "warmup_wall_s": float(warmup_wall_s),
        "val_L_mean": val_L_mean.tolist(),
        "per_lam": per_lam,
        "mps_mb": float(peak_mps),
    }


def run_conservative_coupled_darts(
    op_names: Sequence[str],
    costs_vec: Sequence[float],
    lam: float,
    T_ent: float,
    splits: Dict[str, object],
    device: torch.device,
    hidden_dim: int = 48,
    steps: int = 120,
    lr_w: float = 3e-3,
    eta_ratio: float = 10.0,
    e_weight: float = 0.05,
    r_short: float = 2.6,
    r_mid: float = 4.2,
    seed: int = 42,
    use_per_op_adapter: bool = False,
) -> Dict[str, object]:
    """Conservative Coupled DARTS baseline verifying kinetic glass starvation on real molecules."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    K = len(op_names)
    model = ConservativeInterPhaseModel(
        op_names=op_names,
        num_layers=1,
        in_dim=splits["in_dim"],
        hidden_dim=hidden_dim,
        r_short=r_short,
        r_mid=r_mid,
        use_per_op_adapter=use_per_op_adapter,
    ).to(device)
    theta = nn.Parameter(torch.zeros(1, K, device=device))
    c_t = torch.tensor(costs_vec, dtype=torch.float32, device=device)

    opt_w = torch.optim.AdamW(model.parameters(), lr=lr_w, weight_decay=1e-4)
    opt_theta = torch.optim.AdamW([theta], lr=lr_w * eta_ratio, weight_decay=0.0)

    train_b = splits["train"]
    val_b = splits["val"]
    Lf = splits["L_null_F"]
    Le = splits["L_null_E"]
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()

    model.train()
    for step in range(steps):
        b_tr = train_b[step % len(train_b)]
        b_va = val_b[step % len(val_b)]

        opt_w.zero_grad(set_to_none=True)
        probs = torch.softmax(theta, dim=-1)
        pos_tr = b_tr["pos"].detach().clone().requires_grad_(True)
        E_tr, F_tr = model.forward_coupled_mixture(pos_tr, b_tr["node_feats"], probs.detach(), create_graph=True)
        loss_w = ((F_tr - b_tr["forces"]) ** 2).mean() / Lf + e_weight * ((E_tr - b_tr["energies"]) ** 2).mean() / Le
        loss_w.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt_w.step()

        opt_theta.zero_grad(set_to_none=True)
        probs = torch.softmax(theta, dim=-1)
        pos_va = b_va["pos"].detach().clone().requires_grad_(True)
        E_va, F_va = model.forward_coupled_mixture(pos_va, b_va["node_feats"], probs, create_graph=True)
        loss_va = ((F_va - b_va["forces"]) ** 2).mean() / Lf
        cost_term = lam * (probs * c_t.unsqueeze(0)).sum()
        ent_term = T_ent * (probs * torch.log(probs.clamp_min(1e-12))).sum()
        (loss_va + cost_term + ent_term).backward()
        opt_theta.step()

    if device.type == "mps":
        torch.mps.synchronize()
    wall_s = time.perf_counter() - t0
    with torch.no_grad():
        probs_f = torch.softmax(theta, dim=-1)
        winner = int(torch.argmax(theta[0]).item())
        logits_np = theta[0].detach().cpu().numpy()
        probs_np = probs_f[0].detach().cpu().numpy()

    top1_m = evaluate_conservative_single_path(model, splits["test"], Lf, Le, [winner])
    mem_mb = float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0) if device.type == "mps" else 0.0
    del model, theta, opt_w, opt_theta
    return {
        "winner": winner,
        "logits": logits_np.tolist(),
        "probs": probs_np.tolist(),
        "test": top1_m,
        "wall_s": float(wall_s),
        "mps_mb": float(mem_mb),
    }
