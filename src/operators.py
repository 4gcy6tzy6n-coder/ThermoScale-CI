"""Unified Geometric & Graph Interaction Operator Bank (InterOperatorBank)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import GaussianRBF

OP_NAMES_3D: Tuple[str, ...] = (
    "short_mpnn",
    "multihop_graph",
    "spectral_ewald",
    "global_equiv_attn",
    "identity",
)

OP_NAMES_GRAPH: Tuple[str, ...] = (
    "short_mpnn",
    "multihop_graph",
    "spectral_ewald",
    "global_equiv_attn",
    "identity",
)


class SafeLayerNorm(nn.Module):
    """Pure-tensor LayerNorm avoiding PyTorch 2.11 MPS LayerNormBackward reduction bugs."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        diff = x - mean
        var = (diff * diff).mean(dim=-1, keepdim=True)
        return diff * torch.rsqrt(var + self.eps) * self.weight + self.bias


def _mlp(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, out_dim),
    )


# ---------------------------------------------------------------------------
# 3D Particle / Molecular Equivariant Operators (E(3)-equivariant)
# ---------------------------------------------------------------------------


class ShortRangeMPNN3D(nn.Module):
    """Strict local cutoff r < r_short sparse E(3)-equivariant message passing."""

    def __init__(self, hidden_dim: int, num_rbf: int = 16, r_short: float = 1.75) -> None:
        super().__init__()
        self.norm = SafeLayerNorm(hidden_dim)
        half_d = max(hidden_dim // 2, 16)
        self.rbf = GaussianRBF(num_rbf=num_rbf, r_min=0.0, r_max=r_short + 0.15)
        self.edge_mlp = _mlp(2 * hidden_dim + num_rbf, half_d, half_d)
        self.node_mlp = _mlp(hidden_dim + half_d, hidden_dim, hidden_dim)
        self.force_mlp = _mlp(half_d, half_d // 2, 1)

    def forward(
        self, h: torch.Tensor, v: torch.Tensor, geom: Dict[str, object]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, d = h.shape
        edges = geom["short_edges"]
        if int(edges["num_edges"]) == 0:
            return torch.zeros_like(h), torch.zeros_like(v)

        h_n = self.norm(h).reshape(B * N, d)
        src = edges["src"]
        dst = edges["dst"]
        r_ij = edges["r_ij"]
        r_hat = edges["r_hat"]
        w_cut = edges["w_cut"].unsqueeze(-1)

        e_feat = torch.cat([h_n[dst], h_n[src], self.rbf(r_ij)], dim=-1)
        msg = w_cut * self.edge_mlp(e_feat)
        agg = torch.zeros(B * N, msg.shape[-1], device=h.device, dtype=h.dtype).index_add(0, dst, msg)
        dh = self.node_mlp(torch.cat([h_n, agg], dim=-1)).view(B, N, d)

        f_mag = w_cut * self.force_mlp(msg)
        f_vec = f_mag * r_hat
        dv = torch.zeros(B * N, 3, device=h.device, dtype=h.dtype).index_add(0, dst, f_vec).view(B, N, 3)
        return dh, dv


class MultiHopGraphOp3D(nn.Module):
    """Two-hop extended-radius E(3)-equivariant distance-binned kernel (Theorem 1B extension)."""

    def __init__(self, hidden_dim: int, num_rbf: int = 16, r_mid: float = 2.40) -> None:
        super().__init__()
        self.norm1 = SafeLayerNorm(hidden_dim)
        self.norm2 = SafeLayerNorm(hidden_dim)
        half_d = max(hidden_dim // 2, 16)
        self.rbf = GaussianRBF(num_rbf=num_rbf, r_min=0.0, r_max=r_mid + 0.15)
        self.edge_mlp1 = _mlp(2 * hidden_dim + num_rbf, half_d, half_d)
        self.node_mlp1 = _mlp(hidden_dim + half_d, hidden_dim, hidden_dim)
        self.force_mlp1 = _mlp(half_d, half_d // 2, 1)

        # Hop 2: diffused message mixing + invariant vector-field alignment without repeating full RBF MLP
        self.hop2_proj = nn.Linear(hidden_dim, half_d)
        self.hop2_vec = nn.Sequential(nn.Linear(half_d + 2, 16), nn.SiLU(), nn.Linear(16, 2))
        self.node_mlp2 = _mlp(hidden_dim + half_d, hidden_dim, hidden_dim)

    def forward(
        self, h: torch.Tensor, v: torch.Tensor, geom: Dict[str, object]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, d = h.shape
        edges = geom["mid_edges"]
        if int(edges["num_edges"]) == 0:
            return torch.zeros_like(h), torch.zeros_like(v)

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
        h1 = h1_in + self.node_mlp1(torch.cat([h1_in, agg1], dim=-1))
        f1_edge = (w_cut * self.force_mlp1(msg1)) * r_hat
        v1 = torch.zeros(B * N, 3, device=h.device, dtype=h.dtype).index_add(0, dst, f1_edge)

        # Hop 2 diffusion + equivariant coupling
        h2_in = self.norm2(h1).reshape(B * N, d)
        m2_node = self.hop2_proj(h2_in)
        msg2 = w_cut * m2_node[src]
        agg2 = torch.zeros(B * N, msg2.shape[-1], device=h.device, dtype=h.dtype).index_add(0, dst, msg2)
        dh = self.node_mlp2(torch.cat([h2_in, agg2], dim=-1)).view(B, N, d)

        dot_vv = (v1[dst] * v1[src]).sum(dim=-1, keepdim=True)
        dot_vr = (v1[src] * r_hat).sum(dim=-1, keepdim=True)
        coeffs2 = w_cut * self.hop2_vec(torch.cat([msg1, dot_vv, dot_vr], dim=-1))
        f2_edge = coeffs2[:, 0:1] * r_hat + coeffs2[:, 1:2] * v1[src]
        dv2 = torch.zeros(B * N, 3, device=h.device, dtype=h.dtype).index_add(0, dst, f2_edge)
        dv = (v1 + dv2).view(B, N, 3)
        return dh, dv


class SpectralEwaldOp3D(nn.Module):
    """O(N M) exact E(3)-equivariant reciprocal-space Fourier-Ewald particle operator."""

    def __init__(self, hidden_dim: int, spec_dim: int = 20, ref_box: float = 10.0) -> None:
        super().__init__()
        self.spec_dim = spec_dim
        self.ref_box = ref_box
        self.norm = SafeLayerNorm(hidden_dim)
        self.src_proj = nn.Linear(hidden_dim, spec_dim)
        self.rec_proj = nn.Linear(hidden_dim, spec_dim)
        # Isotropic physical wavenumber filter: f(log k) applied identically across each shell
        self.shell_mlp = nn.Sequential(
            nn.Linear(2, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, spec_dim),
        )
        self.node_mlp = _mlp(hidden_dim + spec_dim, hidden_dim, hidden_dim)
        self.force_scale = nn.Parameter(torch.tensor(0.25))

    def forward(
        self, h: torch.Tensor, v: torch.Tensor, geom: Dict[str, object]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, d = h.shape
        pos_c = geom["pos_centered"]      # [B, N, 3]
        u_frame = geom["u_frame"]         # [B, 3, 3]
        r_bound = geom["r_bound"]         # [B]
        n_vec = geom["ewald_n_vec"]       # [M, 3]
        shell_idx = geom["ewald_shell_idx"]  # [M]
        shell_n2 = geom["ewald_shell_n2"]    # [S]

        # Padded Ewald box proportional to cluster radius (strictly E(3)-invariant)
        L_pad = 2.5 * (r_bound + 0.4)  # [B]
        inv_L = (2.0 * math.pi) / L_pad.view(B, 1, 1)  # [B, 1, 1]

        # Rotated reciprocal vectors: k'_m = (2*pi/L_pad) * (U_frame @ n_m)
        # n_vec: [M, 3], u_frame: [B, 3, 3] -> k_rot: [B, M, 3]
        k_rot = torch.einsum("bij,mj->bmi", u_frame, n_vec) * inv_L

        # Physical shell magnitudes k_s = (2*pi/L_pad) * sqrt(n^2) [B, S]
        k_mag = ((2.0 * math.pi) / L_pad.unsqueeze(-1)) * torch.sqrt(shell_n2.unsqueeze(0))
        shell_feat = torch.stack([torch.log(k_mag.clamp_min(1e-3)), 1.0 / (k_mag * k_mag + 0.25)], dim=-1)
        # Coulomb-like base decay 1/(k^2 + 0.15) modulated by learned radial MLP
        base_decay = (1.0 / (k_mag * k_mag + 0.15)).unsqueeze(-1)
        vol_norm = ((self.ref_box / L_pad).pow(3)).view(B, 1, 1)
        w_shell = vol_norm * base_decay * self.shell_mlp(shell_feat)  # [B, S, d_s]
        w_modes = w_shell[:, shell_idx, :]  # [B, M, d_s]

        # Phases [B, N, M]
        phases = torch.bmm(pos_c, k_rot.transpose(1, 2))
        c = torch.cos(phases)
        s = torch.sin(phases)

        h_n = self.norm(h)
        u_src = self.src_proj(h_n)  # [B, N, d_s]
        g_rec = self.rec_proj(h_n)  # [B, N, d_s]

        # Structure factors [B, M, d_s]
        S_cos = torch.bmm(c.transpose(1, 2), u_src)
        S_sin = torch.bmm(s.transpose(1, 2), u_src)

        S_cos_w = w_modes * S_cos
        S_sin_w = w_modes * S_sin

        # Self-subtracted scalar potential [B, N, d_s]
        self_corr = u_src * w_modes.sum(dim=1, keepdim=True)
        phi = torch.bmm(c, S_cos_w) + torch.bmm(s, S_sin_w) - self_corr
        dh = self.node_mlp(torch.cat([h_n, phi], dim=-1))

        # Exact reciprocal gradient force [B, N, 3]:
        # a_im = sum_c g_{i,c} * (s_{i,m} * S_cos_w_{m,c} - c_{i,m} * S_sin_w_{m,c})
        term_cos = torch.bmm(g_rec, S_cos_w.transpose(1, 2))  # [B, N, M]
        term_sin = torch.bmm(g_rec, S_sin_w.transpose(1, 2))  # [B, N, M]
        a_im = s * term_cos - c * term_sin  # [B, N, M]
        dv = self.force_scale * torch.bmm(a_im, k_rot)  # [B, N, 3]
        return dh, dv


class GlobalEquivAttnOp3D(nn.Module):
    """O(N^2) all-pairs E(3)-equivariant multi-head geometric attention."""

    def __init__(self, hidden_dim: int, num_heads: int = 4, num_rbf: int = 16, r_max: float = 8.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.norm = SafeLayerNorm(hidden_dim)
        self.rbf = GaussianRBF(num_rbf=num_rbf, r_min=0.0, r_max=r_max)

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.q_norm = SafeLayerNorm(self.head_dim)
        self.k_norm = SafeLayerNorm(self.head_dim)

        # Compact per-head RBF bias, value gate, and radial force feature
        self.rbf_edge = nn.Sequential(
            nn.Linear(num_rbf, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 3 * num_heads),
        )
        self.node_mlp = _mlp(2 * hidden_dim, hidden_dim, hidden_dim)
        self.force_edge_mlp = _mlp(3, 16, 1)
        self.force_scale = nn.Parameter(torch.tensor(0.5))

    def forward(
        self, h: torch.Tensor, v: torch.Tensor, geom: Dict[str, object]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, d = h.shape
        H, dh_dim = self.num_heads, self.head_dim
        pair_dist = geom["pair_dist"]  # [B, N, N]
        pair_dir = geom["pair_dir"]    # [B, N, N, 3]
        pair_mask = geom["pair_mask"]  # [1, N, N]

        h_n = self.norm(h)
        q = self.q_norm(self.q_proj(h_n).view(B, N, H, dh_dim))
        k = self.k_norm(self.k_proj(h_n).view(B, N, H, dh_dim))
        val = self.v_proj(h_n).view(B, N, H, dh_dim)

        dot_ij = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dh_dim)  # [B, H, N, N]
        rbf_proj = self.rbf_edge(self.rbf(pair_dist))  # [B, N, N, 3*H]
        bias_ij, gate_ij, rbf_f_ij = torch.split(rbf_proj.permute(0, 3, 1, 2), H, dim=1)

        logits = (dot_ij + bias_ij).masked_fill(~pair_mask.unsqueeze(1), -1e4)
        alpha = torch.softmax(logits, dim=-1) * pair_mask.unsqueeze(1).to(h.dtype)

        val_agg = torch.einsum("bhij,bjhd->bihd", alpha * torch.sigmoid(gate_ij), val).reshape(B, N, d)
        dh = self.node_mlp(torch.cat([h_n, val_agg], dim=-1))

        # Equivariant force contraction [B, H, N, N, 3] -> [B, N, N] -> [B, N, 3]
        edge_scalars = torch.stack([dot_ij, bias_ij, rbf_f_ij], dim=-1)
        f_pair = (alpha * self.force_edge_mlp(edge_scalars).squeeze(-1)).sum(dim=1)  # [B, N, N]
        dv = self.force_scale * torch.einsum("bij,bijd->bid", f_pair, pair_dir)
        return dh, dv


class IdentityOp3D(nn.Module):
    """Low-cost nodewise identity/bypass operator."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self, h: torch.Tensor, v: torch.Tensor, geom: Dict[str, object]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dh = 0.05 * self.proj(h)
        # Keep a strictly zero equivariant tensor attached to autograd for single-path loops
        dv = torch.zeros_like(v) + 0.0 * dh[..., :3]
        return dh, dv


# ---------------------------------------------------------------------------
# Graph / Connectome Dynamics Operators (Permutation-equivariant)
# ---------------------------------------------------------------------------


class ShortRangeMPNNGraph(nn.Module):
    """1-hop local synaptic graph message passing."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm = SafeLayerNorm(hidden_dim)
        self.msg_proj = nn.Linear(hidden_dim, hidden_dim)
        self.node_mlp = _mlp(2 * hidden_dim, hidden_dim, hidden_dim)

    def forward(
        self, h: torch.Tensor, v: Optional[torch.Tensor], geom: Dict[str, object]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        adj1 = geom["adj_1hop"]  # [B, N, N]
        h_n = self.norm(h)
        agg = torch.bmm(adj1, self.msg_proj(h_n))
        dh = self.node_mlp(torch.cat([h_n, agg], dim=-1))
        return dh, None


class MultiHopGraphOpGraph(nn.Module):
    """2-hop polysynaptic cascade operator combining 1-hop and 2-hop graph neighborhoods."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.norm1 = SafeLayerNorm(hidden_dim)
        self.norm2 = SafeLayerNorm(hidden_dim)
        self.p1 = nn.Linear(hidden_dim, hidden_dim)
        self.p2 = nn.Linear(hidden_dim, hidden_dim)
        self.node_mlp = _mlp(3 * hidden_dim, hidden_dim, hidden_dim)

    def forward(
        self, h: torch.Tensor, v: Optional[torch.Tensor], geom: Dict[str, object]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        adj1 = geom["adj_1hop"]
        adj2 = geom["adj_2hop"]
        h_n = self.norm1(h)
        m1 = torch.bmm(adj1, self.p1(h_n))
        m2 = torch.bmm(adj2, self.p2(self.norm2(h_n + m1)))
        dh = self.node_mlp(torch.cat([h_n, m1, m2], dim=-1))
        return dh, None


class SpectralEwaldOpGraph(nn.Module):
    """Graph Laplacian eigenmode spectral operator (eigenvector-sign & permutation equivariant)."""

    def __init__(self, hidden_dim: int, spec_dim: int = 24) -> None:
        super().__init__()
        self.norm = SafeLayerNorm(hidden_dim)
        self.src_proj = nn.Linear(hidden_dim, spec_dim)
        self.eig_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, spec_dim),
        )
        self.node_mlp = _mlp(hidden_dim + spec_dim, hidden_dim, hidden_dim)

    def forward(
        self, h: torch.Tensor, v: Optional[torch.Tensor], geom: Dict[str, object]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        psi = geom["lap_vecs"]  # [B, N, M]
        mu = geom["lap_vals"]   # [B, M]
        h_n = self.norm(h)
        u_src = self.src_proj(h_n)  # [B, N, d_s]
        S = torch.bmm(psi.transpose(1, 2), u_src)  # [B, M, d_s]
        w = self.eig_mlp(mu.unsqueeze(-1))         # [B, M, d_s]
        phi = torch.bmm(psi, w * S)                # [B, N, d_s] (sign-flip invariant!)
        dh = self.node_mlp(torch.cat([h_n, phi], dim=-1))
        return dh, None


class GlobalEquivAttnOpGraph(nn.Module):
    """O(N^2) all-pairs graph attention with topological distance bias."""

    def __init__(self, hidden_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.norm = SafeLayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.q_norm = SafeLayerNorm(self.head_dim)
        self.k_norm = SafeLayerNorm(self.head_dim)
        self.topo_bias = nn.Sequential(
            nn.Linear(2, 16),
            nn.SiLU(),
            nn.Linear(16, num_heads),
        )
        self.node_mlp = _mlp(2 * hidden_dim, hidden_dim, hidden_dim)

    def forward(
        self, h: torch.Tensor, v: Optional[torch.Tensor], geom: Dict[str, object]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, N, d = h.shape
        H, dh_dim = self.num_heads, self.head_dim
        h_n = self.norm(h)
        q = self.q_norm(self.q_proj(h_n).view(B, N, H, dh_dim))
        k = self.k_norm(self.k_proj(h_n).view(B, N, H, dh_dim))
        val = self.v_proj(h_n).view(B, N, H, dh_dim)

        dot_ij = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dh_dim)
        topo_feat = geom["topo_pair_feat"]  # [B, N, N, 2] (adj, normalized shortest path)
        bias = self.topo_bias(topo_feat).permute(0, 3, 1, 2)  # [B, H, N, N]
        pair_mask = geom["pair_mask"]  # [1, N, N]
        logits = (dot_ij + bias).masked_fill(~pair_mask.unsqueeze(1), -1e4)
        alpha = torch.softmax(logits, dim=-1) * pair_mask.unsqueeze(1).to(h.dtype)

        agg = torch.einsum("bhij,bjhd->bihd", alpha, val).reshape(B, N, d)
        dh = self.node_mlp(torch.cat([h_n, agg], dim=-1))
        return dh, None


class IdentityOpGraph(nn.Module):
    """Low-cost nodewise bypass for graph mode."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_dim, hidden_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self, h: torch.Tensor, v: Optional[torch.Tensor], geom: Dict[str, object]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return 0.05 * self.proj(h), None


def build_operator(
    name: str,
    hidden_dim: int,
    mode: str = "3d",
    r_short: float = 1.75,
    r_mid: float = 2.40,
    spec_dim: int = 20,
) -> nn.Module:
    if mode == "3d":
        if name == "short_mpnn":
            return ShortRangeMPNN3D(hidden_dim=hidden_dim, r_short=r_short)
        if name == "multihop_graph":
            return MultiHopGraphOp3D(hidden_dim=hidden_dim, r_mid=r_mid)
        if name == "spectral_ewald":
            return SpectralEwaldOp3D(hidden_dim=hidden_dim, spec_dim=spec_dim)
        if name == "global_equiv_attn":
            return GlobalEquivAttnOp3D(hidden_dim=hidden_dim)
        if name == "identity":
            return IdentityOp3D(hidden_dim=hidden_dim)
    elif mode == "graph":
        if name == "short_mpnn":
            return ShortRangeMPNNGraph(hidden_dim=hidden_dim)
        if name == "multihop_graph":
            return MultiHopGraphOpGraph(hidden_dim=hidden_dim)
        if name == "spectral_ewald":
            return SpectralEwaldOpGraph(hidden_dim=hidden_dim, spec_dim=spec_dim)
        if name == "global_equiv_attn":
            return GlobalEquivAttnOpGraph(hidden_dim=hidden_dim)
        if name == "identity":
            return IdentityOpGraph(hidden_dim=hidden_dim)
    raise ValueError(f"Unknown operator '{name}' for mode '{mode}'.")


class InterPhaseModel(nn.Module):
    """Multi-layer shared neural substrate hosting the InterOperatorBank."""

    def __init__(
        self,
        op_names: Sequence[str],
        num_layers: int,
        in_dim: int,
        hidden_dim: int = 48,
        out_dim: int = 3,
        mode: str = "3d",
        r_short: float = 1.75,
        r_mid: float = 2.40,
        spec_dim: int = 20,
        use_per_op_adapter: bool = False,
    ) -> None:
        super().__init__()
        self.op_names = list(op_names)
        self.num_layers = num_layers
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.mode = mode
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
        else:
            self.op_adapters = None
            self.adapter_gates = None
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        op: build_operator(
                            op,
                            hidden_dim=hidden_dim,
                            mode=mode,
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
        if mode == "graph":
            self.head = nn.Sequential(
                SafeLayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, out_dim),
            )
            if use_per_op_adapter:
                self.op_heads = nn.ModuleDict({op: nn.Linear(hidden_dim, out_dim) for op in self.op_names})
                for h_lin in self.op_heads.values():
                    nn.init.zeros_(h_lin.weight)
                    nn.init.zeros_(h_lin.bias)
            else:
                self.op_heads = None
        else:
            self.head = None
            self.op_heads = None

    def forward_single_path(
        self,
        node_feats: torch.Tensor,
        geom: Dict[str, object],
        path_indices: Sequence[int],
    ) -> torch.Tensor:
        """Execute a discrete single operator tuple (compiled or single-path sampling)."""
        B, N, _ = node_feats.shape
        v = torch.zeros(B, N, 3, device=node_feats.device, dtype=node_feats.dtype) if self.mode == "3d" else None
        h = self.encoder(node_feats)
        if not self.use_per_op_adapter:
            for ell, op_idx in enumerate(path_indices):
                op_name = self.op_names[op_idx]
                dh, dv = self.layers[ell][op_name](h, v, geom)
                h = h + dh
                if v is not None and dv is not None:
                    v = v + dv
            if self.mode == "3d":
                return v
            return self.head(h)

        for ell, op_idx in enumerate(path_indices):
            op_name = self.op_names[op_idx]
            gate = torch.sigmoid(self.adapter_gates[f"L{ell}_{op_name}"])
            h_in = gate * h + self.op_adapters[ell][op_name](node_feats)
            dh, dv = self.layers[ell][op_name](h_in, v, geom)
            h = h_in + dh
            if v is not None and dv is not None:
                v = v + dv
        if self.mode == "3d":
            return v
        last_op = self.op_names[path_indices[-1]]
        return self.head(h) + self.op_heads[last_op](h)

    def forward_coupled_mixture(
        self,
        node_feats: torch.Tensor,
        geom: Dict[str, object],
        probs_per_layer: torch.Tensor,
    ) -> torch.Tensor:
        """Execute continuous softmax mixture across all operators (Coupled DARTS)."""
        B, N, _ = node_feats.shape
        v = torch.zeros(B, N, 3, device=node_feats.device, dtype=node_feats.dtype) if self.mode == "3d" else None
        h = self.encoder(node_feats)
        if not self.use_per_op_adapter:
            for ell in range(self.num_layers):
                probs = probs_per_layer[ell]
                dh_mix = torch.zeros_like(h)
                dv_mix = torch.zeros_like(v) if v is not None else None
                for k, op_name in enumerate(self.op_names):
                    pk = probs[k]
                    dh_k, dv_k = self.layers[ell][op_name](h, v, geom)
                    dh_mix = dh_mix + pk * dh_k
                    if dv_mix is not None and dv_k is not None:
                        dv_mix = dv_mix + pk * dv_k
                h = h + dh_mix
                if v is not None and dv_mix is not None:
                    v = v + dv_mix
            if self.mode == "3d":
                return v
            return self.head(h)

        for ell in range(self.num_layers):
            probs = probs_per_layer[ell]
            h_mix = torch.zeros(B, N, self.hidden_dim, device=node_feats.device, dtype=node_feats.dtype)
            dv_mix = torch.zeros_like(v) if v is not None else None
            out_mix: Optional[torch.Tensor] = None
            is_last_graph = (self.mode == "graph") and (ell == self.num_layers - 1)
            for k, op_name in enumerate(self.op_names):
                pk = probs[k]
                gate = torch.sigmoid(self.adapter_gates[f"L{ell}_{op_name}"])
                h_k_in = gate * h + self.op_adapters[ell][op_name](node_feats)
                dh_k, dv_k = self.layers[ell][op_name](h_k_in, v, geom)
                h_k_out = h_k_in + dh_k
                h_mix = h_mix + pk * h_k_out
                if dv_mix is not None and dv_k is not None:
                    dv_mix = dv_mix + pk * dv_k
                if is_last_graph:
                    head_k = self.head(h_k_out) + self.op_heads[op_name](h_k_out)
                    out_mix = (pk * head_k) if out_mix is None else (out_mix + pk * head_k)
            h = h_mix
            if v is not None and dv_mix is not None:
                v = v + dv_mix
            if is_last_graph:
                return out_mix
        return v

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
