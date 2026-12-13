"""Biological connectome modular small-world & rich-club neural population dynamics simulator (POC-C3)."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import torch


def build_modular_connectome(
    N: int = 48,
    num_modules: int = 4,
    p_intra: float = 0.42,
    p_inter: float = 0.0,
    num_hubs: int = 4,
    seed: int = 0,
) -> Dict[str, object]:
    """Construct an anatomical modular small-world connectome with optional inter-module bridges & hubs."""
    rng = np.random.default_rng(seed)
    mod_size = N // num_modules
    adj = np.zeros((N, N), dtype=np.float32)

    for m in range(num_modules):
        s, e = m * mod_size, (m + 1) * mod_size
        # Local ring + intra-module small-world connections
        for i in range(s, e):
            j_next = s + ((i - s + 1) % mod_size)
            adj[i, j_next] = 1.0
            adj[j_next, i] = 1.0
            for j in range(i + 1, e):
                if rng.random() < p_intra:
                    adj[i, j] = 1.0
                    adj[j, i] = 1.0

    if p_inter > 0.0:
        for i in range(N):
            mi = i // mod_size
            for j in range(i + 1, N):
                mj = j // mod_size
                if mi != mj and rng.random() < p_inter:
                    adj[i, j] = 1.0
                    adj[j, i] = 1.0

    np.fill_diagonal(adj, 0.0)
    G = nx.from_numpy_array(adj)

    # Anatomical module communities for Newman modularity Q
    communities = [set(range(m * mod_size, (m + 1) * mod_size)) for m in range(num_modules)]
    modularity_Q = float(nx.community.modularity(G, communities)) if adj.sum() > 0 else 0.0
    clustering_C = float(nx.average_clustering(G))
    if nx.is_connected(G):
        mean_path_L = float(nx.average_shortest_path_length(G))
    else:
        # Mean over connected components
        comp_lengths = [
            nx.average_shortest_path_length(G.subgraph(c))
            for c in nx.connected_components(G)
            if len(c) > 1
        ]
        mean_path_L = float(np.mean(comp_lengths)) if comp_lengths else float(N)

    # Normalized adjacency 1-hop and pure 2-hop propagation matrices
    deg = adj.sum(axis=-1, keepdims=True)
    inv_sqrt_deg = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1.0)), 0.0)
    adj_1hop = adj * inv_sqrt_deg * inv_sqrt_deg.T
    adj_2raw = adj_1hop @ adj_1hop
    np.fill_diagonal(adj_2raw, 0.0)
    row_s2 = adj_2raw.sum(axis=-1, keepdims=True)
    adj_2hop = np.where(row_s2 > 1e-6, adj_2raw / np.maximum(row_s2, 1e-6), 0.0)

    # Normalized graph Laplacian L_sym = I - D^-1/2 A D^-1/2, lowest M=12 eigenmodes
    L_sym = np.eye(N, dtype=np.float64) - adj_1hop.astype(np.float64)
    eigvals, eigvecs = np.linalg.eigh(L_sym)
    M_spec = min(12, N)
    lap_vals = eigvals[:M_spec].astype(np.float32)
    lap_vecs = eigvecs[:, :M_spec].astype(np.float32)

    # Shortest-path distance matrix (normalized) for GlobalEquivAttn topological bias
    sp_dict = dict(nx.all_pairs_shortest_path_length(G))
    sp_mat = np.full((N, N), float(N), dtype=np.float32)
    for i, dmap in sp_dict.items():
        for j, dval in dmap.items():
            sp_mat[i, j] = float(dval)
    np.fill_diagonal(sp_mat, 0.0)
    topo_pair_feat = np.stack([adj, np.exp(-0.5 * sp_mat)], axis=-1).astype(np.float32)

    # Select rich-club hubs (one per module across modules)
    hub_pairs: List[Tuple[int, int]] = []
    if num_hubs >= 4:
        hub_pairs = [(0, mod_size), (2 * mod_size, 3 * mod_size)]

    mean_deg_1 = float((adj > 0).sum()) / float(N)
    mean_deg_2 = float((adj_2raw > 1e-4).sum()) / float(N)

    return {
        "adj": adj,
        "adj_1hop": adj_1hop.astype(np.float32),
        "adj_2hop": adj_2hop.astype(np.float32),
        "lap_vecs": lap_vecs,
        "lap_vals": lap_vals,
        "topo_pair_feat": topo_pair_feat,
        "hub_pairs": hub_pairs,
        "modularity_Q": modularity_Q,
        "clustering_C": clustering_C,
        "mean_path_L": mean_path_L,
        "mean_deg_1": mean_deg_1,
        "mean_deg_2": mean_deg_2,
    }


def _fhn_rhs(
    v: np.ndarray,
    w: np.ndarray,
    adj_1hop: np.ndarray,
    adj_2hop: np.ndarray,
    lap_vecs: np.ndarray,
    lap_vals: np.ndarray,
    hub_pairs: List[Tuple[int, int]],
    regime: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Coupled nonlinear FitzHugh-Nagumo neural population dynamics RHS."""
    # Intrinsic FHN excitable dynamics per neuron
    dv_int = v - (v ** 3) / 3.0 - w
    dw_int = 0.08 * (v + 0.7 - 0.8 * w)

    if regime == "local_modular":
        # Strictly 1-hop intra-module nonlinear gap-junction + thresholded synaptic drive
        syn = np.tanh(1.8 * v)
        dv_coup = 1.35 * (adj_1hop @ syn) - 0.45 * v
        dw_coup = 0.25 * (adj_1hop @ w)
    elif regime == "multihop_bridge":
        # 2-hop polysynaptic cascade across sparse inter-module bridges
        syn1 = np.tanh(1.5 * v)
        syn2 = np.tanh(1.5 * (adj_1hop @ v))
        dv_coup = 0.55 * (adj_1hop @ syn1) + 1.45 * (adj_2hop @ syn2)
        dw_coup = 0.35 * (adj_2hop @ w)
    elif regime == "global_sync":
        # Low-frequency Laplacian global oscillatory synchronization across dense small-world bridges
        # Filter purely via lowest 6 Laplacian eigenmodes (smooth global synchronization field)
        k_modes = 6
        coeff = lap_vecs[:, :k_modes].T @ np.tanh(1.6 * v)
        spectral_weights = np.exp(-3.5 * lap_vals[:k_modes])
        global_field = lap_vecs[:, :k_modes] @ (spectral_weights * coeff)
        dv_coup = 1.85 * global_field
        dw_coup = 0.35 * (lap_vecs[:, :k_modes] @ (spectral_weights * (lap_vecs[:, :k_modes].T @ w)))
    elif regime == "rich_club_hub":
        # Sparse modular background + strong targeted long-range rich-club hub-to-hub gating
        dv_coup = 0.25 * (adj_1hop @ np.tanh(v))
        dw_coup = np.zeros_like(w)
        for i_h, j_h in hub_pairs:
            # Selective nonlinear neuromodulatory coupling between distant tagged hub pairs
            delta_ij = math.tanh(2.2 * (v[j_h] - v[i_h])) + 0.6 * math.sin(1.8 * v[j_h])
            delta_ji = math.tanh(2.2 * (v[i_h] - v[j_h])) + 0.6 * math.sin(1.8 * v[i_h])
            dv_coup[i_h] += 2.6 * delta_ij
            dv_coup[j_h] += 2.6 * delta_ji
            dw_coup[i_h] += 0.9 * (w[j_h] - w[i_h])
            dw_coup[j_h] += 0.9 * (w[i_h] - w[j_h])
    else:
        raise ValueError(f"Unknown connectome regime: {regime}")

    return dv_int + dv_coup, dw_int + dw_coup


def simulate_connectome_dynamics(
    regime: str,
    num_samples: int = 256,
    N: int = 48,
    seed: int = 0,
    dt: float = 0.25,
    n_rk_steps: int = 3,
) -> Dict[str, object]:
    """Generate connectome neural population dynamics prediction dataset for POC-C3."""
    topology_cfg = {
        "local_modular": dict(p_intra=0.45, p_inter=0.00),
        "multihop_bridge": dict(p_intra=0.40, p_inter=0.05),
        "global_sync": dict(p_intra=0.40, p_inter=0.28),
        "rich_club_hub": dict(p_intra=0.40, p_inter=0.02),
    }
    cfg = topology_cfg[regime]
    topo = build_modular_connectome(N=N, num_modules=4, p_intra=cfg["p_intra"], p_inter=cfg["p_inter"], seed=seed)

    rng = np.random.default_rng(seed + 42)
    mod_size = N // 4
    hub_tag = np.zeros((N, 3), dtype=np.float32)
    for idx_pair, (i_h, j_h) in enumerate(topo["hub_pairs"]):
        if idx_pair < 2:
            hub_tag[i_h, idx_pair] = 1.0
            hub_tag[j_h, idx_pair] = 1.0
    for i in range(N):
        if hub_tag[i].sum() == 0:
            hub_tag[i, 2] = 1.0

    # Module one-hot helps topological awareness? Actually make features strictly permutation-equivariant
    # (no absolute node index! Only neuron voltage v, recovery w, module receptor type / hub tag)
    receptor = np.zeros((N, 2), dtype=np.float32)
    for i in range(N):
        m = i // mod_size
        receptor[i, m % 2] = 1.0

    X_feats = np.zeros((num_samples, N, 7), dtype=np.float32)
    Y_targets = np.zeros((num_samples, N, 2), dtype=np.float32)
    sync_indices = []

    adj_1 = topo["adj_1hop"]
    adj_2 = topo["adj_2hop"]
    lap_v = topo["lap_vecs"]
    lap_mu = topo["lap_vals"]
    hubs = topo["hub_pairs"]

    for b in range(num_samples):
        if regime == "global_sync":
            # Mix synchronized and perturbed initial states to measure coherence
            base_phase = rng.uniform(-1.2, 1.2)
            v0 = base_phase + 0.55 * rng.normal(size=N)
            w0 = 0.3 * base_phase + 0.35 * rng.normal(size=N)
        else:
            v0 = rng.uniform(-1.5, 1.5, size=N)
            w0 = rng.uniform(-0.8, 0.8, size=N)

        v, w = v0.copy(), w0.copy()
        for _ in range(n_rk_steps):
            k1v, k1w = _fhn_rhs(v, w, adj_1, adj_2, lap_v, lap_mu, hubs, regime)
            k2v, k2w = _fhn_rhs(v + 0.5 * dt * k1v, w + 0.5 * dt * k1w, adj_1, adj_2, lap_v, lap_mu, hubs, regime)
            k3v, k3w = _fhn_rhs(v + 0.5 * dt * k2v, w + 0.5 * dt * k2w, adj_1, adj_2, lap_v, lap_mu, hubs, regime)
            k4v, k4w = _fhn_rhs(v + dt * k3v, w + dt * k3w, adj_1, adj_2, lap_v, lap_mu, hubs, regime)
            v = v + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
            w = w + (dt / 6.0) * (k1w + 2 * k2w + 2 * k3w + k4w)

        # Synchrony order parameter R_sync = |mean(exp(i * atan2(w, v)))|
        theta = np.arctan2(w, v)
        sync_indices.append(float(np.abs(np.mean(np.exp(1j * theta)))))

        X_feats[b, :, 0] = v0.astype(np.float32)
        X_feats[b, :, 1] = w0.astype(np.float32)
        X_feats[b, :, 2:5] = hub_tag
        X_feats[b, :, 5:7] = receptor

        Y_targets[b, :, 0] = (v - v0).astype(np.float32)
        Y_targets[b, :, 1] = (w - w0).astype(np.float32)

    l_null = float(np.mean(Y_targets * Y_targets))
    return {
        "node_feats": torch.from_numpy(X_feats),
        "targets": torch.from_numpy(Y_targets),
        "L_null": l_null,
        "regime": regime,
        "N": int(N),
        "topology": topo,
        "mean_R_sync": float(np.mean(sync_indices)),
    }


def make_graph_geom_batch(topo: Dict[str, object], batch_size: int, device: torch.device) -> Dict[str, object]:
    """Expand static connectome topology into a batched geometry cache for graph operators."""
    N = topo["adj_1hop"].shape[0]
    eye = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
    return {
        "B": batch_size,
        "N": N,
        "adj_1hop": torch.from_numpy(topo["adj_1hop"]).to(device).unsqueeze(0).expand(batch_size, -1, -1),
        "adj_2hop": torch.from_numpy(topo["adj_2hop"]).to(device).unsqueeze(0).expand(batch_size, -1, -1),
        "lap_vecs": torch.from_numpy(topo["lap_vecs"]).to(device).unsqueeze(0).expand(batch_size, -1, -1),
        "lap_vals": torch.from_numpy(topo["lap_vals"]).to(device).unsqueeze(0).expand(batch_size, -1),
        "topo_pair_feat": torch.from_numpy(topo["topo_pair_feat"]).to(device).unsqueeze(0).expand(batch_size, -1, -1, -1),
        "pair_mask": ~eye,
    }
