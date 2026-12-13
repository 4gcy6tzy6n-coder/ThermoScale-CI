"""Real C. elegans somatic connectome (N=280) loader, null-control builders, and FHN dynamics."""

from __future__ import annotations

import csv
import io
import math
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch

CONNECTOME_DIR = Path(__file__).resolve().parents[1] / "data" / "connectome"
CELEGANS_URL = "https://raw.githubusercontent.com/openworm/c302/master/c302/data/herm_full_edgelist.csv"
PHARYNX_RE = re.compile(r"^(I[1-6]|M[1-5]|MC|MI|NSM)[LR]?$")

# Canonical bilateral command-interneuron pairs in C. elegans somatic connectome
BILATERAL_COMMAND_HUBS: List[Tuple[str, str]] = [
    ("AVAL", "AVAR"),
    ("AVBL", "AVBR"),
    ("AVDL", "AVDR"),
    ("AVEL", "AVER"),
    ("PVCL", "PVCR"),
    ("DVA", "AIBR"),
]


def download_celegans_edgelist(data_dir: Path = CONNECTOME_DIR) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    local_path = data_dir / "herm_full_edgelist.csv"
    if local_path.exists() and local_path.stat().st_size > 10000:
        return local_path
    req = urllib.request.Request(CELEGANS_URL, headers={"User-Agent": "InterPhase-Research/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    local_path.write_bytes(data)
    return local_path


def _extract_graph_matrices(
    G: nx.Graph,
    node_list: List[str],
    adj_chem_raw: Optional[np.ndarray] = None,
    adj_elec_raw: Optional[np.ndarray] = None,
    M_spec: int = 24,
) -> Dict[str, object]:
    N = len(node_list)
    idx_map = {n: i for i, n in enumerate(node_list)}
    adj = np.zeros((N, N), dtype=np.float32)
    for u, v, d in G.edges(data=True):
        i, j = idx_map[u], idx_map[v]
        w = float(d.get("weight", 1.0))
        adj[i, j] = w
        adj[j, i] = w
    np.fill_diagonal(adj, 0.0)

    # Topological invariants
    comms = list(nx.community.greedy_modularity_communities(G, weight="weight"))
    modularity_Q = float(nx.community.modularity(G, comms, weight="weight"))
    G_unw = nx.Graph(G)
    clustering_C = float(nx.average_clustering(G_unw))
    if nx.is_connected(G_unw):
        mean_path_L = float(nx.average_shortest_path_length(G_unw))
    else:
        comp_lens = [
            nx.average_shortest_path_length(G_unw.subgraph(c))
            for c in nx.connected_components(G_unw)
            if len(c) > 1
        ]
        mean_path_L = float(np.mean(comp_lens)) if comp_lens else float(N)

    # Symmetric normalized 1-hop and 2-hop propagation matrices
    deg = adj.sum(axis=-1, keepdims=True)
    inv_sqrt_deg = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-6)), 0.0)
    adj_1hop = (adj * inv_sqrt_deg * inv_sqrt_deg.T).astype(np.float32)
    adj_2raw = adj_1hop @ adj_1hop
    np.fill_diagonal(adj_2raw, 0.0)
    row_s2 = adj_2raw.sum(axis=-1, keepdims=True)
    adj_2hop = np.where(row_s2 > 1e-6, adj_2raw / np.maximum(row_s2, 1e-6), 0.0).astype(np.float32)

    if adj_chem_raw is not None and adj_elec_raw is not None:
        d_c = adj_chem_raw.sum(axis=-1, keepdims=True)
        inv_c = np.where(d_c > 0, 1.0 / np.sqrt(np.maximum(d_c, 1e-6)), 0.0)
        adj_chem_norm = (adj_chem_raw * inv_c * inv_c.T).astype(np.float32)
        d_e = adj_elec_raw.sum(axis=-1, keepdims=True)
        inv_e = np.where(d_e > 0, 1.0 / np.sqrt(np.maximum(d_e, 1e-6)), 0.0)
        adj_elec_norm = (adj_elec_raw * inv_e * inv_e.T).astype(np.float32)
    else:
        adj_chem_norm = adj_1hop
        adj_elec_norm = adj_1hop

    # Normalized graph Laplacian L_sym = I - D^-1/2 A D^-1/2
    L_sym = np.eye(N, dtype=np.float64) - adj_1hop.astype(np.float64)
    eigvals, eigvecs = np.linalg.eigh(L_sym)
    M_use = min(M_spec, N)
    lap_vals = eigvals[:M_use].astype(np.float32)
    lap_vecs = eigvecs[:, :M_use].astype(np.float32)
    mu_2 = float(eigvals[1]) if N > 1 else 0.0

    # Shortest-path distance matrix on unweighted topology for GlobalEquivAttn bias
    sp_dict = dict(nx.all_pairs_shortest_path_length(G_unw))
    sp_mat = np.full((N, N), float(N), dtype=np.float32)
    for u, dmap in sp_dict.items():
        ui = idx_map[u]
        for v, dv in dmap.items():
            sp_mat[ui, idx_map[v]] = float(dv)
    np.fill_diagonal(sp_mat, 0.0)
    adj_bin = (adj > 0).astype(np.float32)
    topo_pair_feat = np.stack([adj_bin, np.exp(-0.5 * sp_mat)], axis=-1).astype(np.float32)

    # Identify hub pairs (bilateral command interneurons if present, else top-degree pairs)
    hub_pairs: List[Tuple[int, int]] = []
    if all((a in idx_map and b in idx_map) for a, b in BILATERAL_COMMAND_HUBS):
        hub_pairs = [(idx_map[a], idx_map[b]) for a, b in BILATERAL_COMMAND_HUBS]
    else:
        top12 = [idx_map[n] for n, _ in sorted(G_unw.degree(), key=lambda x: -x[1])[:12]]
        hub_pairs = [(top12[2 * k], top12[2 * k + 1]) for k in range(6)]

    deg_unw = adj_bin.sum(axis=-1)
    deg_norm = (deg_unw / max(float(np.max(deg_unw)), 1.0)).astype(np.float32)
    mean_deg_1 = float(adj_bin.sum()) / float(N)
    mean_deg_2 = float((adj_2raw > 1e-4).sum()) / float(N)

    return {
        "N": N,
        "E": int(G_unw.number_of_edges()),
        "node_names": node_list,
        "adj": adj,
        "adj_1hop": adj_1hop,
        "adj_2hop": adj_2hop,
        "adj_chem": adj_chem_norm,
        "adj_elec": adj_elec_norm,
        "lap_vecs": lap_vecs,
        "lap_vals": lap_vals,
        "topo_pair_feat": topo_pair_feat,
        "hub_pairs": hub_pairs,
        "deg_norm": deg_norm,
        "modularity_Q": modularity_Q,
        "clustering_C": clustering_C,
        "mean_path_L": mean_path_L,
        "algebraic_connectivity_mu2": mu_2,
        "mean_deg_1": mean_deg_1,
        "mean_deg_2": mean_deg_2,
    }


def load_celegans_connectome(M_spec: int = 24) -> Dict[str, object]:
    """Load the 280-neuron C. elegans somatic connectome (OpenWorm herm_full_edgelist.csv)."""
    path = download_celegans_edgelist()
    rows = list(csv.DictReader(io.StringIO(path.read_text())))
    all_nodes = sorted({r["Source"].strip() for r in rows} | {r["Target"].strip() for r in rows})
    somatic = {n for n in all_nodes if n[0].isupper() and not PHARYNX_RE.match(n)}

    G = nx.Graph()
    G_chem = nx.Graph()
    G_elec = nx.Graph()
    for n in sorted(somatic):
        G.add_node(n)
        G_chem.add_node(n)
        G_elec.add_node(n)

    for r in rows:
        u, v = r["Source"].strip(), r["Target"].strip()
        if u not in somatic or v not in somatic or u == v:
            continue
        w = math.log1p(max(float(r["Weight"].strip()), 0.0))
        t = r["Type"].strip()
        if G.has_edge(u, v):
            G[u][v]["weight"] += w
        else:
            G.add_edge(u, v, weight=w)
        if t == "chemical":
            G_chem.add_edge(u, v, weight=(G_chem[u][v]["weight"] + w if G_chem.has_edge(u, v) else w))
        elif t == "electrical":
            G_elec.add_edge(u, v, weight=(G_elec[u][v]["weight"] + w if G_elec.has_edge(u, v) else w))

    lcc_nodes = sorted(max(nx.connected_components(G), key=len))
    Gs = G.subgraph(lcc_nodes).copy()
    idx_map = {n: i for i, n in enumerate(lcc_nodes)}
    N = len(lcc_nodes)
    adj_c = np.zeros((N, N), dtype=np.float32)
    adj_e = np.zeros((N, N), dtype=np.float32)
    for u, v, d in G_chem.subgraph(lcc_nodes).edges(data=True):
        i, j = idx_map[u], idx_map[v]
        adj_c[i, j] = d["weight"]
        adj_c[j, i] = d["weight"]
    for u, v, d in G_elec.subgraph(lcc_nodes).edges(data=True):
        i, j = idx_map[u], idx_map[v]
        adj_e[i, j] = d["weight"]
        adj_e[j, i] = d["weight"]

    topo = _extract_graph_matrices(Gs, lcc_nodes, adj_chem_raw=adj_c, adj_elec_raw=adj_e, M_spec=M_spec)
    topo["nx_graph"] = Gs
    topo["topology_name"] = "celegans_somatic"
    return topo


def build_celegans_null_control(
    real_topo: Dict[str, object],
    control_type: str = "rewired",
    seed: int = 42,
    M_spec: int = 24,
) -> Dict[str, object]:
    """Construct matched-size (N=280, E=3358) Maslov-Sneppen rewired or Erdos-Renyi null control."""
    node_list = list(real_topo["node_names"])
    N = len(node_list)
    E = int(real_topo["E"])
    G_real: nx.Graph = real_topo["nx_graph"]

    if control_type == "rewired":
        for attempt in range(8):
            G_ctrl = G_real.copy()
            nx.double_edge_swap(G_ctrl, nswap=6 * E, max_tries=60 * E, seed=seed + attempt * 13)
            if nx.is_connected(G_ctrl):
                break
        # Re-assign original edge weight distribution shuffled randomly across edges
        rng = np.random.default_rng(seed + 5)
        weights = [d["weight"] for _, _, d in G_real.edges(data=True)]
        rng.shuffle(weights)
        for (u, v), w in zip(G_ctrl.edges(), weights):
            G_ctrl[u][v]["weight"] = float(w)
    elif control_type == "erdos_renyi":
        for attempt in range(20):
            G_raw = nx.gnm_random_graph(N, E, seed=seed + attempt * 17)
            if nx.is_connected(G_raw):
                break
        G_ctrl = nx.relabel_nodes(G_raw, {i: node_list[i] for i in range(N)})
        rng = np.random.default_rng(seed + 9)
        weights = [d["weight"] for _, _, d in G_real.edges(data=True)]
        rng.shuffle(weights)
        for (u, v), w in zip(G_ctrl.edges(), weights):
            G_ctrl[u][v]["weight"] = float(w)
    else:
        raise ValueError(f"Unknown control_type: {control_type}")

    topo = _extract_graph_matrices(G_ctrl, node_list, M_spec=M_spec)
    topo["topology_name"] = control_type
    return topo


def _celegans_fhn_rhs(
    v: np.ndarray,
    w: np.ndarray,
    topo: Dict[str, object],
    regime: str,
) -> Tuple[np.ndarray, np.ndarray]:
    dv_int = v - (v ** 3) / 3.0 - w
    dw_int = 0.08 * (v + 0.7 - 0.8 * w)

    adj_1 = topo["adj_1hop"]
    adj_2 = topo["adj_2hop"]
    adj_elec = topo["adj_elec"]
    adj_chem = topo["adj_chem"]
    lap_v = topo["lap_vecs"]
    lap_mu = topo["lap_vals"]
    hubs = topo["hub_pairs"]

    if regime == "synaptic_gap":
        # Local 1-hop gap-junction linear diffusion + chemical thresholded transmission
        dv_coup = 0.85 * (adj_elec @ v - v) + 1.20 * (adj_chem @ np.tanh(1.7 * v))
        dw_coup = 0.25 * (adj_1 @ w)
    elif regime == "polysynaptic_wave":
        # 2-hop polysynaptic interneuron cascade + low-mode global background wave
        syn1 = np.tanh(1.5 * v)
        syn2 = np.tanh(1.5 * (adj_1 @ v))
        k_m = min(8, lap_v.shape[1])
        sp_w = np.exp(-3.0 * lap_mu[:k_m])
        gl_field = lap_v[:, :k_m] @ (sp_w * (lap_v[:, :k_m].T @ np.tanh(1.4 * v)))
        dv_coup = 0.40 * (adj_1 @ syn1) + 1.65 * (adj_2 @ syn2) + 0.45 * gl_field
        dw_coup = 0.35 * (adj_2 @ w)
    elif regime == "command_hub_gating":
        # Sparse local 1-hop synaptic background + strong bilateral command-interneuron hub gating
        dv_coup = 0.35 * (adj_1 @ np.tanh(v))
        dw_coup = np.zeros_like(w)
        for i_h, j_h in hubs:
            delta_ij = math.tanh(2.2 * (v[j_h] - v[i_h])) + 0.65 * math.sin(1.8 * v[j_h])
            delta_ji = math.tanh(2.2 * (v[i_h] - v[j_h])) + 0.65 * math.sin(1.8 * v[i_h])
            dv_coup[i_h] += 2.6 * delta_ij
            dv_coup[j_h] += 2.6 * delta_ji
            dw_coup[i_h] += 0.9 * (w[j_h] - w[i_h])
            dw_coup[j_h] += 0.9 * (w[i_h] - w[j_h])
    else:
        raise ValueError(f"Unknown C. elegans dynamics regime: {regime}")

    return dv_int + dv_coup, dw_int + dw_coup


def simulate_celegans_dynamics(
    topo: Dict[str, object],
    regime: str,
    num_samples: int = 160,
    seed: int = 0,
    dt: float = 0.25,
    n_rk_steps: int = 3,
) -> Dict[str, object]:
    """Generate permutation-equivariant FHN neural dynamics dataset on a 280-neuron connectome."""
    N = int(topo["N"])
    rng = np.random.default_rng(seed + 42)

    # Strictly permutation-equivariant 10-dim node tags:
    # [v0, w0, deg_norm, 6 bilateral hub-pair one-hots, 1 background flag]
    hub_tag = np.zeros((N, 7), dtype=np.float32)
    for idx_pair, (i_h, j_h) in enumerate(topo["hub_pairs"]):
        if idx_pair < 6:
            hub_tag[i_h, idx_pair] = 1.0
            hub_tag[j_h, idx_pair] = 1.0
    for i in range(N):
        if hub_tag[i].sum() == 0:
            hub_tag[i, 6] = 1.0

    deg_norm = topo["deg_norm"]
    X_feats = np.zeros((num_samples, N, 10), dtype=np.float32)
    Y_targets = np.zeros((num_samples, N, 2), dtype=np.float32)
    sync_indices = []

    for b in range(num_samples):
        if regime == "polysynaptic_wave":
            base_phase = rng.uniform(-1.0, 1.0)
            v0 = base_phase + 0.70 * rng.normal(size=N)
            w0 = 0.25 * base_phase + 0.45 * rng.normal(size=N)
        else:
            v0 = rng.uniform(-1.5, 1.5, size=N)
            w0 = rng.uniform(-0.8, 0.8, size=N)

        v, w = v0.copy(), w0.copy()
        for _ in range(n_rk_steps):
            k1v, k1w = _celegans_fhn_rhs(v, w, topo, regime)
            k2v, k2w = _celegans_fhn_rhs(v + 0.5 * dt * k1v, w + 0.5 * dt * k1w, topo, regime)
            k3v, k3w = _celegans_fhn_rhs(v + 0.5 * dt * k2v, w + 0.5 * dt * k2w, topo, regime)
            k4v, k4w = _celegans_fhn_rhs(v + dt * k3v, w + dt * k3w, topo, regime)
            v = v + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
            w = w + (dt / 6.0) * (k1w + 2 * k2w + 2 * k3w + k4w)

        theta = np.arctan2(w, v)
        sync_indices.append(float(np.abs(np.mean(np.exp(1j * theta)))))

        X_feats[b, :, 0] = v0.astype(np.float32)
        X_feats[b, :, 1] = w0.astype(np.float32)
        X_feats[b, :, 2] = deg_norm
        X_feats[b, :, 3:10] = hub_tag

        Y_targets[b, :, 0] = (v - v0).astype(np.float32)
        Y_targets[b, :, 1] = (w - w0).astype(np.float32)

    l_null = float(np.mean(Y_targets * Y_targets))
    return {
        "node_feats": torch.from_numpy(X_feats),
        "targets": torch.from_numpy(Y_targets),
        "L_null": l_null,
        "regime": regime,
        "N": N,
        "topology": topo,
        "mean_R_sync": float(np.mean(sync_indices)),
    }
