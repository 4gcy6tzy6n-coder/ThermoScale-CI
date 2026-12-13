"""Search engines: Isolated Oracle, Coupled DARTS, Adiabatic Decoupled InterPhase, FairNAS, SPOS, and Law 2 Pruning."""

from __future__ import annotations

import gc
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .geometry import build_cubic_ewald_shells, precompute_geometry_cache
from .operators import InterPhaseModel


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def prepare_3d_batches(
    dataset: Dict[str, object],
    train_end: int,
    val_end: int,
    batch_size: int,
    device: torch.device,
    r_short: float = 1.75,
    r_mid: float = 2.40,
    kmax2: int = 18,
) -> Dict[str, object]:
    """Slice train/val/test tensors and precompute geometry caches once on device."""
    pos = dataset["pos"].to(device)
    feats = dataset["node_feats"].to(device)
    forces = dataset["forces"].to(device)
    L_null = float(dataset["L_null"])
    shells = build_cubic_ewald_shells(kmax2=kmax2, device=device)

    def make_split(a: int, b: int) -> List[Dict[str, object]]:
        batches = []
        for s in range(a, b, batch_size):
            e = min(s + batch_size, b)
            p_b = pos[s:e]
            geom = precompute_geometry_cache(
                p_b, r_short=r_short, r_mid=r_mid, kmax2=kmax2, ewald_shells=shells
            )
            batches.append({"node_feats": feats[s:e], "target": forces[s:e], "geom": geom})
        return batches

    train_b = make_split(0, train_end)
    val_b = make_split(train_end, val_end)
    test_b = make_split(val_end, pos.shape[0])
    mean_deg_s = float(np.mean([b["geom"]["mean_deg_short"] for b in train_b]))
    mean_deg_m = float(np.mean([b["geom"]["mean_deg_mid"] for b in train_b]))
    return {
        "train": train_b,
        "val": val_b,
        "test": test_b,
        "L_null": L_null,
        "mean_deg_short": mean_deg_s,
        "mean_deg_mid": mean_deg_m,
        "in_dim": int(feats.shape[-1]),
        "out_dim": int(forces.shape[-1]),
    }


def prepare_graph_batches(
    dataset: Dict[str, object],
    train_end: int,
    val_end: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, object]:
    """Prepare pre-cached graph batches for POC-C3 connectome dynamics."""
    from .connectome_sim import make_graph_geom_batch

    feats = dataset["node_feats"].to(device)
    targets = dataset["targets"].to(device)
    L_null = float(dataset["L_null"])
    topo = dataset["topology"]

    def make_split(a: int, b: int) -> List[Dict[str, object]]:
        batches = []
        for s in range(a, b, batch_size):
            e = min(s + batch_size, b)
            geom = make_graph_geom_batch(topo, batch_size=(e - s), device=device)
            batches.append({"node_feats": feats[s:e], "target": targets[s:e], "geom": geom})
        return batches

    return {
        "train": make_split(0, train_end),
        "val": make_split(train_end, val_end),
        "test": make_split(val_end, feats.shape[0]),
        "L_null": L_null,
        "mean_deg_short": float(topo["mean_deg_1"]),
        "mean_deg_mid": float(topo["mean_deg_2"]),
        "in_dim": int(feats.shape[-1]),
        "out_dim": int(targets.shape[-1]),
    }


@torch.no_grad()
def evaluate_single_path_nmse(
    model: InterPhaseModel,
    batches: List[Dict[str, object]],
    L_null: float,
    path_indices: Sequence[int],
) -> float:
    model.eval()
    sq_err = 0.0
    n_elems = 0
    for b in batches:
        pred = model.forward_single_path(b["node_feats"], b["geom"], path_indices)
        diff = pred - b["target"]
        sq_err += float((diff * diff).sum().item())
        n_elems += int(diff.numel())
    model.train()
    return (sq_err / float(max(n_elems, 1))) / max(L_null, 1e-12)


@torch.no_grad()
def evaluate_coupled_nmse(
    model: InterPhaseModel,
    batches: List[Dict[str, object]],
    L_null: float,
    probs_per_layer: torch.Tensor,
) -> float:
    model.eval()
    sq_err = 0.0
    n_elems = 0
    for b in batches:
        pred = model.forward_coupled_mixture(b["node_feats"], b["geom"], probs_per_layer)
        diff = pred - b["target"]
        sq_err += float((diff * diff).sum().item())
        n_elems += int(diff.numel())
    model.train()
    return (sq_err / float(max(n_elems, 1))) / max(L_null, 1e-12)


def _sync_mps(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()


def _peak_mps_mb(device: torch.device) -> float:
    if device.type == "mps":
        return float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0)
    return 0.0


def train_isolated_operator(
    op_names: Sequence[str],
    path_indices: Sequence[int],
    splits: Dict[str, object],
    device: torch.device,
    mode: str = "3d",
    hidden_dim: int = 48,
    steps: int = 240,
    lr: float = 3e-3,
    seed: int = 42,
    return_model: bool = False,
    use_per_op_adapter: bool = False,
) -> Dict[str, object]:
    """Train an isolated discrete single-path architecture (specialist oracle)."""
    set_seed(seed)
    # Build ONLY the operators used in path_indices to keep memory and budget strictly fair
    unique_ops = []
    remap = {}
    for idx in path_indices:
        name = op_names[idx]
        if name not in remap:
            remap[name] = len(unique_ops)
            unique_ops.append(name)
    remapped_path = [remap[op_names[idx]] for idx in path_indices]

    model = InterPhaseModel(
        op_names=unique_ops,
        num_layers=len(path_indices),
        in_dim=splits["in_dim"],
        hidden_dim=hidden_dim,
        out_dim=splits["out_dim"],
        mode=mode,
        use_per_op_adapter=use_per_op_adapter,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)

    train_b = splits["train"]
    L_null = splits["L_null"]
    _sync_mps(device)
    t0 = time.perf_counter()

    model.train()
    for step in range(steps):
        b = train_b[step % len(train_b)]
        opt.zero_grad(set_to_none=True)
        pred = model.forward_single_path(b["node_feats"], b["geom"], remapped_path)
        loss = ((pred - b["target"]) ** 2).mean() / L_null
        if loss.requires_grad:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    _sync_mps(device)
    wall_s = time.perf_counter() - t0
    val_nmse = evaluate_single_path_nmse(model, splits["val"], L_null, remapped_path)
    test_nmse = evaluate_single_path_nmse(model, splits["test"], L_null, remapped_path)
    mem_mb = _peak_mps_mb(device)
    n_params = model.count_params()

    out: Dict[str, object] = {
        "val_nmse": float(val_nmse),
        "test_nmse": float(test_nmse),
        "wall_s": float(wall_s),
        "params": int(n_params),
        "mps_mb": float(mem_mb),
    }
    if return_model:
        out["model"] = model
        out["remapped_path"] = remapped_path
    else:
        del model, opt, sched
    return out


def run_coupled_darts(
    op_names: Sequence[str],
    num_layers: int,
    costs_vec: Sequence[float],
    lam: float,
    T_ent: float,
    splits: Dict[str, object],
    device: torch.device,
    mode: str = "3d",
    hidden_dim: int = 48,
    steps: int = 240,
    lr_w: float = 3e-3,
    lr_theta: Optional[float] = None,
    eta_ratio: float = 1.0,
    seed: int = 42,
    use_per_op_adapter: bool = False,
) -> Dict[str, object]:
    """Continuous softmax DARTS optimizing W and theta jointly from step 0."""
    set_seed(seed)
    K = len(op_names)
    model = InterPhaseModel(
        op_names=op_names,
        num_layers=num_layers,
        in_dim=splits["in_dim"],
        hidden_dim=hidden_dim,
        out_dim=splits["out_dim"],
        mode=mode,
        use_per_op_adapter=use_per_op_adapter,
    ).to(device)
    theta = nn.Parameter(torch.zeros(num_layers, K, device=device))
    c_t = torch.tensor(costs_vec, dtype=torch.float32, device=device)
    eff_lr_theta = (lr_w * eta_ratio) if lr_theta is None else lr_theta

    opt_w = torch.optim.AdamW(model.parameters(), lr=lr_w, weight_decay=1e-4)
    opt_theta = torch.optim.AdamW([theta], lr=eff_lr_theta, weight_decay=0.0)

    train_b = splits["train"]
    val_b = splits["val"]
    L_null = splits["L_null"]

    _sync_mps(device)
    t0 = time.perf_counter()
    model.train()

    for step in range(steps):
        b_tr = train_b[step % len(train_b)]
        b_va = val_b[step % len(val_b)]

        # Weight step on continuous mixture
        opt_w.zero_grad(set_to_none=True)
        probs = torch.softmax(theta, dim=-1)
        pred_tr = model.forward_coupled_mixture(b_tr["node_feats"], b_tr["geom"], probs.detach())
        loss_w = ((pred_tr - b_tr["target"]) ** 2).mean() / L_null
        loss_w.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt_w.step()

        # Architecture logit step on validation batch + Eq. (1) free energy
        opt_theta.zero_grad(set_to_none=True)
        probs = torch.softmax(theta, dim=-1)
        pred_va = model.forward_coupled_mixture(b_va["node_feats"], b_va["geom"], probs)
        loss_va = ((pred_va - b_va["target"]) ** 2).mean() / L_null
        cost_term = lam * (probs * c_t.unsqueeze(0)).sum()
        ent_term = T_ent * (probs * torch.log(probs.clamp_min(1e-12))).sum()
        loss_arch = loss_va + cost_term + ent_term
        loss_arch.backward()
        opt_theta.step()

    _sync_mps(device)
    wall_s = time.perf_counter() - t0

    with torch.no_grad():
        probs_final = torch.softmax(theta, dim=-1)
        winner_path = [int(x) for x in torch.argmax(theta, dim=-1).cpu().tolist()]
        logits_np = theta.detach().cpu().numpy()
        probs_np = probs_final.detach().cpu().numpy()

    # Evaluate both continuous mixture and Top-1 pruned test nMSE
    mix_test_nmse = evaluate_coupled_nmse(model, splits["test"], L_null, probs_final)
    top1_test_nmse = evaluate_single_path_nmse(model, splits["test"], L_null, winner_path)
    mem_mb = _peak_mps_mb(device)

    del model, theta, opt_w, opt_theta
    return {
        "winner_path": winner_path,
        "logits": logits_np.tolist(),
        "probs": probs_np.tolist(),
        "mix_test_nmse": float(mix_test_nmse),
        "test_nmse": float(top1_test_nmse),
        "wall_s": float(wall_s),
        "mps_mb": float(mem_mb),
    }


def _all_paths(num_ops: int, num_layers: int) -> List[Tuple[int, ...]]:
    if num_layers == 1:
        return [(k,) for k in range(num_ops)]
    sub = _all_paths(num_ops, num_layers - 1)
    return [(k,) + s for k in range(num_ops) for s in sub]


def run_decoupled_interphase(
    op_names: Sequence[str],
    num_layers: int,
    costs_vec: Sequence[float],
    lam: float,
    T_ent: float,
    splits: Dict[str, object],
    device: torch.device,
    mode: str = "3d",
    hidden_dim: int = 48,
    warmup_steps: int = 200,
    select_steps: int = 80,
    finetune_steps: int = 40,
    lr_w: float = 3e-3,
    lr_theta: float = 0.22,
    mc_samples: int = 4,
    seed: int = 42,
    allowed_ops_per_layer: Optional[Sequence[Sequence[int]]] = None,
    use_per_op_adapter: bool = False,
    selection_mode: str = "reinforce",
) -> Dict[str, object]:
    """Adiabatic two-timescale InterPhase search (uniform warmup -> discrete REINFORCE or direct val -> Top-1)."""
    set_seed(seed)
    K = len(op_names)
    model = InterPhaseModel(
        op_names=op_names,
        num_layers=num_layers,
        in_dim=splits["in_dim"],
        hidden_dim=hidden_dim,
        out_dim=splits["out_dim"],
        mode=mode,
        use_per_op_adapter=use_per_op_adapter,
    ).to(device)
    opt_w = torch.optim.AdamW(model.parameters(), lr=lr_w, weight_decay=1e-4)
    sched_w = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_w, T_max=max(warmup_steps, 1), eta_min=lr_w * 0.25
    )

    if allowed_ops_per_layer is None:
        allowed = [list(range(K)) for _ in range(num_layers)]
    else:
        allowed = [list(a) for a in allowed_ops_per_layer]

    # Mask disallowed ops with -1e9
    theta_mask = torch.full((num_layers, K), -1e9, device=device)
    for ell, allow in enumerate(allowed):
        theta_mask[ell, allow] = 0.0

    theta = nn.Parameter(torch.zeros(num_layers, K, device=device))
    opt_theta = torch.optim.Adam([theta], lr=lr_theta)
    c_t = torch.tensor(costs_vec, dtype=torch.float32, device=device)

    train_b = splits["train"]
    val_b = splits["val"]
    L_null = splits["L_null"]
    rng = np.random.default_rng(seed + 17)

    _sync_mps(device)
    t0 = time.perf_counter()

    # Stage 1: Uniform balanced single-path warmup (Law 3)
    model.train()
    if num_layers == 1:
        active_k = allowed[0]
        perm_buf: List[int] = []
        for step in range(warmup_steps):
            if not perm_buf:
                perm_buf = list(rng.permutation(active_k))
            op_idx = int(perm_buf.pop())
            b = train_b[step % len(train_b)]
            opt_w.zero_grad(set_to_none=True)
            pred = model.forward_single_path(b["node_feats"], b["geom"], [op_idx])
            loss = ((pred - b["target"]) ** 2).mean() / L_null
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_w.step()
            sched_w.step()
    else:
        # Balanced per-layer permutation sampling (FairNAS-style single-path equilibration)
        layer_perms: List[List[int]] = [[] for _ in range(num_layers)]
        for step in range(warmup_steps):
            path = []
            for ell in range(num_layers):
                if not layer_perms[ell]:
                    layer_perms[ell] = list(rng.permutation(allowed[ell]))
                path.append(int(layer_perms[ell].pop()))
            b = train_b[step % len(train_b)]
            opt_w.zero_grad(set_to_none=True)
            pred = model.forward_single_path(b["node_feats"], b["geom"], path)
            loss = ((pred - b["target"]) ** 2).mean() / L_null
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_w.step()
            sched_w.step()

    total_paths = 1
    for allow in allowed:
        total_paths *= len(allow)
    eff_mode = ("direct" if total_paths <= 16 else "reinforce") if selection_mode == "auto" else selection_mode

    # Stage 2: Adiabatic discrete selection (exact direct val for 2^L <= 16, or discrete REINFORCE)
    model.eval()
    if eff_mode == "direct":
        candidates: List[Tuple[int, ...]] = [()]
        for ell in range(num_layers):
            candidates = [c + (idx,) for c in candidates for idx in allowed[ell]]
        best_cand = candidates[0]
        best_F = float("inf")
        cand_F: List[float] = []
        for cand in candidates:
            val_l = evaluate_single_path_nmse(model, val_b, L_null, cand)
            cost_c = sum(float(costs_vec[idx]) for idx in cand)
            F_c = val_l + lam * cost_c
            cand_F.append(F_c)
            if F_c < best_F:
                best_F = F_c
                best_cand = cand
        winner_path = list(best_cand)
        F_arr = np.asarray(cand_F, dtype=np.float64)
        temp_scale = max(float(T_ent), 1e-6)
        weights = np.exp(np.clip(-(F_arr - np.min(F_arr)) / temp_scale, -60.0, 0.0))
        weights /= np.sum(weights)
        probs_np = np.zeros((num_layers, K), dtype=np.float64)
        logits_np = np.full((num_layers, K), -1e9, dtype=np.float64)
        if num_layers == 1:
            for cand, F_c in zip(candidates, cand_F):
                logits_np[0, cand[0]] = -F_c / temp_scale
            for cand, w_c in zip(candidates, weights):
                probs_np[0, cand[0]] = w_c
        else:
            for cand, w_c in zip(candidates, weights):
                for ell, idx in enumerate(cand):
                    probs_np[ell, idx] += w_c
            for ell in range(num_layers):
                for idx in allowed[ell]:
                    logits_np[ell, idx] = math.log(max(float(probs_np[ell, idx]), 1e-12))
    else:
        baseline: Optional[float] = None
        for step in range(select_steps):
            b_va = val_b[step % len(val_b)]
            masked_logits = theta + theta_mask
            probs = torch.softmax(masked_logits, dim=-1)

            # Sample mc_samples discrete paths and evaluate loss without weight grads
            sampled_paths: List[List[int]] = []
            rewards: List[float] = []
            with torch.no_grad():
                for _ in range(mc_samples):
                    path = []
                    path_cost = 0.0
                    for ell in range(num_layers):
                        p_ell = probs[ell].clamp_min(1e-9)
                        p_ell = p_ell / p_ell.sum()
                        idx = int(torch.multinomial(p_ell, 1).item())
                        path.append(idx)
                        path_cost += float(costs_vec[idx])
                    pred_va = model.forward_single_path(b_va["node_feats"], b_va["geom"], path)
                    l_va = float((((pred_va - b_va["target"]) ** 2).mean() / L_null).item())
                    rewards.append(l_va + lam * path_cost)
                    sampled_paths.append(path)

            mean_r = float(np.mean(rewards))
            baseline = mean_r if baseline is None else (0.85 * baseline + 0.15 * mean_r)

            opt_theta.zero_grad(set_to_none=True)
            log_probs = torch.log_softmax(masked_logits, dim=-1)
            probs_curr = torch.exp(log_probs)

            rf_loss = torch.tensor(0.0, device=device)
            for path, r_val in zip(sampled_paths, rewards):
                lp_sum = sum(log_probs[ell, path[ell]] for ell in range(num_layers))
                rf_loss = rf_loss + ((r_val - baseline) / float(mc_samples)) * lp_sum

            # Add exact variational entropy penalty + T * sum(p log p) per layer (masked safely)
            ent_loss = torch.tensor(0.0, device=device)
            for ell in range(num_layers):
                idx_a = allowed[ell]
                p_a = probs_curr[ell, idx_a]
                lp_a = log_probs[ell, idx_a]
                ent_loss = ent_loss + float(T_ent) * (p_a * lp_a).sum()

            (rf_loss + ent_loss).backward()
            opt_theta.step()

        with torch.no_grad():
            masked_logits = theta + theta_mask
            probs_final = torch.softmax(masked_logits, dim=-1)
            winner_path = [int(torch.argmax(masked_logits[ell]).item()) for ell in range(num_layers)]
            logits_np = masked_logits.detach().cpu().numpy()
            probs_np = probs_final.detach().cpu().numpy()

    # Stage 3: Top-1 Crystallized refinement
    if finetune_steps > 0:
        model.train()
        opt_ft = torch.optim.AdamW(model.parameters(), lr=lr_w * 0.4, weight_decay=1e-4)
        for fstep in range(finetune_steps):
            b = train_b[fstep % len(train_b)]
            opt_ft.zero_grad(set_to_none=True)
            pred = model.forward_single_path(b["node_feats"], b["geom"], winner_path)
            loss = ((pred - b["target"]) ** 2).mean() / L_null
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_ft.step()
        del opt_ft

    _sync_mps(device)
    wall_s = time.perf_counter() - t0
    test_nmse = evaluate_single_path_nmse(model, splits["test"], L_null, winner_path)
    mem_mb = _peak_mps_mb(device)

    del model, theta, opt_w, sched_w, opt_theta
    return {
        "winner_path": winner_path,
        "logits": logits_np.tolist(),
        "probs": probs_np.tolist(),
        "test_nmse": float(test_nmse),
        "wall_s": float(wall_s),
        "mps_mb": float(mem_mb),
        "selection_mode": eff_mode,
    }


def run_single_path_val_table(
    strategy: str,
    op_names: Sequence[str],
    splits: Dict[str, object],
    device: torch.device,
    mode: str = "3d",
    hidden_dim: int = 48,
    warmup_steps: int = 320,
    lr_w: float = 3e-3,
    seed: int = 42,
    use_per_op_adapter: bool = False,
) -> Dict[str, object]:
    """Train one FairNAS/SPOS 1-layer single-path supernet and return discrete validation nMSE for every op."""
    assert strategy in ("fairnas", "spos")
    set_seed(seed)
    K = len(op_names)
    model = InterPhaseModel(
        op_names=op_names,
        num_layers=1,
        in_dim=splits["in_dim"],
        hidden_dim=hidden_dim,
        out_dim=splits["out_dim"],
        mode=mode,
        use_per_op_adapter=use_per_op_adapter,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_w, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(warmup_steps, 1), eta_min=lr_w * 0.25)
    rng = np.random.default_rng(seed + 31)
    train_b = splits["train"]
    L_null = splits["L_null"]

    _sync_mps(device)
    t0 = time.perf_counter()
    model.train()
    perm_buf: List[int] = []
    for step in range(warmup_steps):
        if strategy == "fairnas":
            if not perm_buf:
                perm_buf = list(rng.permutation(K))
            op_idx = int(perm_buf.pop())
        else:
            op_idx = int(rng.integers(0, K))
        b = train_b[step % len(train_b)]
        opt.zero_grad(set_to_none=True)
        pred = model.forward_single_path(b["node_feats"], b["geom"], [op_idx])
        loss = ((pred - b["target"]) ** 2).mean() / L_null
        if loss.requires_grad:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    _sync_mps(device)
    wall_s = time.perf_counter() - t0
    val_nmses = [evaluate_single_path_nmse(model, splits["val"], L_null, [k]) for k in range(K)]
    mem_mb = _peak_mps_mb(device)
    del model, opt, sched
    return {"val_nmses": val_nmses, "wall_s": float(wall_s), "mps_mb": float(mem_mb)}


def run_decoupled_supernet_sweep(
    op_names: Sequence[str],
    costs_vec: Sequence[float],
    lams: Sequence[float],
    T_ent: float,
    splits: Dict[str, object],
    device: torch.device,
    mode: str = "3d",
    hidden_dim: int = 48,
    warmup_steps: int = 650,
    select_steps: int = 80,
    finetune_steps: int = 25,
    lr_w: float = 3e-3,
    lr_theta: float = 0.26,
    mc_samples: int = 4,
    seed: int = 42,
    use_per_op_adapter: bool = False,
) -> Dict[str, object]:
    """Leakage-free 1L phase-diagram sweep: warm up once independent of lambda, then Stage 2 REINFORCE + Stage 3 finetune per lambda."""
    set_seed(seed)
    K = len(op_names)
    model = InterPhaseModel(
        op_names=op_names,
        num_layers=1,
        in_dim=splits["in_dim"],
        hidden_dim=hidden_dim,
        out_dim=splits["out_dim"],
        mode=mode,
        use_per_op_adapter=use_per_op_adapter,
    ).to(device)
    opt_w = torch.optim.AdamW(model.parameters(), lr=lr_w, weight_decay=1e-4)
    sched_w = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_w, T_max=max(warmup_steps, 1), eta_min=lr_w * 0.25
    )

    train_b = splits["train"]
    val_b = splits["val"]
    L_null = splits["L_null"]
    rng_w = np.random.default_rng(seed + 17)

    _sync_mps(device)
    t0 = time.perf_counter()
    model.train()
    perm_buf: List[int] = []
    for step in range(warmup_steps):
        if not perm_buf:
            perm_buf = list(rng_w.permutation(K))
        op_idx = int(perm_buf.pop())
        b = train_b[step % len(train_b)]
        opt_w.zero_grad(set_to_none=True)
        pred = model.forward_single_path(b["node_feats"], b["geom"], [op_idx])
        loss = ((pred - b["target"]) ** 2).mean() / L_null
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt_w.step()
        sched_w.step()

    _sync_mps(device)
    warmup_wall_s = time.perf_counter() - t0
    warmup_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Precompute exact per-val-batch branch losses (Stage 2 keeps W frozen so mathematically exact)
    model.eval()
    val_batch_L = np.zeros((len(val_b), K), dtype=np.float64)
    with torch.no_grad():
        for bi, b_va in enumerate(val_b):
            for k in range(K):
                pv = model.forward_single_path(b_va["node_feats"], b_va["geom"], [k])
                val_batch_L[bi, k] = float((((pv - b_va["target"]) ** 2).mean() / L_null).item())
    val_L_mean = val_batch_L.mean(axis=0)
    c_arr = np.asarray(costs_vec, dtype=np.float64)

    per_lam: List[Dict[str, object]] = []
    peak_mps = _peak_mps_mb(device)

    for l_i, lam in enumerate(lams):
        t_sel = time.perf_counter()
        rng_sel = np.random.default_rng(seed + 100 + l_i)
        theta = nn.Parameter(torch.zeros(K, device=device))
        opt_theta = torch.optim.Adam([theta], lr=lr_theta)
        baseline: Optional[float] = None

        for step in range(select_steps):
            bi = step % len(val_b)
            probs = torch.softmax(theta, dim=-1)
            sampled_k: List[int] = []
            rewards: List[float] = []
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

        # Stage 3: restore equilibrated warmup snapshot and finetune winner path
        if finetune_steps > 0:
            model.load_state_dict({k: v.to(device) for k, v in warmup_state.items()})
            model.train()
            opt_ft = torch.optim.AdamW(model.parameters(), lr=lr_w * 0.4, weight_decay=1e-4)
            for fstep in range(finetune_steps):
                b = train_b[fstep % len(train_b)]
                opt_ft.zero_grad(set_to_none=True)
                pred = model.forward_single_path(b["node_feats"], b["geom"], [winner])
                loss = ((pred - b["target"]) ** 2).mean() / L_null
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt_ft.step()
            del opt_ft

        _sync_mps(device)
        sel_wall = time.perf_counter() - t_sel
        test_nmse = evaluate_single_path_nmse(model, splits["test"], L_null, [winner])
        peak_mps = max(peak_mps, _peak_mps_mb(device))
        F_vec = val_L_mean + float(lam) * c_arr
        direct_winner = int(np.argmin(F_vec))
        direct_logits = (-F_vec / max(float(T_ent), 1e-6)).tolist()
        per_lam.append({
            "lam": float(lam),
            "winner": winner,
            "logits": logits_np.tolist(),
            "probs": probs_np.tolist(),
            "direct_winner": direct_winner,
            "direct_logits": direct_logits,
            "test_nmse": float(test_nmse),
            "wall_s": float(sel_wall),
        })
        del theta, opt_theta

    del model, opt_w, sched_w, warmup_state
    return {
        "warmup_wall_s": float(warmup_wall_s),
        "val_L_mean": val_L_mean.tolist(),
        "per_lam": per_lam,
        "mps_mb": float(peak_mps),
    }


def run_fairnas_or_spos(
    strategy: str,
    op_names: Sequence[str],
    num_layers: int,
    costs_vec: Sequence[float],
    lam: float,
    splits: Dict[str, object],
    device: torch.device,
    mode: str = "3d",
    hidden_dim: int = 48,
    warmup_steps: int = 200,
    finetune_steps: int = 40,
    lr_w: float = 3e-3,
    seed: int = 42,
    allowed_ops_per_layer: Optional[Sequence[Sequence[int]]] = None,
    use_per_op_adapter: bool = False,
) -> Dict[str, object]:
    """Independent FairNAS / SPOS baselines (never optimize Eq. (1)'s REINFORCE objective)."""
    assert strategy in ("fairnas", "spos")
    set_seed(seed)
    K = len(op_names)
    model = InterPhaseModel(
        op_names=op_names,
        num_layers=num_layers,
        in_dim=splits["in_dim"],
        hidden_dim=hidden_dim,
        out_dim=splits["out_dim"],
        mode=mode,
        use_per_op_adapter=use_per_op_adapter,
    ).to(device)
    opt_w = torch.optim.AdamW(model.parameters(), lr=lr_w, weight_decay=1e-4)
    sched_w = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_w, T_max=max(warmup_steps, 1), eta_min=lr_w * 0.25
    )

    if allowed_ops_per_layer is None:
        allowed = [list(range(K)) for _ in range(num_layers)]
    else:
        allowed = [list(a) for a in allowed_ops_per_layer]

    train_b = splits["train"]
    val_b = splits["val"]
    L_null = splits["L_null"]
    rng = np.random.default_rng(seed + 31)

    _sync_mps(device)
    t0 = time.perf_counter()
    model.train()

    layer_perms: List[List[int]] = [[] for _ in range(num_layers)]
    for step in range(warmup_steps):
        path = []
        for ell in range(num_layers):
            if strategy == "fairnas":
                if not layer_perms[ell]:
                    layer_perms[ell] = list(rng.permutation(allowed[ell]))
                path.append(int(layer_perms[ell].pop()))
            else:
                path.append(int(rng.choice(allowed[ell])))
        b = train_b[step % len(train_b)]
        opt_w.zero_grad(set_to_none=True)
        pred = model.forward_single_path(b["node_feats"], b["geom"], path)
        loss = ((pred - b["target"]) ** 2).mean() / L_null
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt_w.step()
        sched_w.step()

    # Discrete validation evaluation over candidate space (direct val argmin, no REINFORCE)
    # Build Cartesian product of allowed ops per layer
    candidates: List[Tuple[int, ...]] = [()]
    for ell in range(num_layers):
        candidates = [c + (idx,) for c in candidates for idx in allowed[ell]]

    best_path = list(candidates[0])
    best_F = float("inf")
    scores = []
    for cand in candidates:
        val_l = evaluate_single_path_nmse(model, val_b, L_null, cand)
        cost_c = sum(float(costs_vec[idx]) for idx in cand)
        F_c = val_l + lam * cost_c
        scores.append((cand, val_l, cost_c, F_c))
        if F_c < best_F:
            best_F = F_c
            best_path = list(cand)

    if finetune_steps > 0:
        model.train()
        opt_ft = torch.optim.AdamW(model.parameters(), lr=lr_w * 0.4, weight_decay=1e-4)
        for fstep in range(finetune_steps):
            b = train_b[fstep % len(train_b)]
            opt_ft.zero_grad(set_to_none=True)
            pred = model.forward_single_path(b["node_feats"], b["geom"], best_path)
            loss = ((pred - b["target"]) ** 2).mean() / L_null
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt_ft.step()
        del opt_ft

    _sync_mps(device)
    wall_s = time.perf_counter() - t0
    test_nmse = evaluate_single_path_nmse(model, splits["test"], L_null, best_path)
    mem_mb = _peak_mps_mb(device)

    del model, opt_w, sched_w
    return {
        "winner_path": best_path,
        "best_val_F": float(best_F),
        "test_nmse": float(test_nmse),
        "wall_s": float(wall_s),
        "mps_mb": float(mem_mb),
    }


def law2_two_anchor_prune(
    anchor_local_L: Sequence[float],
    anchor_long_L: Sequence[float],
    costs_vec: Sequence[float],
    lam: float,
) -> List[int]:
    """Law 2 two-anchor dominance pruning: retain the union of optimal specialists on the two extreme anchors."""
    L_loc = np.asarray(anchor_local_L, dtype=np.float64)
    L_lng = np.asarray(anchor_long_L, dtype=np.float64)
    C = np.asarray(costs_vec, dtype=np.float64)
    w_loc = int(np.argmin(L_loc + lam * C))
    w_lng = int(np.argmin(L_lng + lam * C))
    if w_loc != w_lng:
        return sorted([w_loc, w_lng])
    # Fallback: add second-best on long anchor if same op wins both
    order_lng = np.argsort(L_lng + lam * C)
    for idx in order_lng:
        if int(idx) != w_loc:
            return sorted([w_loc, int(idx)])
    return [w_loc]
