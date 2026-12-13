"""Intensive per-particle compute cost model C_k(N) and Apple M4 MPS latency profiler."""

from __future__ import annotations

import gc
import time
from typing import Dict, List, Sequence

import torch

from .geometry import precompute_geometry_cache
from .operators import OP_NAMES_3D, build_operator


def compute_intensive_op_costs(
    op_names: Sequence[str],
    N: int,
    hidden_dim: int = 48,
    mean_deg_short: float = 4.2,
    mean_deg_mid: float = 7.4,
    M_ewald: int = 170,
    spec_dim: int = 20,
    num_rbf: int = 16,
    mode: str = "3d",
) -> Dict[str, float]:
    """Analytical per-particle compute+memory cost normalized by one fixed reference scale.

    Counts exact MLP MACs + transcendental ops (exp/sin/cos/softmax) + scatter overhead.
    Local operators (short_mpnn, multihop_graph) and SpectralEwaldOp are O(1) per particle,
    whereas GlobalEquivAttnOp scales linearly per particle (O(N^2) per system).
    """
    d = float(hidden_dim)
    half_d = max(d / 2.0, 16.0)
    if mode == "3d":
        macs: Dict[str, float] = {}
        macs["identity"] = d * d * 0.5
        edge_in_s = 2.0 * d + float(num_rbf)
        # ShortRangeMPNN: 1-hop sparse edges with half_d edge width
        macs["short_mpnn"] = (
            mean_deg_short * (edge_in_s * half_d + half_d * half_d + half_d * 12.0 + 4.0 * float(num_rbf))
            + (d + half_d) * d + d * d
        )
        # MultiHopGraphOp: 1 extended mid-radius edge MLP + 2nd-hop diffusion & vector coupling
        macs["multihop_graph"] = (
            mean_deg_mid * (edge_in_s * half_d + half_d * half_d + half_d * 12.0 + 4.0 * float(num_rbf) + half_d * 16.0)
            + 2.0 * (d + half_d) * d + 2.0 * d * d
        )
        # SpectralEwaldOp: O(M * d_s) phase/contraction + cos/sin (constant in N!)
        macs["spectral_ewald"] = (
            2.0 * d * float(spec_dim)
            + float(M_ewald) * (6.0 * float(spec_dim) + 20.0)
            + (d + float(spec_dim)) * d + d * d
        )
        # GlobalEquivAttnOp: O(N) per particle across all pairs (RBF exp + QK + softmax + force MLP)
        macs["global_equiv_attn"] = (
            3.0 * d * d
            + float(N) * (
                2.0 * d
                + 8.0 * float(num_rbf)
                + float(num_rbf) * half_d + half_d * 12.0
                + 4.0 * (8.0 + 3.0 * 16.0 + 16.0)
            )
            + 3.0 * d * d
        )
        # Single global reference scale so GlobalEquivAttn at N=24 is ~1.00
        ref_scale = (
            3.0 * d * d
            + 24.0 * (
                2.0 * d
                + 8.0 * float(num_rbf)
                + float(num_rbf) * half_d + half_d * 12.0
                + 4.0 * (8.0 + 3.0 * 16.0 + 16.0)
            )
            + 3.0 * d * d
        )
        return {op: float(macs[op] / ref_scale) for op in op_names}

    # Graph mode (N ~ 48, M_lap = 12)
    macs_g: Dict[str, float] = {}
    macs_g["identity"] = d * d * 0.5
    macs_g["short_mpnn"] = mean_deg_short * d * 2.0 + 3.0 * d * d
    macs_g["multihop_graph"] = (mean_deg_short + mean_deg_mid) * d * 2.0 + 6.0 * d * d
    macs_g["spectral_ewald"] = 2.0 * float(M_ewald) * float(spec_dim) + 3.0 * d * float(spec_dim) + 2.0 * d * d
    macs_g["global_equiv_attn"] = 3.0 * d * d + float(N) * (2.0 * d + 4.0 * 48.0) + 3.0 * d * d
    ref_scale_g = 3.0 * d * d + 48.0 * (2.0 * d + 4.0 * 48.0) + 3.0 * d * d
    return {op: float(macs_g[op] / ref_scale_g) for op in op_names}


@torch.no_grad()
def profile_mps_latency(
    op_names: Sequence[str] = OP_NAMES_3D,
    N_list: Sequence[int] = (16, 24, 48, 64, 128, 256),
    batch_size: int = 16,
    hidden_dim: int = 48,
    warmup_iters: int = 12,
    measure_iters: int = 40,
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Measure synchronized Apple M4 MPS forward wall-clock latency & memory across particle counts N."""
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    ops = {
        name: build_operator(name, hidden_dim=hidden_dim, mode="3d").to(device).eval()
        for name in op_names
    }
    records: List[Dict[str, object]] = []
    rng_g = torch.Generator(device="cpu").manual_seed(123)

    for N in N_list:
        box_r = 2.35 * ((N / 24.0) ** (1.0 / 3.0))
        pos = ((torch.rand((batch_size, N, 3), generator=rng_g) * 2.0 - 1.0) * box_r).to(device)
        h = torch.randn((batch_size, N, hidden_dim), device=device)
        v = torch.zeros((batch_size, N, 3), device=device)
        geom = precompute_geometry_cache(pos)

        row: Dict[str, object] = {
            "N": int(N),
            "batch_size": int(batch_size),
            "mean_deg_short": float(geom["mean_deg_short"]),
            "mean_deg_mid": float(geom["mean_deg_mid"]),
            "ops": {},
        }
        costs = compute_intensive_op_costs(
            op_names,
            N=N,
            hidden_dim=hidden_dim,
            mean_deg_short=geom["mean_deg_short"],
            mean_deg_mid=geom["mean_deg_mid"],
        )

        for name in op_names:
            op = ops[name]
            for _ in range(warmup_iters):
                _ = op(h, v, geom)
            if device.type == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            for _ in range(measure_iters):
                _ = op(h, v, geom)
            if device.type == "mps":
                torch.mps.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / float(measure_iters)
            mem_mb = (
                float(torch.mps.current_allocated_memory()) / (1024.0 * 1024.0)
                if device.type == "mps"
                else 0.0
            )
            row["ops"][name] = {
                "ms_per_batch": float(dt_ms),
                "us_per_particle": float(dt_ms * 1000.0 / float(batch_size * N)),
                "analytic_cost": float(costs[name]),
                "mps_alloc_mb": float(mem_mb),
            }
        records.append(row)
        del pos, h, v, geom
        if device.type == "mps":
            torch.mps.empty_cache()
        gc.collect()

    return {
        "device": str(device),
        "hidden_dim": int(hidden_dim),
        "batch_size": int(batch_size),
        "records": records,
    }
