"""InterPhase: Geometric Interaction Operator Bank and Free-Energy Phase Diagrams."""

from .geometry import (
    GaussianRBF,
    build_cubic_ewald_shells,
    build_sparse_radius_graph,
    compute_principal_frame,
    cosine_cutoff,
    precompute_geometry_cache,
)
from .operators import (
    OP_NAMES_3D,
    OP_NAMES_GRAPH,
    InterPhaseModel,
    SafeLayerNorm,
    build_operator,
)
from .costs import (
    compute_intensive_op_costs,
    profile_mps_latency,
)
from .free_energy import (
    compute_free_energy,
    evaluate_phase_agreement,
    fit_3anchor_interpolator,
    fit_n_scaling_extrapolator,
    solve_crossover_boundaries,
)

__all__ = [
    "GaussianRBF",
    "build_cubic_ewald_shells",
    "build_sparse_radius_graph",
    "compute_principal_frame",
    "cosine_cutoff",
    "precompute_geometry_cache",
    "OP_NAMES_3D",
    "OP_NAMES_GRAPH",
    "InterPhaseModel",
    "SafeLayerNorm",
    "build_operator",
    "compute_intensive_op_costs",
    "profile_mps_latency",
    "compute_free_energy",
    "evaluate_phase_agreement",
    "fit_3anchor_interpolator",
    "fit_n_scaling_extrapolator",
    "solve_crossover_boundaries",
]
