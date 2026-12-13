# ThermoScale-CI

Core library implementation for *From Hand-Crafted Topologies to Thermodynamic Self-Organization: A Unifying Perspective and Tutorial on Multi-Scale Geometric and Biological Computational Intelligence*.

## Core Modules (`src/`)

- `operators.py` — Multi-scale equivariant geometric and graph operators (local message passing, multi-hop RBF, solid-harmonic spectral Ewald, global equivariant attention).
- `conservative.py` — Conservative scalar-potential force fields ($\mathbf{F} = -\nabla E_\theta$), Jacobian curl auditing, and symplectic Velocity--Verlet NVE integration.
- `free_energy.py` & `interphase_search.py` — Calibrated variational free-energy phase diagrams, adiabatic two-timescale decoupling, FDT susceptibility diagnostics, and two-anchor dominance pruning.
- `geometry.py` & `costs.py` — $O(3)/D_{6h}$ symmetry utilities and hardware-calibrated latency/memory cost models.
- `physics_sim.py`, `connectome_sim.py`, `molecular_data.py`, `celegans_data.py` — Physical, molecular, and connectome environment interfaces.

## Installation

```bash
pip install -r requirements.txt
```

Note: Only core `src/` modules are included in this repository; datasets, experiment scripts, logs, figures, and manuscript files are excluded.
