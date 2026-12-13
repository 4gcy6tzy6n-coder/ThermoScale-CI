"""Real MD17 CCSD(T) and MD22 trajectory downloader and E(3)-invariant feature loader."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "molecules"

MOLECULE_SPECS: Dict[str, Dict[str, object]] = {
    "ethanol": {
        "url": "https://quantum-machine.org/gdml/data/npz/ethanol_ccsd_t.zip",
        "filename": "ethanol_ccsd_t.zip",
        "N": 9,
        "level": "CCSD(T)",
    },
    "malonaldehyde": {
        "url": "https://quantum-machine.org/gdml/data/npz/malonaldehyde_ccsd_t.zip",
        "filename": "malonaldehyde_ccsd_t.zip",
        "N": 9,
        "level": "CCSD(T)",
    },
    "benzene": {
        "url": "https://quantum-machine.org/gdml/data/npz/benzene_ccsd_t.zip",
        "filename": "benzene_ccsd_t.zip",
        "N": 12,
        "level": "CCSD(T)",
    },
    "toluene": {
        "url": "https://quantum-machine.org/gdml/data/npz/toluene_ccsd_t.zip",
        "filename": "toluene_ccsd_t.zip",
        "N": 15,
        "level": "CCSD(T)",
    },
    "aspirin": {
        "url": "https://quantum-machine.org/gdml/data/npz/aspirin_ccsd.zip",
        "filename": "aspirin_ccsd.zip",
        "N": 21,
        "level": "CCSD",
    },
    "md22_AT-AT": {
        "url": "https://quantum-machine.org/gdml/repo/datasets/md22_AT-AT.npz",
        "filename": "md22_AT-AT.npz",
        "N": 60,
        "level": "DFT/PBE+MBD",
    },
}

ATOMIC_MASSES_AMU: Dict[int, float] = {
    1: 1.00794,
    6: 12.011,
    7: 14.0067,
    8: 15.9994,
}


def download_molecule_dataset(name: str, data_dir: Path = DATA_DIR) -> Path:
    """Download an official MD17 CCSD(T) zip or MD22 npz file into data/molecules/ if missing."""
    if name not in MOLECULE_SPECS:
        raise ValueError(f"Unknown molecule '{name}'. Available: {list(MOLECULE_SPECS)}")
    spec = MOLECULE_SPECS[name]
    data_dir.mkdir(parents=True, exist_ok=True)
    local_path = data_dir / str(spec["filename"])
    if local_path.exists() and local_path.stat().st_size > 10000:
        return local_path

    url = str(spec["url"])
    tmp_path = local_path.with_suffix(local_path.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "InterPhase-Research/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as f:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            f.write(chunk)
    tmp_path.replace(local_path)
    return local_path


def _extract_npz_arrays(npz_obj) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    keys = set(npz_obj.files)
    R = np.asarray(npz_obj["R"], dtype=np.float32)
    E = np.asarray(npz_obj["E"], dtype=np.float64).reshape(-1)
    F = np.asarray(npz_obj["F"], dtype=np.float32)
    z_key = "z" if "z" in keys else ("Z" if "Z" in keys else None)
    if z_key is None:
        raise KeyError(f"Missing atomic number array in npz keys={keys}")
    z = np.asarray(npz_obj[z_key], dtype=np.int64).reshape(-1)
    return R, E, F, z


def load_raw_molecule(name: str, data_dir: Path = DATA_DIR) -> Dict[str, object]:
    """Load raw R [M,N,3], E [M], F [M,N,3], z [N], and official split sizes if present."""
    local_path = download_molecule_dataset(name, data_dir=data_dir)
    if local_path.suffix == ".zip":
        train_data = None
        test_data = None
        other_data = []
        with zipfile.ZipFile(local_path, "r") as zf:
            for member in sorted(zf.namelist()):
                base = member.split("/")[-1]
                if not member.endswith(".npz") or "__MACOSX" in member or base.startswith("._"):
                    continue
                with np.load(io.BytesIO(zf.read(member)), allow_pickle=False) as npz_obj:
                    arrs = _extract_npz_arrays(npz_obj)
                if "train" in member.lower():
                    train_data = arrs
                elif "test" in member.lower():
                    test_data = arrs
                else:
                    other_data.append(arrs)
        if train_data is not None and test_data is not None:
            R_tr, E_tr, F_tr, z = train_data
            R_te, E_te, F_te, _ = test_data
            return {
                "name": name,
                "z": z,
                "R_train": R_tr,
                "E_train": E_tr,
                "F_train": F_tr,
                "R_test": R_te,
                "E_test": E_te,
                "F_test": F_te,
                "has_official_split": True,
            }
        # Fallback if zip contains a single npz
        R, E, F, z = other_data[0]
        return {"name": name, "z": z, "R": R, "E": E, "F": F, "has_official_split": False}

    with np.load(local_path, allow_pickle=False) as npz_obj:
        R, E, F, z = _extract_npz_arrays(npz_obj)
    return {"name": name, "z": z, "R": R, "E": E, "F": F, "has_official_split": False}


def encode_atomic_features(z: np.ndarray, num_frames: int) -> torch.Tensor:
    """Encode 6-dim strictly E(3)-invariant atomic features: [one-hot(H,C,N,O), Z/10, 1.0]."""
    elem_map = {1: 0, 6: 1, 7: 2, 8: 3}
    N = len(z)
    feat = np.zeros((N, 6), dtype=np.float32)
    for i, zi in enumerate(z):
        idx = elem_map.get(int(zi), 1)
        feat[i, idx] = 1.0
        feat[i, 4] = float(zi) / 10.0
        feat[i, 5] = 1.0
    feat_t = torch.from_numpy(feat).unsqueeze(0).expand(num_frames, -1, -1).clone()
    return feat_t


def _mean_degrees(pos: np.ndarray, r_short: float, r_mid: float, max_check: int = 64) -> Tuple[float, float]:
    sub = pos[: min(len(pos), max_check)]
    diff = sub[:, :, None, :] - sub[:, None, :, :]
    dist = np.sqrt((diff * diff).sum(axis=-1) + 1e-12)
    B, N, _ = dist.shape
    eye = np.eye(N, dtype=bool)[None, :, :]
    deg_s = float(((dist < r_short) & (~eye)).sum()) / float(max(B * N, 1))
    deg_m = float(((dist < r_mid) & (~eye)).sum()) / float(max(B * N, 1))
    return deg_s, deg_m


def build_molecule_split(
    raw: Dict[str, object],
    n_train: int = 256,
    n_val: int = 96,
    n_test: int = 128,
    seed: int = 42,
    r_short: float = 2.6,
    r_mid: float = 4.2,
) -> Dict[str, object]:
    """Sample deterministic train/val/test frames, center energies by E_train_mean, and compute L_null."""
    rng = np.random.default_rng(seed)
    z = raw["z"]
    N = len(z)

    if raw["has_official_split"]:
        R_tr_all, E_tr_all, F_tr_all = raw["R_train"], raw["E_train"], raw["F_train"]
        R_te_all, E_te_all, F_te_all = raw["R_test"], raw["E_test"], raw["F_test"]
        perm_tr = rng.permutation(len(R_tr_all))
        perm_te = rng.permutation(len(R_te_all))
        tr_idx = perm_tr[:n_train]
        va_idx = perm_tr[n_train : n_train + n_val]
        te_idx = perm_te[:n_test]
        R_all = np.concatenate([R_tr_all[tr_idx], R_tr_all[va_idx], R_te_all[te_idx]], axis=0)
        E_all = np.concatenate([E_tr_all[tr_idx], E_tr_all[va_idx], E_te_all[te_idx]], axis=0)
        F_all = np.concatenate([F_tr_all[tr_idx], F_tr_all[va_idx], F_te_all[te_idx]], axis=0)
    else:
        R_full, E_full, F_full = raw["R"], raw["E"], raw["F"]
        total_need = n_train + n_val + n_test
        idx = rng.permutation(len(R_full))[:total_need]
        R_all = R_full[idx]
        E_all = E_full[idx]
        F_all = F_full[idx]

    # Center coordinates per frame (translation-invariant) and energies by training mean
    R_all = (R_all - R_all.mean(axis=1, keepdims=True)).astype(np.float32)
    e_mean = float(np.mean(E_all[:n_train]))
    E_centered = (E_all - e_mean).astype(np.float32)
    F_all = F_all.astype(np.float32)

    F_tr = F_all[:n_train]
    E_tr = E_centered[:n_train]
    L_null_F = float(np.mean(F_tr * F_tr))
    L_null_E = float(max(np.var(E_tr), 1e-4))
    deg_s, deg_m = _mean_degrees(R_all[:n_train], r_short=r_short, r_mid=r_mid)
    masses = np.array([ATOMIC_MASSES_AMU.get(int(zi), 12.011) for zi in z], dtype=np.float64)

    return {
        "name": raw["name"],
        "N": int(N),
        "z": z,
        "masses_amu": masses,
        "pos": torch.from_numpy(R_all),
        "node_feats": encode_atomic_features(z, len(R_all)),
        "forces": torch.from_numpy(F_all),
        "energies": torch.from_numpy(E_centered),
        "train_end": int(n_train),
        "val_end": int(n_train + n_val),
        "L_null_F": L_null_F,
        "L_null_E": L_null_E,
        "mean_deg_short": deg_s,
        "mean_deg_mid": deg_m,
    }
