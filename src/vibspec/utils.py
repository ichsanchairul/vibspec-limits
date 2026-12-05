"""Config, seeding, data loading and compute accounting shared by all experiment scripts."""
from __future__ import annotations

import json
import os
import platform
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path: str | None, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(open(path)) if path else {}
    for o in overrides or []:
        k, v = o.split("=", 1)
        cur = cfg
        *parents, leaf = k.split(".")
        for p in parents:
            cur = cur.setdefault(p, {})
        val = yaml.safe_load(v)
        if isinstance(val, str):          # PyYAML reads '1e-3' as a string; accept it as a number
            try:
                val = float(val)
            except ValueError:
                pass
        cur[leaf] = val
    return cfg


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    # VIBSPEC_THREADS lets two CPU jobs share a machine without oversubscribing it
    n = os.environ.get("VIBSPEC_THREADS")
    if not n and os.path.exists("/tmp/vibspec_threads"):     # set by the operator while jobs share the CPU
        n = open("/tmp/vibspec_threads").read().strip() or None
    n = n or os.cpu_count() or 1
    torch.set_num_threads(max(1, int(n)))
    return torch.device("cpu")


def load_npz(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["smiles"] = d["smiles"].astype(str)
    if "source" in d:
        d["source"] = str(d["source"])
    return d


def save_npz(path: str, d: dict):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: (np.asarray(v) if not isinstance(v, str) else np.array(v)) for k, v in d.items()})


class ComputeLog:
    """Wall-clock and peak-memory accounting (reported in the paper's compute table)."""

    def __init__(self):
        self.t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def summary(self) -> dict:
        out = {"wall_s": round(time.time() - self.t0, 1),
               "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
               "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor() or "cpu",
               "torch": torch.__version__, "n_threads": torch.get_num_threads()}
        if torch.cuda.is_available():
            out["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
        return out


def write_json(path: str, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    def default(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    json.dump(obj, open(path, "w"), indent=2, default=default)


def get_split(data: dict, kind: str, seed: int, frac=(0.8, 0.1, 0.1), cache_dir: str | None = None):
    from . import chem
    key = f"{kind}_s{seed}"
    if cache_dir:
        p = Path(cache_dir) / f"split_{key}.npz"
        if p.exists():
            z = np.load(p)
            return z["train"], z["val"], z["test"]
    smiles = list(data["smiles"])
    if kind == "scaffold":
        tr, va, te = chem.scaffold_split(smiles, frac, seed)
    elif kind == "random":
        tr, va, te = chem.random_split(len(smiles), frac, seed)
    else:
        raise ValueError(kind)
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        np.savez(Path(cache_dir) / f"split_{key}.npz", train=tr, val=va, test=te)
    return tr, va, te


def scaffold_ids(smiles) -> np.ndarray:
    from . import chem
    sc = [chem.murcko(s) for s in smiles]
    u = {s: i for i, s in enumerate(sorted(set(sc)))}
    return np.array([u[s] for s in sc])
