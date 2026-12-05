"""Dataset preparation and PyTorch datasets.

Prepared data format (one .npz per source, written by scripts/prepare_data.py):
    smiles   [N]           canonical isomeric SMILES
    grid     [G]           bin centres (cm^-1), canonical 500-4000 / 4 cm^-1 unless stated
    ir       [N, G] f16    broadened IR spectrum (max-normalised), optional
    raman    [N, G] f16    broadened Raman activity spectrum (max-normalised), optional
    source   str           provenance string (dataset, level of theory, broadening)
"""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from . import chem
from .spectra import (GRID_HI, GRID_LO, PhysicsAugment, bin_average, make_grid, normalize_area,
                      normalize_max, tokenize_spectrum)


# ====================================================================== raw-file readers
def _numeric_header(cols) -> np.ndarray | None:
    try:
        return np.array([float(c) for c in cols])
    except (TypeError, ValueError):
        return None


def read_broadened_csv(path: str, dst_grid: np.ndarray, chunksize: int = 2000,
                       src_lo: float = 500.0, src_hi: float = 4000.0, max_rows: int | None = None):
    """Stream a (very large) broadened-spectrum CSV (rows = molecules, columns = intensity
    on a wavenumber grid) and bin it onto dst_grid. The source grid is taken from numeric
    column headers when present, otherwise assumed equally spaced on [src_lo, src_hi].
    Non-numeric leading columns (index / id / SMILES) are returned separately."""
    import pandas as pd
    ids, out = [], []
    reader = pd.read_csv(path, chunksize=chunksize, nrows=max_rows)
    src_grid, spec_cols, id_cols = None, None, None
    for chunk in reader:
        if spec_cols is None:
            numeric = [c for c in chunk.columns if _numeric_header([c]) is not None]
            id_cols = [c for c in chunk.columns if c not in numeric]
            if len(numeric) >= 100:
                spec_cols = numeric
                src_grid = _numeric_header(numeric)
            else:  # headerless numeric: every column that is numeric in content
                spec_cols = [c for c in chunk.columns if np.issubdtype(chunk[c].dtype, np.number)]
                id_cols = [c for c in chunk.columns if c not in spec_cols]
                src_grid = np.linspace(src_lo, src_hi, len(spec_cols))
            print(f"[read_broadened_csv] {path}: {len(spec_cols)} spectral columns "
                  f"({src_grid.min():.1f}-{src_grid.max():.1f} cm^-1), id columns={id_cols}")
        x = chunk[spec_cols].to_numpy(np.float64)
        out.append(bin_average(x, src_grid, dst_grid).astype(np.float32))
        ids.append(chunk[id_cols].astype(str).agg("|".join, axis=1).to_numpy() if id_cols
                   else np.arange(len(chunk)).astype(str))
    return np.concatenate(ids), np.concatenate(out)


def read_smiles_table(path: str, member: str | None = None):
    """Find a SMILES column in a CSV (optionally inside a zip archive)."""
    import pandas as pd
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith(".csv")]
            name = member or next(n for n in names if "smile" in n.lower() or "info" in n.lower())
            df = pd.read_csv(io.BytesIO(z.read(name)))
    else:
        df = pd.read_csv(path)
    col = next(c for c in df.columns if "smile" in c.lower())
    return df, col


def inspect_file(path: str, n: int = 3):
    """Print the structure of an unknown data file (csv / zip / pt) before preparing it."""
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for info in z.infolist()[:50]:
                print(f"{info.file_size:>14,d}  {info.filename}")
    elif path.endswith(".pt"):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        print(type(obj))
        if isinstance(obj, (list, tuple)):
            print("len", len(obj), "first:", type(obj[0]))
            first = obj[0]
            if hasattr(first, "keys"):
                ks = first.keys() if callable(getattr(first, "keys", None)) else first.keys
                for k in ks:
                    v = first[k]
                    print(f"  {k}: {getattr(v, 'shape', type(v))}")
        elif isinstance(obj, dict):
            for k, v in list(obj.items())[:40]:
                print(f"  {k}: {getattr(v, 'shape', type(v))}")
    else:
        import pandas as pd
        df = pd.read_csv(path, nrows=n)
        print(df.shape, list(df.columns[:12]), "...", list(df.columns[-3:]))
        print(df.iloc[:, :8])


# ====================================================================== toy data (tests only)
# Group-frequency rules (cm^-1, relative strength) - NOT a physical simulator. Used only to
# exercise the pipeline end-to-end in CI; never reported as a result.
_TOY_GROUPS = [
    ("[CX4][H]", 2900, 1.0), ("[OX2H]", 3600, 0.8), ("[NX3;H2,H1]", 3400, 0.5),
    ("C=O", 1720, 1.0), ("C#N", 2250, 0.6), ("C#C", 2150, 0.4), ("C=C", 1650, 0.7),
    ("c", 1600, 0.6), ("[CX4]-[OX2]", 1100, 0.7), ("C-F", 1150, 0.9), ("[CX3]=[NX2]", 1660, 0.5),
    ("[R]", 900, 0.5), ("[CH3]", 1450, 0.4), ("[CH2]", 1465, 0.4),
]


def toy_dataset(n: int = 600, seed: int = 0, grid: np.ndarray | None = None):
    from rdkit import Chem
    rng = np.random.default_rng(seed)
    frags = ["C", "CC", "O", "N", "C=O", "C#N", "C=C", "F", "c1ccccc1", "C1CC1", "C1CCO1", "CO", "CN",
             "C#C", "C(=O)O", "CC(C)C", "C1CCCC1", "n1ccccc1", "OC", "NC=O"]
    seen, smiles = set(), []
    while len(smiles) < n:
        k = rng.integers(2, 4)
        s = ".".join(rng.choice(frags, k))
        m = Chem.MolFromSmiles(s.replace(".", ""))
        if m is None or m.GetNumHeavyAtoms() > 12:
            continue
        c = Chem.MolToSmiles(m)
        if c not in seen:
            seen.add(c)
            smiles.append(c)
    grid = make_grid() if grid is None else grid
    ir, ra = np.zeros((n, len(grid))), np.zeros((n, len(grid)))
    from .spectra import lorentzian_broaden
    for i, s in enumerate(smiles):
        m = Chem.AddHs(Chem.MolFromSmiles(s))
        fr, a_ir, a_ra = [], [], []
        for smarts, f, w in _TOY_GROUPS:
            k = len(m.GetSubstructMatches(Chem.MolFromSmarts(smarts)))
            if k:
                h = (hash((s, smarts)) % 1000) / 1000.0
                fr.append(f + 30 * (h - 0.5))
                a_ir.append(w * k)
                a_ra.append((1.2 - w) * k)
        h = abs(hash(s)) % 97
        fr += [600 + 7 * h, 1000 + 5 * h]
        a_ir += [0.3, 0.3]
        a_ra += [0.6, 0.4]
        ir[i] = lorentzian_broaden(np.array(fr), np.array(a_ir), grid, 15.0)
        ra[i] = lorentzian_broaden(np.array(fr), np.array(a_ra), grid, 15.0)
    return {"smiles": np.array(smiles), "grid": grid, "ir": normalize_max(ir).astype(np.float16),
            "raman": normalize_max(ra).astype(np.float16), "source": "TOY (tests only)"}


# ====================================================================== torch datasets
@dataclass
class TokenCfg:
    window: float = 20.0
    points_per_window: int = 5
    lo: float = GRID_LO
    hi: float = GRID_HI


def spectrum_tokens(spec: np.ndarray, grid: np.ndarray, modality: int, cfg: TokenCfg,
                    drop_unmeasured: bool = True):
    vals, centres, _ = tokenize_spectrum(spec, grid, cfg.window, cfg.points_per_window, cfg.lo, cfg.hi,
                                         drop_unmeasured)
    full_starts = np.arange(cfg.lo, cfg.hi - 1e-9, cfg.window)
    index = np.searchsorted(full_starts + cfg.window / 2, centres - 1e-6)
    return {"values": vals, "centres": centres, "index": index.astype(np.int64),
            "modality": np.full(len(centres), modality, dtype=np.int64)}


def concat_tokens(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def pad_tokens(batch: list[dict]) -> dict[str, torch.Tensor]:
    T = max(len(b["centres"]) for b in batch)
    P = batch[0]["values"].shape[1]
    B = len(batch)
    out = {"values": torch.zeros(B, T, P), "centres": torch.zeros(B, T), "index": torch.zeros(B, T, dtype=torch.long),
           "modality": torch.zeros(B, T, dtype=torch.long), "pad_mask": torch.ones(B, T, dtype=torch.bool)}
    for i, b in enumerate(batch):
        n = len(b["centres"])
        out["values"][i, :n] = torch.from_numpy(b["values"])
        out["centres"][i, :n] = torch.from_numpy(b["centres"])
        out["index"][i, :n] = torch.from_numpy(b["index"])
        out["modality"][i, :n] = torch.from_numpy(b["modality"])
        out["pad_mask"][i, :n] = False
    return out


class PairDataset(Dataset):
    """(SMILES, spectrum view) pairs for contrastive training / retrieval evaluation.

    view: 'ir' | 'raman' | 'both' | 'random' (random modality dropout during training:
    each item shows IR, Raman or both with equal probability)."""

    def __init__(self, data: dict, idx: np.ndarray, view: str = "random", train: bool = False,
                 smiles_aug: bool = False, phys_aug: bool = False, token_cfg: TokenCfg = TokenCfg(),
                 truncate: tuple[float, float] | None = None, drop_unmeasured: bool = True, seed: int = 0,
                 view_probs: dict | None = None):
        self.d, self.idx, self.view, self.train = data, np.asarray(idx), view, train
        self.view_probs = view_probs or {"both": 0.5, "ir": 0.25, "raman": 0.25}
        self.smiles_aug, self.cfg = smiles_aug, token_cfg
        self.truncate, self.drop_unmeasured = truncate, drop_unmeasured
        self.rng = np.random.default_rng(seed)
        g = data["grid"]
        self.aug_ir = PhysicsAugment(g, raman=False, seed=seed) if phys_aug else None
        self.aug_ra = PhysicsAugment(g, raman=True, seed=seed + 1) if phys_aug else None

    def __len__(self):
        return len(self.idx)

    def reseed(self, seed: int):
        self.rng = np.random.default_rng(seed)
        for a in (self.aug_ir, self.aug_ra):
            if a is not None:
                a.rng = np.random.default_rng(seed + 7919)

    def _spec(self, key, i):
        x = self.d[key][i].astype(np.float32)
        aug = self.aug_ir if key == "ir" else self.aug_ra
        if aug is not None and np.isfinite(x).all():
            x = aug(x)
        g = self.d["grid"]
        fin = np.isfinite(x)
        if not fin.all():                       # experimental spectra: NaN marks unmeasured bins
            x, g = x[fin], g[fin]
        if self.truncate is not None:           # simulate an instrument with a limited range
            m = (g >= self.truncate[0]) & (g <= self.truncate[1])
            return spectrum_tokens(x[m], g[m], 0 if key == "ir" else 1, self.cfg, self.drop_unmeasured)
        return spectrum_tokens(x, g, 0 if key == "ir" else 1, self.cfg, True)

    def __getitem__(self, k):
        i = self.idx[k]
        smi = str(self.d["smiles"][i])
        if self.smiles_aug and self.train:
            smi = chem.randomized(smi, self.rng)
        view = self.view
        avail = [m for m in ("ir", "raman") if m in self.d]
        if view == "random":
            opts = avail + (["both"] if len(avail) == 2 else [])
            p = np.array([self.view_probs.get(o, 0.0) for o in opts])
            view = self.rng.choice(opts, p=p / p.sum()) if p.sum() > 0 else self.rng.choice(opts)
        parts = [self._spec(m, i) for m in (avail if view == "both" else [view])]
        return {"smiles": smi, "tokens": concat_tokens(parts), "row": int(i)}


def collate_pairs(tokenizer):
    def fn(batch):
        enc = tokenize_smiles(tokenizer, [b["smiles"] for b in batch])
        return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                "spec": pad_tokens([b["tokens"] for b in batch]),
                "row": torch.tensor([b["row"] for b in batch])}
    return fn


class SpectrumTargetDataset(Dataset):
    """SMILES -> spectrum regression (Experiment B). Returns the representation inputs for
    every model family; targets are area-normalised spectra on the canonical grid."""

    def __init__(self, data: dict, idx: np.ndarray, modality: str = "raman", smiles_mode: str = "canonical",
                 train: bool = False, features: np.ndarray | None = None, graphs: list | None = None, seed: int = 0):
        self.d, self.idx, self.mod = data, np.asarray(idx), modality
        self.smiles_mode, self.train = smiles_mode, train
        self.features, self.graphs = features, graphs
        self.rng = np.random.default_rng(seed)

    def reseed(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        smi = str(self.d["smiles"][i])
        if self.smiles_mode == "randomized" and self.train:
            smi = chem.randomized(smi, self.rng)
        y = normalize_area(self.d[self.mod][i].astype(np.float64)).astype(np.float32)
        item = {"smiles": smi, "y": y, "row": int(i)}
        if self.features is not None:
            item["f"] = self.features[i]
        if self.graphs is not None:
            item["g"] = self.graphs[i]
        return item


def tokenize_smiles(tokenizer, smiles: list[str]):
    from .models import RegexSmilesTokenizer
    if isinstance(tokenizer, RegexSmilesTokenizer):
        return tokenizer(smiles)
    return tokenizer(smiles, padding=True, truncation=True, max_length=128, return_tensors="pt")


def worker_init(worker_id: int):
    """Give every DataLoader worker its own augmentation stream (otherwise forked workers
    replay identical random SMILES / spectral perturbations)."""
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "reseed"):
        info.dataset.reseed(int(torch.initial_seed() % 2**31) + worker_id)
