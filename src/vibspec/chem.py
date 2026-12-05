"""Cheminformatics utilities: SMILES variants, scaffolds and splits, fingerprints,
descriptors, molecular graphs and the Tanimoto kNN spectral baseline."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------- SMILES
def mol_from_smiles(smi: str):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        raise ValueError(f"RDKit could not parse SMILES: {smi}")
    return m


def canonical(smi: str, isomeric: bool = True) -> str:
    return Chem.MolToSmiles(mol_from_smiles(smi), isomericSmiles=isomeric)


def randomized(smi: str, rng: np.random.Generator, isomeric: bool = True) -> str:
    """A random valid SMILES of the same molecule (random atom ordering / root atom)."""
    m = mol_from_smiles(smi)
    order = rng.permutation(m.GetNumAtoms()).tolist()
    m2 = Chem.RenumberAtoms(m, order)
    return Chem.MolToSmiles(m2, canonical=False, isomericSmiles=isomeric)


def formula(smi: str) -> str:
    return rdMolDescriptors.CalcMolFormula(mol_from_smiles(smi))


def inchikey(smi: str) -> str:
    return Chem.MolToInchiKey(mol_from_smiles(smi))


# ---------------------------------------------------------------- scaffolds and splits
def murcko(smi: str, generic: bool = False) -> str:
    m = mol_from_smiles(smi)
    core = MurckoScaffold.GetScaffoldForMol(m)
    if generic and core.GetNumAtoms() > 0:
        core = MurckoScaffold.MakeScaffoldGeneric(core)
    return Chem.MolToSmiles(core)


def scaffold_split(smiles: list[str], frac=(0.8, 0.1, 0.1), seed: int = 0, generic: bool = False,
                   balanced: bool = True):
    """Bemis-Murcko scaffold split.

    balanced=True follows the Chemprop 'scaffold_balanced' recipe: scaffold groups larger
    than half the test size go to train; the rest are shuffled (seeded) and filled into
    train/val/test. Acyclic molecules share the empty scaffold ''; that group is large in
    QM9 and therefore lands in train (reported in the paper, not hidden)."""
    groups = defaultdict(list)
    for i, s in enumerate(smiles):
        groups[murcko(s, generic)].append(i)
    n = len(smiles)
    n_tr, n_va = int(frac[0] * n), int(frac[1] * n)
    n_te = n - n_tr - n_va
    sets = list(groups.values())
    rng = np.random.default_rng(seed)
    if balanced:
        big = [g for g in sets if len(g) > n_te / 2]
        small = [g for g in sets if len(g) <= n_te / 2]
        rng.shuffle(big)
        rng.shuffle(small)
        sets = big + small
    else:
        sets = sorted(sets, key=len, reverse=True)
    tr, va, te = [], [], []
    for g in sets:
        if len(tr) + len(g) <= n_tr:
            tr += g
        elif len(va) + len(g) <= n_va:
            va += g
        else:
            te += g
    return np.array(sorted(tr)), np.array(sorted(va)), np.array(sorted(te))


def random_split(n: int, frac=(0.8, 0.1, 0.1), seed: int = 0):
    rng = np.random.default_rng(seed)
    p = rng.permutation(n)
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    return np.sort(p[:a]), np.sort(p[a:b]), np.sort(p[b:])


def split_calibration(test_idx: np.ndarray, groups: np.ndarray | None, frac_cal: float = 0.5,
                      seed: int = 0):
    """Split a test set into conformal-calibration and evaluation parts. If `groups`
    (e.g. scaffold ids) is given, whole groups are assigned, so calibration and evaluation
    are exchangeable at the group level (no scaffold appears in both)."""
    rng = np.random.default_rng(seed)
    if groups is None:
        p = rng.permutation(test_idx)
        k = int(frac_cal * len(p))
        return np.sort(p[:k]), np.sort(p[k:])
    g = groups[test_idx]
    uniq = rng.permutation(np.unique(g))
    # fill calibration with whole groups (random order) until ~frac_cal of molecules
    m = np.zeros(len(test_idx), bool)
    target = frac_cal * len(test_idx)
    for u in uniq:
        if m.sum() >= target:
            break
        cand = m | (g == u)
        if cand.sum() <= 1.2 * target or m.sum() == 0:
            m = cand
    if min(m.sum(), (~m).sum()) < max(20, 0.2 * len(test_idx)):   # degenerate grouping
        p = rng.permutation(len(test_idx))
        m = np.zeros(len(test_idx), bool)
        m[p[: int(frac_cal * len(p))]] = True
    return np.sort(test_idx[m]), np.sort(test_idx[~m])


# ---------------------------------------------------------------- fingerprints / descriptors
def ecfp_counts(smiles: list[str], radius: int, n_bits: int = 2048) -> np.ndarray:
    """Folded Morgan count fingerprints. radius=0 encodes atom types only (no neighbours)."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = np.zeros((len(smiles), n_bits), dtype=np.float32)
    for i, s in enumerate(smiles):
        out[i] = gen.GetCountFingerprintAsNumPy(mol_from_smiles(s))
    return out


def rdkit_descriptors(smiles: list[str]) -> tuple[np.ndarray, list[str]]:
    names = [n for n, _ in Descriptors.descList]
    out = np.zeros((len(smiles), len(names)), dtype=np.float64)
    for i, s in enumerate(smiles):
        m = mol_from_smiles(s)
        for j, (_, fn) in enumerate(Descriptors.descList):
            try:
                out[i, j] = fn(m)
            except Exception:
                out[i, j] = np.nan
    out[~np.isfinite(out)] = np.nan
    return out.astype(np.float32), names


def bit_fps(smiles: list[str], kind: str = "rdkit", radius: int = 2, n_bits: int = 2048):
    if kind == "rdkit":   # Daylight-like path fingerprint (Mol2Raman's kNN baseline)
        gen = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=n_bits)
    else:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return [gen.GetFingerprint(mol_from_smiles(s)) for s in smiles]


def max_train_similarity(test_fps, train_fps) -> np.ndarray:
    return np.array([max(DataStructs.BulkTanimotoSimilarity(f, train_fps)) for f in test_fps])


def knn_tanimoto_predict(test_fps, train_fps, train_spectra: np.ndarray, k: int = 10) -> np.ndarray:
    """Similarity-weighted mean of the k most similar training spectra (Mol2Raman-style
    baseline). Spectra are area-normalised afterwards by the caller."""
    out = np.zeros((len(test_fps), train_spectra.shape[1]), dtype=np.float64)
    for i, f in enumerate(test_fps):
        sim = np.asarray(DataStructs.BulkTanimotoSimilarity(f, train_fps))
        top = np.argpartition(-sim, k)[:k]
        w = sim[top] + 1e-6
        out[i] = (w[:, None] * train_spectra[top]).sum(0) / w.sum()
    return out


# ---------------------------------------------------------------- molecular graphs (GINE)
ELEMENTS = ["H", "C", "N", "O", "F", "S", "Cl", "Br", "P", "I"]
HYB = [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
       Chem.rdchem.HybridizationType.SP3]
BONDS = [Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE,
         Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC]


def _onehot(x, choices):
    v = [0.0] * (len(choices) + 1)
    v[choices.index(x) if x in choices else len(choices)] = 1.0
    return v


def atom_features(a) -> list[float]:
    return (_onehot(a.GetSymbol(), ELEMENTS) + _onehot(a.GetDegree(), [0, 1, 2, 3, 4])
            + _onehot(a.GetFormalCharge(), [-1, 0, 1]) + _onehot(a.GetHybridization(), HYB)
            + _onehot(a.GetTotalNumHs(), [0, 1, 2, 3]) + [float(a.GetIsAromatic()), float(a.IsInRing())]
            + _onehot(int(a.GetChiralTag()), [0, 1, 2]))


def bond_features(b) -> list[float]:
    return _onehot(b.GetBondType(), BONDS) + [float(b.GetIsConjugated()), float(b.IsInRing())]


N_ATOM_FEATS = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0)))
N_BOND_FEATS = len(bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))


def mol_graph(smi: str):
    """Heavy-atom graph; hydrogens enter through the per-atom H count (as in Mol2Raman)."""
    m = mol_from_smiles(smi)
    x = np.array([atom_features(a) for a in m.GetAtoms()], dtype=np.float32)
    src, dst, ea = [], [], []
    for b in m.GetBonds():
        i, j, f = b.GetBeginAtomIdx(), b.GetEndAtomIdx(), bond_features(b)
        src += [i, j]
        dst += [j, i]
        ea += [f, f]
    ei = np.array([src, dst], dtype=np.int64).reshape(2, -1)
    ea = np.array(ea, dtype=np.float32).reshape(-1, N_BOND_FEATS)
    return x, ei, ea
