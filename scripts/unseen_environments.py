"""How many local chemical environments of a scaffold-split test set never occur in training,
by ECFP radius (post hoc; explains why radius-1 counts transfer to unseen scaffolds).

An environment is a Morgan identifier (unfolded) of radius <= r. For each test molecule the
fraction of its distinct environments absent from every training molecule is computed; the
same is done for the 2048-bin folded counts that the models receive.

    PYTHONPATH=src python scripts/unseen_environments.py --cache <dir with *_grid4.npz> \
        --results results --out results/unseen_environments.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from rdkit.Chem import rdFingerprintGenerator

from vibspec import chem, utils


def env_sets(mols, r, n_bits=2048):
    g = rdFingerprintGenerator.GetMorganGenerator(radius=r)
    gf = rdFingerprintGenerator.GetMorganGenerator(radius=r, fpSize=n_bits)
    ids = [set(g.GetSparseCountFingerprint(m).GetNonzeroElements()) for m in mols]
    bits = [set(np.flatnonzero(gf.GetCountFingerprintAsNumPy(m))) for m in mols]
    return ids, bits


def unseen(ids, bits, tr, te):
    seen = set().union(*[ids[i] for i in tr])
    seenb = set().union(*[bits[i] for i in tr])
    fr = np.array([len(ids[i] - seen) / len(ids[i]) for i in te])
    frb = np.array([len(bits[i] - seenb) / len(bits[i]) for i in te])
    return {"mean_unseen_env_frac": float(fr.mean()), "mol_with_unseen_env": float((fr > 0).mean()),
            "mean_unseen_bit_frac": float(frb.mean()), "mol_with_unseen_bit": float((frb > 0).mean()),
            "n_env_train": len(seen), "n_test": int(len(te))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/unseen_environments.json")
    a = ap.parse_args()
    C, R = Path(a.cache), Path(a.results)
    out = {"mol2raman": {}, "qm9s": {}}
    # Mol2Raman: seeds 0-2 (seed-0 split from the cached file of the paper, seeds 1-2 recomputed)
    d = dict(np.load(C / "mol2raman_grid4.npz", allow_pickle=True))
    mols = [chem.mol_from_smiles(s) for s in d["smiles"]]
    envs = {r: env_sets(mols, r) for r in (1, 2, 3)}
    for s in (0, 1, 2):
        cache = str(C / "splits_m2r") if s == 0 and (C / "splits_m2r").exists() else None
        tr, va, te = utils.get_split(d, "scaffold", s, cache_dir=cache)
        run = R / ("expB" if s == 0 else "colab/expB_m2r") / f"cb_canon_raman_scaffold_s{s}" / "per_molecule.npz"
        assert np.array_equal(np.sort(np.load(run)["test_idx"]), np.sort(te)), f"split of seed {s} differs from the runs"
        for r in (1, 2, 3):
            out["mol2raman"][f"{s}|{r}"] = unseen(*envs[r], tr, te)
    # QM9S arm: seed 0
    q = dict(np.load(C / "qm9s_grid4.npz", allow_pickle=True))
    qm = [chem.mol_from_smiles(s) for s in q["smiles"]]
    tr, va, te = utils.get_split(q, "scaffold", 0, cache_dir=None)
    run = R / "colab/expB/cb_canon_raman_scaffold_s0/per_molecule.npz"
    assert np.array_equal(np.sort(np.load(run)["test_idx"]), np.sort(te)), "QM9S split differs from the runs"
    for r in (1, 2, 3):
        out["qm9s"][f"0|{r}"] = unseen(*env_sets(qm, r), tr, te)
    json.dump(out, open(a.out, "w"), indent=1)
    for ds, blk in out.items():
        for r in (1, 2, 3):
            xs = [v for k, v in blk.items() if k.endswith(f"|{r}")]
            print(ds, r, f"unseen env {np.mean([x['mean_unseen_env_frac'] for x in xs]):.4f}",
                  f"mols with unseen env {np.mean([x['mol_with_unseen_env'] for x in xs]):.3f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
