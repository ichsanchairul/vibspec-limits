"""Post-hoc diagnostic (not in the protocol): how much does the realised coverage of split
conformal prediction depend on *how* the test set is split into calibration and evaluation
halves? For each model, the protocol's split (whole scaffold groups, seed 0) is repeated
with 500 seeds and compared with molecule-level random halves.

Inputs are the archived per-molecule outputs: 1 - SIS for spectrum prediction
(Experiment B) and the test similarity matrix of the contrastive model (Experiment A).

    PYTHONPATH=src python scripts/conformal_split_study.py --runs <work>/runs \
        --data_b <mol2raman npz> --data_a <qm9s npz> --out <work>/runs/conformal_split_study.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vibspec import chem, conformal, utils


def study(scores, groups, alpha=0.1, n=500, set_sizes=None):
    out = {}
    for kind in ("group", "molecule"):
        cov, size = [], []
        for seed in range(n):
            cal, ev = chem.split_calibration(np.arange(len(scores)), groups if kind == "group" else None, 0.5, seed)
            q = conformal.conformal_quantile(scores[cal], alpha)
            cov.append(float((scores[ev] <= q).mean()))
            if set_sizes is not None:
                size.append(float((set_sizes[ev] <= q).sum(1).mean()))
        cov = np.array(cov)
        out[kind] = {"mean": float(cov.mean()), "q05": float(np.quantile(cov, 0.05)), "q95": float(np.quantile(cov, 0.95)),
                     "seed0": float(cov[0]), "frac_below_nominal": float((cov < 1 - alpha).mean())}
        if size:
            out[kind]["mean_size"] = float(np.mean(size))
    return out


def group_stats(groups):
    u, c = np.unique(groups, return_counts=True)
    c = np.sort(c)[::-1]
    return {"n_groups": int(len(u)), "largest": [int(x) for x in c[:3]], "top3_share": float(c[:3].sum() / c.sum()),
            "singletons": int((c == 1).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data_b", required=True)
    ap.add_argument("--data_a", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = Path(a.runs)
    res = {"B": {}, "A": {}}
    zb = np.load(a.data_b, allow_pickle=True)
    scb = utils.scaffold_ids(zb["smiles"])
    for d in sorted((runs / "expB").glob("*_raman_scaffold_s0")):
        if not (d / "per_molecule.npz").exists():
            continue
        pm = np.load(d / "per_molecule.npz")
        te = pm["test_idx"]
        res["B"][d.name.replace("_raman_scaffold_s0", "")] = study(1.0 - pm["sis"].astype(float), scb[te], n=a.n)
        res["B_groups"] = group_stats(scb[te])
    for d in sorted((runs / "expA").glob("*_scaffold_s0")):
        f = d / "test_similarity.npz"
        if not f.exists():
            continue
        z = np.load(f)
        te = z["test_idx"]
        cfg = json.load(open(d / "results.json"))["config"]
        data = utils.load_npz(a.data_a)
        keep = np.sort(np.random.default_rng(0).permutation(len(data["smiles"]))[: int(cfg["max_molecules"])])
        sca = utils.scaffold_ids(data["smiles"][keep])
        name = d.name.replace("_scaffold_s0", "")
        res["A"][name] = {}
        for view in ("both", "ir", "raman"):
            S = z[view].astype(float)
            res["A"][name][view] = study(1.0 - np.diag(S), sca[te], n=a.n, set_sizes=1.0 - S)
        res["A_groups"] = group_stats(sca[te])
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1)[:3000])


if __name__ == "__main__":
    main()
