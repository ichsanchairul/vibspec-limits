"""Post-hoc extension of scripts/conformal_split_study.py to the other seeds of the
representation map (each with its own scaffold split): realised coverage of the conformal
SIS lower bound over 500 random calibration/evaluation halves of each test set, by whole
scaffold groups or by single molecules. The retrieval part needs test similarity matrices,
which were not kept for the GPU seeds, so only Experiment B is covered.

    PYTHONPATH=src python scripts/conformal_split_study_seeds.py --results results \
        --data_b <mol2raman npz> --out results/conformal_split_study_seeds.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vibspec import utils

import importlib.util
_spec = importlib.util.spec_from_file_location("css", Path(__file__).with_name("conformal_split_study.py"))
css = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(css)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--data_b", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", default="results/conformal_split_study_seeds.json")
    a = ap.parse_args()
    root = Path(a.results)
    zb = np.load(a.data_b, allow_pickle=True)
    scb = utils.scaffold_ids(zb["smiles"])
    res = {}
    for seed, d0 in ((0, root / "expB"), (1, root / "colab" / "expB_m2r"), (2, root / "colab" / "expB_m2r")):
        res[str(seed)] = {"models": {}}
        for d in sorted(d0.glob(f"*_raman_scaffold_s{seed}")):
            pm = np.load(d / "per_molecule.npz")
            te = pm["test_idx"]
            sc_ = 1.0 - pm["sis"].astype(float)
            st = css.study(sc_, scb[te], n=a.n)
            # the split the run itself used: chem.split_calibration with the run's seed
            from vibspec import chem, conformal
            cal, ev = chem.split_calibration(np.arange(len(te)), scb[te], 0.5, seed)
            st["group"]["protocol"] = float((sc_[ev] <= conformal.conformal_quantile(sc_[cal], 0.1)).mean())
            res[str(seed)]["models"][d.name.replace(f"_raman_scaffold_s{seed}", "")] = st
            res[str(seed)]["groups"] = css.group_stats(scb[te])
    json.dump(res, open(a.out, "w"), indent=1)
    for s, r in res.items():
        print(s, r["groups"], {k: (round(v["group"]["mean"], 3), round(v["group"]["protocol"], 3), round(v["molecule"]["mean"], 3)) for k, v in r["models"].items()})


if __name__ == "__main__":
    main()
