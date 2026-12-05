"""Recompute and store the test-set similarity matrices (spectrum queries x test molecules)
of a trained contrastive model, for the post-hoc calibration-split study and the figures.

    PYTHONPATH=src python scripts/test_similarity.py --run <work>/runs/expA/main_scaffold_s0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from vibspec import data as vdata
from vibspec import train_clip as tcl
from vibspec import utils


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    run = Path(a.run)
    cfg = json.load(open(run / "results.json"))["config"]
    d = utils.load_npz(cfg["data"])
    keep = np.sort(np.random.default_rng(0).permutation(len(d["smiles"]))[: int(cfg["max_molecules"])])
    d = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(d["smiles"]) else v) for k, v in d.items()}
    tr, va, te = utils.get_split(d, cfg.get("split", "scaffold"), int(cfg.get("seed", 0)), cache_dir=cfg["split_dir"])
    tok, clip = tcl.build(cfg, list(d["smiles"][tr]))
    clip.load_state_dict(torch.load(run / "model_state.pt"))
    clip.eval()
    tc = vdata.TokenCfg(**cfg["tokens"])
    dev = torch.device("cpu")
    zl = tcl.embed_molecules(clip, tok, d["smiles"][te], dev)
    sims = {}
    for view in ("both", "ir", "raman"):
        zq = tcl.embed_spectra(clip, vdata.PairDataset(d, te, view, token_cfg=tc), dev)
        sims[view] = (zq @ zl.T).astype(np.float32)
    np.savez_compressed(run / "test_similarity.npz", test_idx=te, **sims)
    print("wrote", run / "test_similarity.npz")


if __name__ == "__main__":
    main()
