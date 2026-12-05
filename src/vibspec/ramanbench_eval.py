"""Experiment E: does a structure-aligned spectral encoder (pre-trained on DFT spectra of
QM9S via contrastive + masked spectral modelling) transfer to experimental Raman tasks?

RamanBench tasks map *spectra* to labels (classification / regression). Only the spectral
encoder can therefore be compared with the RamanBench leaderboard; the SMILES side plays
no role here. We use the frozen encoder as a featuriser inside a scikit-learn pipeline and
run it through RamanBench's own protocol (`raman_bench.evaluate.evaluate_estimator`), so the
result is ranked against the bundled leaderboard (v1: 69 models, 135 tasks) under identical
folds, bagging and time budget.

Physical position encoding lets the encoder read each dataset on its native Raman-shift
axis: windows outside the measured range are dropped rather than zero-filled.

    python -m vibspec.ramanbench_eval --checkpoint results/expA/<run>/model_state.pt \
        --config configs/expA_clip.yaml --results_dir results/ramanbench/ours
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from sklearn.base import BaseEstimator, TransformerMixin

from .data import TokenCfg, pad_tokens, spectrum_tokens
from .spectra import normalize_max


class SpectralEncoderFeaturizer(BaseEstimator, TransformerMixin):
    """X: DataFrame/array of spectra whose columns are Raman shifts (cm^-1)."""

    def __init__(self, checkpoint: str = "", config: str = "", pool: str = "all", batch_size: int = 256,
                 drop_unmeasured: bool = True):
        self.checkpoint, self.config, self.pool = checkpoint, config, pool
        self.batch_size, self.drop_unmeasured = batch_size, drop_unmeasured

    def _load(self):
        from . import models, utils
        cfg = utils.load_config(self.config)
        m = cfg["model"]
        enc = models.SpectrumEncoder(cfg["tokens"]["points_per_window"], m["spec_d"], m["spec_layers"],
                                     m["spec_heads"], m["spec_ff"], 0.0, pe=m["pe"])
        state = torch.load(self.checkpoint, map_location="cpu")
        enc.load_state_dict({k[len("spec_enc."):]: v for k, v in state.items() if k.startswith("spec_enc.")})
        self.enc_, self.tc_ = enc.eval(), TokenCfg(**cfg.get("tokens", {}))

    def fit(self, X, y=None):
        self._load()
        return self

    @torch.no_grad()
    def transform(self, X):
        if not hasattr(self, "enc_"):
            self._load()
        cols = getattr(X, "columns", None)
        grid = np.array([float(c) for c in cols]) if cols is not None else None
        A = np.asarray(X, dtype=np.float64)
        if grid is None:
            raise ValueError("Spectra must carry their Raman-shift axis as column names.")
        order = np.argsort(grid)
        grid, A = grid[order], np.nan_to_num(A[:, order])
        A = normalize_max(A - A.min(1, keepdims=True))
        feats = []
        for i in range(0, len(A), self.batch_size):
            toks = [spectrum_tokens(a, grid, 1, self.tc_, self.drop_unmeasured) for a in A[i:i + self.batch_size]]
            if len(toks[0]["centres"]) == 0:
                raise ValueError("No 20 cm^-1 window of this dataset lies inside 500-4000 cm^-1.")
            b = pad_tokens(toks)
            pooled, _ = self.enc_(**b)                 # [CLS ; mean ; band-weighted mean]
            feats.append(pooled if self.pool == "all" else pooled[:, : pooled.shape[1] // 3])
        return torch.cat(feats).numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--results_dir", required=True)
    ap.add_argument("--name", default="VIBSPEC-ENC")
    ap.add_argument("--tasks", nargs="*", default=None, help="subset for a quick look (not leaderboard-comparable)")
    a = ap.parse_args(argv)
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from raman_bench.compare import compare
    from raman_bench.evaluate import evaluate_estimator
    feat = SpectralEncoderFeaturizer(a.checkpoint, a.config)
    evaluate_estimator(a.name,
                       classifier=make_pipeline(feat, StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
                       regressor=make_pipeline(feat, StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
                       results_dir=a.results_dir, **({"tasks": a.tasks} if a.tasks else {}))
    scores = compare(a.results_dir, out_dir=a.results_dir + "_figures", **({"tasks": "own"} if a.tasks else {}))
    print(scores["all"].leaderboard.head(30).to_string())


if __name__ == "__main__":
    main()
