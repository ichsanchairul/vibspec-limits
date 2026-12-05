"""Experiment B: which molecular representation predicts vibrational spectra, and why?

Model families (all share the same spectrum head, loss (SID), splits and budget):
    chemberta  LoRA/full/frozen ChemBERTa; SMILES canonical or randomized (train-time
               enumeration); optional test-time augmentation (TTA, K random SMILES);
               optional explicit features (ECFP radius r counts, or RDKit 2D descriptors)
    gine       GINE with L message-passing layers (receptive field = L bonds)
    ecfp_mlp   ECFP(r) counts -> MLP (pure local-environment model, no learning of topology)
    knn        Tanimoto k-nearest-neighbour spectra (Mol2Raman baseline)

    python -m vibspec.train_s2s --config configs/expB_repr.yaml model.family=gine model.gine_layers=2
"""
from __future__ import annotations

import argparse
import os
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from . import chem, conformal, metrics, models, utils
from .data import SpectrumTargetDataset, tokenize_smiles, worker_init
from .spectra import normalize_area


class S2S(nn.Module):
    def __init__(self, n_bins: int, mol_enc=None, gine=None, feat_dim: int = 0, feat_log1p: bool = True, d: int = 256):
        super().__init__()
        self.mol_enc, self.gine = mol_enc, gine
        in_dim = (mol_enc.out_dim if mol_enc else 0) + (gine.out_dim if gine else 0)
        self.fp = models.FeatureProjector(feat_dim, d, feat_log1p) if feat_dim else None
        in_dim += d if feat_dim else 0
        self.head = models.SpectrumHead(in_dim, n_bins)

    def forward(self, b):
        z = []
        if self.mol_enc is not None:
            z.append(self.mol_enc(b["input_ids"], b["attention_mask"]))
        if self.gine is not None:
            z.append(self.gine(*b["graph"]))
        if self.fp is not None:
            z.append(self.fp(b["f"]))
        return self.head(torch.cat(z, -1))


def make_collate(tok, use_smiles, use_graph, use_feat):
    def fn(batch):
        out = {"y": torch.from_numpy(np.stack([b["y"] for b in batch])), "row": torch.tensor([b["row"] for b in batch])}
        if use_smiles:
            enc = tokenize_smiles(tok, [b["smiles"] for b in batch])
            out["input_ids"], out["attention_mask"] = enc["input_ids"], enc["attention_mask"]
        if use_graph:
            out["graph"] = models.collate_graphs([b["g"] for b in batch])
        if use_feat:
            out["f"] = torch.from_numpy(np.stack([b["f"] for b in batch]).astype(np.float32))
        return out
    return fn


def to_dev(b, dev):
    o = {}
    for k, v in b.items():
        if k == "graph":
            x, ei, ea, bt, n = v
            o[k] = (x.to(dev), ei.to(dev), ea.to(dev), bt.to(dev), n)
        elif torch.is_tensor(v):
            o[k] = v.to(dev)
    return o


@torch.no_grad()
def predict(model, ds, collate, dev, bs=256):
    model.eval()
    out = []
    for b in DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate):
        out.append(model(to_dev(b, dev)).float().cpu())
    return torch.cat(out).numpy()


def build_features(kind: str, smiles, train_idx):
    if kind in (None, "none"):
        return None, True
    if kind.startswith("ecfp"):
        return chem.ecfp_counts(list(smiles), int(kind[4:])), True
    if kind == "rdkit":
        x, _ = chem.rdkit_descriptors(list(smiles))
        mu, sd = np.nanmean(x[train_idx], 0), np.nanstd(x[train_idx], 0) + 1e-6
        x = np.clip(np.nan_to_num((x - mu) / sd), -5, 5)
        return x.astype(np.float32), False
    raise ValueError(kind)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    cfg = utils.load_config(args.config, args.overrides)
    M, T = cfg["model"], cfg["train"]
    seed, split, mod = int(cfg.get("seed", 0)), cfg.get("split", "scaffold"), cfg.get("modality", "raman")
    utils.seed_all(seed)
    dev = utils.device()
    log = utils.ComputeLog()
    tag = cfg.get("run_tag") or f"{M['family']}_{M.get('smiles_mode', '')}_{M.get('feats', 'none')}_L{M.get('gine_layers', '')}"
    out_dir = Path(cfg["out_dir"]) / f"{tag}_{mod}_{split}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "results.json").exists() and not cfg.get("overwrite", False):
        print("skip (already done):", out_dir)   # makes run_all.sh / Colab blocks resumable
        return
    claim = out_dir / "CLAIMED"                 # lets two queues share one list of cells
    if claim.exists() and not cfg.get("overwrite", False):
        print("skip (claimed by another queue):", out_dir)
        return
    claim.write_text(str(os.getpid()))

    data = utils.load_npz(cfg["data"])
    if cfg.get("max_molecules"):
        keep = np.sort(np.random.default_rng(0).permutation(len(data["smiles"]))[: int(cfg["max_molecules"])])
        data = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(data["smiles"]) else v)
                for k, v in data.items()}
    smiles, grid = data["smiles"], data["grid"]
    tr, va, te = utils.get_split(data, split, seed, cache_dir=cfg.get("split_dir"))
    if cfg.get("train_fraction", 1.0) < 1.0:       # data-efficiency curve
        tr = np.sort(np.random.default_rng(seed).permutation(tr)[: int(cfg["train_fraction"] * len(tr))])
    fam = M["family"]
    Y = normalize_area(data[mod].astype(np.float64)).astype(np.float32)
    res = {"config": cfg, "n": {"train": len(tr), "val": len(va), "test": len(te)}}

    if fam == "knn":
        tr_fp, te_fp = chem.bit_fps(list(smiles[tr]), "rdkit"), chem.bit_fps(list(smiles[te]), "rdkit")
        pred = normalize_area(chem.knn_tanimoto_predict(te_fp, tr_fp, Y[tr], k=M.get("k", 10)))
        cal_pred = None
    else:
        feats, log1p = build_features(M.get("feats", "none"), smiles, tr)
        tok, mol_enc, gine, graphs = None, None, None, None
        if fam == "chemberta":
            offline = bool(M.get("offline_tiny", False))
            tok = models.load_tokenizer(M["backbone"], list(smiles[tr]), offline)
            mol_enc = models.SmilesEncoder(M["backbone"], M.get("adapt", "lora"), M.get("lora_r", 8),
                                           M.get("lora_alpha", 16), M.get("lora_dropout", 0.1),
                                           offline_tiny_vocab=len(tok) if offline else None)
        elif fam == "gine":
            graphs = [chem.mol_graph(s) for s in smiles]
            gine = models.GINE(chem.N_ATOM_FEATS, chem.N_BOND_FEATS, M.get("gine_d", 256), M["gine_layers"])
        elif fam != "ecfp_mlp":
            raise ValueError(fam)
        model = S2S(len(grid), mol_enc, gine, 0 if feats is None else feats.shape[1], log1p).to(dev)
        collate = make_collate(tok, mol_enc is not None, gine is not None, feats is not None)
        mk = lambda idx, train, mode="canonical": SpectrumTargetDataset(
            {"smiles": smiles, mod: Y}, idx, mod, mode, train, feats, graphs, seed)
        # SpectrumTargetDataset re-normalises Y (already area-normalised: idempotent)
        smode = M.get("smiles_mode", "canonical")
        dl = DataLoader(mk(tr, True, smode), batch_size=T["batch_size"], shuffle=True, drop_last=True,
                        num_workers=T.get("workers", 2), collate_fn=collate, worker_init_fn=worker_init)
        mol_p = [p for n, p in model.named_parameters() if n.startswith("mol_enc.") and p.requires_grad]
        oth_p = [p for n, p in model.named_parameters() if not n.startswith("mol_enc.") and p.requires_grad]
        groups_ = [{"params": oth_p, "lr": T["lr"]}] + ([{"params": mol_p, "lr": T["lr_mol"]}] if mol_p else [])
        opt = torch.optim.AdamW(groups_, weight_decay=T.get("weight_decay", 1e-4))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T["epochs"] * len(dl))
        best, best_state, bad, hist = -1, None, 0, []
        for ep in range(T["epochs"]):
            model.train()
            tot = 0.0
            for b in dl:
                b = to_dev(b, dev)
                loss = models.sid_loss(model(b), b["y"]).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                tot += loss.item()
            v = float(metrics.sis(predict(model, mk(va, False), collate, dev), Y[va]).mean())
            hist.append({"epoch": ep, "train_sid": tot / len(dl), "val_sis": v})
            print(hist[-1], flush=True)
            if v > best:
                best, bad = v, 0
                best_state = copy.deepcopy({k: x.detach().cpu() for k, x in model.state_dict().items()})
            else:
                bad += 1
                if bad >= T.get("patience", 10):
                    break
        model.load_state_dict(best_state)
        res["history"] = hist
        res["params"] = models.count_parameters(model)
        pred = predict(model, mk(te, False), collate, dev)
        # SMILES-invariance probe and test-time augmentation (sequence models only)
        if fam == "chemberta" and M.get("tta", 0):
            K = int(M["tta"])
            rng = np.random.default_rng(seed + 123)
            variants = []
            for _ in range(K):
                rs = np.array([chem.randomized(s, rng) for s in smiles[te]])
                dsv = SpectrumTargetDataset({"smiles": np.concatenate([smiles, rs]), mod: np.concatenate([Y, Y[te]])},
                                            len(smiles) + np.arange(len(te)), mod, "canonical", False,
                                            None if feats is None else np.concatenate([feats, feats[te]]), None, seed)
                variants.append(predict(model, dsv, collate, dev))
            V = np.stack(variants)                                  # [K, n_test, G]
            tta = normalize_area(V.mean(0))
            res["invariance"] = {
                "mean_sid_to_tta_mean": float(np.mean([metrics.sid(V[k], tta).mean() for k in range(K)])),
                "sis_canonical_input": float(metrics.sis(pred, Y[te]).mean()),
                "sis_random_input_mean": float(np.mean([metrics.sis(V[k], Y[te]).mean() for k in range(K)])),
                "sis_tta": float(metrics.sis(tta, Y[te]).mean())}
            np.save(out_dir / "pred_test_tta.npy", tta.astype(np.float32))
            pm_tta = metrics.spectrum_metrics(tta, Y[te], grid)
            res["test_tta"] = {k: float(np.mean(v)) for k, v in pm_tta.items()}
            np.savez_compressed(out_dir / "per_molecule_tta.npz", test_idx=te, **{k: v.astype(np.float32) for k, v in pm_tta.items()})
            per_mol_incons = np.mean([metrics.sid(V[k], tta) for k in range(K)], 0)
            np.save(out_dir / "per_mol_inconsistency.npy", per_mol_incons.astype(np.float32))
            if M.get("report_tta_as_main", False):
                pred = tta
    # ------------------------------------------------------------------ metrics + conformal
    pm = metrics.spectrum_metrics(pred, Y[te], grid)
    res["test"] = {k: float(np.mean(v)) for k, v in pm.items()}
    tr_fp = chem.bit_fps(list(smiles[tr]), "morgan")
    nov = chem.max_train_similarity(chem.bit_fps(list(smiles[te]), "morgan"), tr_fp)
    res["test_by_novelty"] = {f"maxsim<{hi}": {k: float(np.mean(v[(nov >= lo) & (nov < hi)])) for k, v in pm.items()}
                              for lo, hi in [(0, 0.4), (0.4, 0.6), (0.6, 1.01)] if ((nov >= lo) & (nov < hi)).any()}
    sc = utils.scaffold_ids(smiles)
    cal, ev = chem.split_calibration(np.arange(len(te)), sc[te], 0.5, seed)
    res["conformal"] = {}
    for a in cfg.get("alphas", [0.1, 0.05]):
        lb = conformal.sis_band(pred[cal], Y[te][cal], a)
        sis_ev = metrics.sis(pred[ev], Y[te][ev])
        q, sigma = conformal.simultaneous_band(pred[cal], Y[te][cal], a)
        cov, width = conformal.band_coverage(pred[ev], Y[te][ev], q, sigma)
        res["conformal"][f"alpha={a}"] = {"sis_lower_bound": lb, "coverage_sis_bound": float((sis_ev >= lb).mean()),
                                          "band_coverage": cov, "band_mean_width": width,
                                          "coverage_sis_bound_by_novelty": {
                                              str(g): float((sis_ev[np.digitize(nov[ev], (0.4, 0.6)) == g] >= lb).mean())
                                              for g in np.unique(np.digitize(nov[ev], (0.4, 0.6)))}}
    res["compute"] = log.summary()
    np.savez_compressed(out_dir / "per_molecule.npz", test_idx=te, novelty=nov, **{k: v.astype(np.float32) for k, v in pm.items()})
    np.save(out_dir / "pred_test.npy", pred.astype(np.float32))
    utils.write_json(out_dir / "results.json", res)
    claim.unlink(missing_ok=True)
    print("wrote", out_dir / "results.json", res["test"])


if __name__ == "__main__":
    main()
