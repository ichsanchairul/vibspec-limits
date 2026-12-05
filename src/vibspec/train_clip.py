"""Experiments A and C: contrastive SMILES <-> spectrum alignment with a LoRA-adapted
ChemBERTa and a physics-aware spectral transformer (optionally with masked spectral
modelling), followed by retrieval, range-truncation, DFT->experiment and conformal evaluation.

    python -m vibspec.train_clip --config configs/expA_clip.yaml seed=0 split=scaffold
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import chem, conformal, metrics, models, utils
from .data import PairDataset, TokenCfg, collate_pairs, pad_tokens, tokenize_smiles, worker_init


def build(cfg: dict, corpus: list[str]):
    m = cfg["model"]
    offline = bool(m.get("offline_tiny", False))
    tok = models.load_tokenizer(m["backbone"], corpus, offline)
    mol = models.SmilesEncoder(m["backbone"], m["adapt"], m.get("lora_r", 8), m.get("lora_alpha", 16),
                               m.get("lora_dropout", 0.1), pooling=m.get("pooling", "mean"),
                               offline_tiny_vocab=len(tok) if offline else None)
    spec = models.SpectrumEncoder(cfg["tokens"]["points_per_window"], m["spec_d"], m["spec_layers"],
                                  m["spec_heads"], m["spec_ff"], m.get("dropout", 0.1), pe=m["pe"])
    return tok, models.CLIPModel(mol, spec, m["emb_dim"], m.get("init_temp", 0.07))


@torch.no_grad()
def embed_molecules(clip, tok, smiles, dev, bs: int = 512) -> np.ndarray:
    clip.eval()
    out = []
    for i in range(0, len(smiles), bs):
        enc = tokenize_smiles(tok, list(smiles[i:i + bs]))
        out.append(clip.embed_mol(enc["input_ids"].to(dev), enc["attention_mask"].to(dev)).float().cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def embed_spectra(clip, ds, dev, bs: int = 64) -> np.ndarray:
    clip.eval()
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0,
                        collate_fn=lambda b: pad_tokens([x["tokens"] for x in b]))
    out = []
    for spec in loader:
        z, _ = clip.embed_spec(**{k: v.to(dev) for k, v in spec.items()})
        out.append(z.float().cpu())
    return torch.cat(out).numpy()


def retrieval_block(zq, zlib, true_pos, q_form, lib_form, chunk: int = 512) -> dict:
    # queries are ranked independently, so chunking changes memory use, not the result
    r_all, r_form = [], []
    for i in range(0, len(zq), chunk):
        sl = slice(i, i + chunk)
        sim = zq[sl] @ zlib.T
        r_all.append(metrics.retrieval_ranks(sim, true_pos[sl]))
        r_form.append(metrics.retrieval_ranks(sim, true_pos[sl], metrics.formula_mask(q_form[sl], lib_form)))
    r_all, r_form = np.concatenate(r_all), np.concatenate(r_form)
    return {"unconstrained": metrics.retrieval_metrics(r_all), "formula": metrics.retrieval_metrics(r_form),
            "_ranks_unconstrained": r_all, "_ranks_formula": r_form}


def conformal_block(zq, zlib, true_pos, cal_m, eval_m, alphas, temp, groups=None, seed=0) -> dict:
    sim = zq @ zlib.T
    rng = np.random.default_rng(seed)
    out = {}
    for a in alphas:
        s_cal = conformal.retrieval_scores(sim[cal_m], true_pos[cal_m])
        q = conformal.conformal_quantile(s_cal, a)
        sets = conformal.threshold_sets(sim[eval_m], q)
        rep = {"THR": conformal.set_report(sets, true_pos[eval_m], None if groups is None else groups[eval_m])}
        prob = conformal.softmax(sim, temp)
        qa = conformal.conformal_quantile(conformal.aps_scores(prob[cal_m], true_pos[cal_m], rng), a)
        rep["APS"] = conformal.set_report(conformal.aps_sets(prob[eval_m], qa, rng), true_pos[eval_m],
                                          None if groups is None else groups[eval_m])
        if groups is not None:   # Mondrian (group-conditional) threshold sets
            qg = conformal.mondrian_qhat(s_cal, groups[cal_m], a)
            qv = np.array([qg.get(g, np.inf) for g in groups[eval_m]])
            sets_m = (1.0 - sim[eval_m]) <= qv[:, None]
            rep["THR_mondrian"] = conformal.set_report(sets_m, true_pos[eval_m], groups[eval_m])
        out[f"alpha={a}"] = rep
    return out


def novelty_bins(test_smiles, train_smiles, edges=(0.4, 0.6)) -> np.ndarray:
    sim = chem.max_train_similarity(chem.bit_fps(test_smiles, "morgan"), chem.bit_fps(train_smiles, "morgan"))
    return np.digitize(sim, edges)       # 0: <0.4 (novel), 1: 0.4-0.6, 2: >=0.6 (familiar)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args(argv)
    cfg = utils.load_config(args.config, args.overrides)
    seed, split = int(cfg.get("seed", 0)), cfg.get("split", "scaffold")
    utils.seed_all(seed)
    dev = utils.device()
    log = utils.ComputeLog()
    out_dir = Path(cfg["out_dir"]) / f"{cfg['name']}_{split}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "results.json").exists() and not cfg.get("overwrite", False):
        print("skip (already done):", out_dir)   # makes run_all.sh / Colab blocks resumable
        return
    state_path = out_dir / "model_state.pt"
    resume = state_path.exists() and cfg.get("resume_from_state", True) and not cfg.get("overwrite", False)
    if resume:
        print("resume: evaluating the saved model, training skipped:", state_path, flush=True)

    data = utils.load_npz(cfg["data"])
    if cfg.get("max_molecules"):
        keep = np.random.default_rng(0).permutation(len(data["smiles"]))[: int(cfg["max_molecules"])]
        keep.sort()
        data = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(data["smiles"]) else v)
                for k, v in data.items()}
    tr, va, te = utils.get_split(data, split, seed, cache_dir=cfg.get("split_dir"))
    # hold out molecules that have experimental spectra (DFT->experiment test)
    exp = utils.load_npz(cfg["exp_data"]) if cfg.get("exp_data") else None
    if exp is not None:
        ik = np.array([chem.inchikey(s) for s in data["smiles"]])
        hold = np.isin(ik, [chem.inchikey(s) for s in exp["smiles"]])
        tr, va = tr[~hold[tr]], va[~hold[va]]
        te = np.union1d(te, np.nonzero(hold)[0])

    tok, clip = build(cfg, list(data["smiles"][tr]))
    clip.spec_enc.grad_checkpoint = bool(cfg.get("model", {}).get("grad_checkpoint", False))
    clip.to(dev)
    tc = TokenCfg(**cfg.get("tokens", {}))
    T = cfg["train"]
    ds_tr = PairDataset(data, tr, "random", train=True, smiles_aug=T.get("smiles_aug", True),
                        phys_aug=T.get("phys_aug", True), token_cfg=tc, seed=seed, view_probs=T.get("view_probs"))
    dl = DataLoader(ds_tr, batch_size=T["batch_size"], shuffle=True, drop_last=True,
                    num_workers=T.get("workers", 2), collate_fn=collate_pairs(tok), worker_init_fn=worker_init)
    mol_params = [p for n, p in clip.named_parameters() if n.startswith("mol_enc.") and p.requires_grad]
    other = [p for n, p in clip.named_parameters() if not n.startswith("mol_enc.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": mol_params, "lr": T["lr_mol"]}, {"params": other, "lr": T["lr"]}],
                            weight_decay=T.get("weight_decay", 0.01))
    total = T["epochs"] * len(dl)
    warm = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    lam = float(T.get("lambda_msm", 0.0))
    gen = torch.Generator().manual_seed(seed)

    # optional MSM-only pre-training of the spectral encoder (Experiment C: 'msm_pre')
    for ep in range(0 if resume else int(T.get("msm_pretrain_epochs", 0))):
        clip.train()
        for b in dl:
            spec = {k: v.to(dev) for k, v in b["spec"].items()}
            mm = models.span_mask(spec["pad_mask"].cpu(), T.get("mask_ratio", 0.3), span=tuple(T.get("mask_span", (2, 6))),
                                     generator=gen).to(dev)
            _, tok_m = clip.spec_enc(**spec, msm_mask=mm)
            loss = clip.spec_enc.msm_loss(tok_m, spec["values"], mm)
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"[msm-pre] epoch {ep} loss {loss.item():.4f}", flush=True)

    # validation library (both views) for model selection
    ds_va = PairDataset(data, va, "both", token_cfg=tc)
    best, best_state, history = -1.0, None, []
    for ep in range(0 if resume else T["epochs"]):
        clip.train()
        tot, n = 0.0, 0
        for b in dl:
            ids, att = b["input_ids"].to(dev), b["attention_mask"].to(dev)
            spec = {k: v.to(dev) for k, v in b["spec"].items()}
            zm = clip.embed_mol(ids, att)
            zs, _ = clip.embed_spec(**spec)
            loss = models.info_nce(zm, zs, clip.logit_scale)
            if lam > 0:
                mm = models.span_mask(spec["pad_mask"].cpu(), T.get("mask_ratio", 0.3), span=tuple(T.get("mask_span", (2, 6))),
                                     generator=gen).to(dev)
                _, tok_m = clip.spec_enc(**spec, msm_mask=mm)
                loss = loss + lam * clip.spec_enc.msm_loss(tok_m, spec["values"], mm)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(clip.parameters(), 1.0)
            opt.step()
            sched.step()
            tot, n = tot + loss.item(), n + 1
        zl = embed_molecules(clip, tok, data["smiles"][va], dev)
        zq = embed_spectra(clip, ds_va, dev)
        r1 = metrics.retrieval_metrics(metrics.retrieval_ranks(zq @ zl.T, np.arange(len(va))))["R@1"]
        history.append({"epoch": ep, "train_loss": tot / max(n, 1), "val_R@1": r1,
                        "temperature": float(1 / clip.logit_scale.detach().exp())})
        print(history[-1], flush=True)
        if r1 > best:
            best = r1
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in clip.state_dict().items()})
    if resume:
        clip.load_state_dict(torch.load(state_path, map_location="cpu"))
        hp = out_dir / "history.json"
        history = json.loads(hp.read_text()) if hp.exists() else []
    else:
        clip.load_state_dict(best_state)
        torch.save({k: v for k, v in best_state.items()}, state_path)
        utils.write_json(out_dir / "history.json", history)

    # ------------------------------------------------------------------ evaluation
    res = {"config": cfg, "history": history, "resumed_from_saved_state": bool(resume), "params_mol": models.count_parameters(clip.mol_enc),
           "params_total": models.count_parameters(clip), "n": {"train": len(tr), "val": len(va), "test": len(te)}}
    te_smi = data["smiles"][te]
    lib_test = embed_molecules(clip, tok, te_smi, dev)
    all_smi = data["smiles"]
    lib_all = embed_molecules(clip, tok, all_smi, dev) if cfg["eval"].get("full_library", True) else None
    form_all = np.array([chem.formula(s) for s in all_smi])
    form_te = form_all[te]
    temp = float(1 / clip.logit_scale.detach().exp())
    sc = utils.scaffold_ids(all_smi)
    cal, ev = chem.split_calibration(np.arange(len(te)), sc[te], 0.5, seed)
    cal_m = np.zeros(len(te), bool)
    cal_m[cal] = True
    groups = novelty_bins(list(te_smi), list(all_smi[tr])) if cfg["eval"].get("novelty_bins", True) else None
    res["retrieval"], res["conformal"], res["truncation"] = {}, {}, {}
    ranks_store = {}
    for view in [v for v in ("ir", "raman", "both") if v == "both" or v in data]:
        zq = embed_spectra(clip, PairDataset(data, te, view, token_cfg=tc), dev)
        block = retrieval_block(zq, lib_test, np.arange(len(te)), form_te, form_te)
        ranks_store[f"{view}_test"] = block.pop("_ranks_unconstrained")
        block.pop("_ranks_formula")
        res["retrieval"][f"{view}|test_library"] = block
        if lib_all is not None:
            b2 = retrieval_block(zq, lib_all, te, form_te, form_all)
            ranks_store[f"{view}_all"] = b2.pop("_ranks_unconstrained")
            b2.pop("_ranks_formula")
            res["retrieval"][f"{view}|full_library"] = b2
        res["conformal"][view] = conformal_block(zq, lib_test, np.arange(len(te)), cal_m, ~cal_m,
                                                 cfg["eval"].get("alphas", [0.1, 0.05]), temp, groups, seed)
    # instrument-range truncation: physical PE can drop unmeasured windows; index PE must zero-fill
    for name, rng_ in cfg["eval"].get("truncations", {}).items():
        for drop in (True, False):
            for view in [v for v in ("raman", "ir") if v in data]:
                ds = PairDataset(data, te, view, token_cfg=tc, truncate=tuple(rng_), drop_unmeasured=drop)
                zq = embed_spectra(clip, ds, dev)
                b = retrieval_block(zq, lib_test, np.arange(len(te)), form_te, form_te)
                b.pop("_ranks_unconstrained")
                b.pop("_ranks_formula")
                res["truncation"][f"{view}|{name}|{'drop' if drop else 'zerofill'}"] = b
    # DFT -> experiment: identical molecules, DFT vs experimental query spectra, same library
    if exp is not None and lib_all is not None:
        ik_all = {chem.inchikey(s): i for i, s in enumerate(all_smi)}
        rows = np.array([ik_all[chem.inchikey(s)] for s in exp["smiles"]])
        res["dft_to_exp"] = {}
        for view in [v for v in ("ir", "raman") if v in exp]:
            ok = np.isfinite(exp[view].astype(np.float32)).sum(1) > 50      # >= 200 cm^-1 measured
            e = {"smiles": exp["smiles"][ok], "grid": exp["grid"], view: exp[view][ok]}
            z_exp = embed_spectra(clip, PairDataset(e, np.arange(ok.sum()), view, token_cfg=tc), dev)
            z_dft = embed_spectra(clip, PairDataset(data, rows[ok], view, token_cfg=tc), dev)
            fq = form_all[rows[ok]]
            res["dft_to_exp"][view] = {
                "n": int(ok.sum()),
                "dft": {k: v for k, v in retrieval_block(z_dft, lib_all, rows[ok], fq, form_all).items() if not k.startswith("_")},
                "exp": {k: v for k, v in retrieval_block(z_exp, lib_all, rows[ok], fq, form_all).items() if not k.startswith("_")}}
            # conformal sets for experimental queries (full library): (a) threshold calibrated on DFT
            # spectra of held-out test molecules, (b) re-calibrated on n experimental spectra
            z_cal = embed_spectra(clip, PairDataset(data, te[cal_m], view, token_cfg=tc), dev)
            q_dft = conformal.conformal_quantile(conformal.retrieval_scores(z_cal @ lib_all.T, te[cal_m]), 0.1)
            sim_e = z_exp @ lib_all.T
            cp = {"dft_calibrated": conformal.set_report(conformal.threshold_sets(sim_e, q_dft), rows[ok])}
            s_e = conformal.retrieval_scores(sim_e, rows[ok])
            rng_e = np.random.default_rng(seed)
            for n_cal in (20, 50, 100):
                if ok.sum() < n_cal + 20:
                    continue
                covs, sizes = [], []
                for _ in range(100):
                    perm = rng_e.permutation(int(ok.sum()))
                    c_, e_ = perm[:n_cal], perm[n_cal:]
                    q_ = conformal.conformal_quantile(s_e[c_], 0.1)
                    sets_ = conformal.threshold_sets(sim_e[e_], q_)
                    covs.append(sets_[np.arange(len(e_)), rows[ok][e_]].mean())
                    sizes.append(sets_.sum(1).mean())
                cp[f"exp_calibrated_n{n_cal}"] = {"coverage": float(np.mean(covs)), "mean_size": float(np.mean(sizes)),
                                                  "repeats": 100}
            res["dft_to_exp"][view]["conformal_alpha0.1"] = cp
    res["compute"] = log.summary()
    utils.write_json(out_dir / "results.json", res)
    np.savez_compressed(out_dir / "per_query_ranks.npz", test_idx=te, **ranks_store)
    print("wrote", out_dir / "results.json")


if __name__ == "__main__":
    main()
