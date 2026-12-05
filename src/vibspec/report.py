"""Aggregate experiment outputs into the study's tables, statistics and diagnostic plots.

    python -m vibspec.report --results results --out results/summary

Every number that appears in the manuscript is written to summary.json by this script;
scripts/fill_manuscript.py copies them into the .docx placeholders. Nothing is typed by hand.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import stats
from .spectra import REGIONS

REG = list(REGIONS)
MAIN_METRICS = ["sis", "cosine", "f1_15"] + [f"sis_{r}" for r in REG]


def _dataset_tag(cfg: dict) -> str:
    stem = Path(str(cfg.get("data", ""))).stem.lower()
    return "" if stem.startswith("qm9s") else f"|data={stem}"


def _cell_key(cfg: dict) -> str:
    frac = float(cfg.get("train_fraction", 1.0) or 1.0)
    suffix = (f"|frac={frac:g}" if frac < 1.0 else "") + _dataset_tag(cfg)
    return _cell_key_core(cfg) + suffix


def _cell_key_core(cfg: dict) -> str:
    m = cfg["model"]
    f = m["family"]
    if f == "chemberta":
        return f"chemberta|{m.get('adapt', 'lora')}|{m.get('smiles_mode', 'canonical')}|tta={int(bool(m.get('report_tta_as_main')))}|{m.get('feats', 'none')}"
    if f == "gine":
        return f"gine|L={m['gine_layers']}|{m.get('feats', 'none')}"
    if f == "ecfp_mlp":
        return f"ecfp_mlp|{m.get('feats')}"
    return f


def collect_expB(root: Path, sub: str = "expB") -> dict:
    """{(split, modality, cell): {seed: (results, per_molecule)}} for the run folders under root/sub."""
    runs = defaultdict(dict)
    for rj in Path(root).glob(f"{sub}/**/results.json"):
        r = json.load(open(rj))
        c = r["config"]
        pm = dict(np.load(rj.parent / "per_molecule.npz"))
        key = (c.get("split", "scaffold"), c.get("modality", "raman"))
        runs[key + (_cell_key(c),)][int(c.get("seed", 0))] = (r, pm)
        tta_file = rj.parent / "per_molecule_tta.npz"
        if tta_file.exists():   # same trained model, test-time augmentation as the predictor
            r_tta = dict(r, test=r["test_tta"])
            cell_tta = _cell_key(c).replace("|tta=0|", "|tta=1|", 1)
            runs[key + (cell_tta,)][int(c.get("seed", 0))] = (r_tta, dict(np.load(tta_file)))
    return runs


def seed_table(runs: dict) -> list[dict]:
    rows = []
    for (split, mod, cell), seeds in sorted(runs.items()):
        row = {"split": split, "modality": mod, "cell": cell, "n_seeds": len(seeds)}
        for m in MAIN_METRICS:
            vals = [r["test"][m] for r, _ in seeds.values() if m in r["test"]]
            if vals:
                row[m] = float(np.mean(vals))
                row[m + "_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        cov = [r["conformal"]["alpha=0.1"]["coverage_sis_bound"] for r, _ in seeds.values() if "conformal" in r]
        if cov:
            row["cp_coverage_a0.1"] = float(np.mean(cov))
        inv = [r["invariance"]["mean_sid_to_tta_mean"] for r, _ in seeds.values() if "invariance" in r]
        if inv:
            row["smiles_inconsistency"] = float(np.mean(inv))
        rows.append(row)
    return rows


def seed_avg_per_molecule(seeds: dict, metric: str):
    """Average per-molecule metric over seeds (molecules aligned through test_idx)."""
    arrs, idx = [], None
    for _, pm in seeds.values():
        if idx is None:
            idx = pm["test_idx"]
        assert np.array_equal(idx, pm["test_idx"]), "seeds must share the split for paired tests"
        arrs.append(pm[metric])
    return idx, np.mean(arrs, 0)


def hypothesis_tests(runs: dict, split="scaffold", mod="raman", reference_gnn: str | None = None,
                     adapt: str = "lora", dataset: str = "") -> dict:
    """Pre-registered contrasts (docs/PROTOCOL.md, Section 4):

    H0-gap       GNN_best - ChemBERTa(canonical)                        per region
    H-invariance [ChemBERTa(randomized+TTA) - ChemBERTa(canonical)] / gap   (gap closure)
    H-locality   [ChemBERTa(canonical)+ECFP_r - ChemBERTa(canonical)] / gap  for r = 1, 2, 3
    plus the GINE depth curve (receptive field L).  Holm correction over all contrasts.
    """
    tag = f"|data={dataset}" if dataset else ""
    cells = {c[: len(c) - len(tag)] if tag else c: s for (sp, md, c), s in runs.items()
             if sp == split and md == mod and "|frac=" not in c and (c.endswith(tag) if tag else "|data=" not in c)}
    base_key = next((c for c in cells if c.startswith(f"chemberta|{adapt}|canonical|tta=0|none")), None)
    gnn_keys = sorted([c for c in cells if c.startswith("gine|") and c.endswith("|none")])
    if base_key is None or not gnn_keys:
        return {"status": "insufficient runs for hypothesis tests"}
    out_val = None
    if reference_gnn is None:     # best GINE depth chosen on *validation* SIS, not test
        # the stored checkpoint is the best validation epoch, so select on that epoch's value
        reference_gnn = max(gnn_keys, key=lambda c: np.mean([max(h["val_sis"] for h in r["history"]) if r.get("history") else 0
                                                              for r, _ in cells[c].values()]))
        out_val = {c: float(np.mean([max(h["val_sis"] for h in r["history"]) for r, _ in cells[c].values() if r.get("history")]))
                   for c in gnn_keys}
    out = {"baseline": base_key, "reference_gnn": reference_gnn, "contrasts": {}, "closure": {}}
    if out_val is not None:
        out["gine_val_sis"] = out_val
    pvals = {}
    for metric in ["sis"] + [f"sis_{r}" for r in REG]:
        _, b = seed_avg_per_molecule(cells[base_key], metric)
        _, g = seed_avg_per_molecule(cells[reference_gnn], metric)
        gap = stats.paired_difference(g, b)
        out["contrasts"][f"gap|{metric}"] = gap
        pvals[f"gap|{metric}"] = gap["wilcoxon_p"]
        for c in cells:
            if c in (base_key, reference_gnn) or not c.startswith(f"chemberta|{adapt}"):
                continue
            _, x = seed_avg_per_molecule(cells[c], metric)
            d = stats.paired_difference(x, b)
            out["contrasts"][f"{c} - base|{metric}"] = d
            pvals[f"{c} - base|{metric}"] = d["wilcoxon_p"]
            if abs(gap["mean_diff"]) > 1e-9:
                out["closure"][f"{c}|{metric}"] = d["mean_diff"] / gap["mean_diff"]
                # bootstrap CI of the ratio: resample molecules jointly for numerator and gap
                rng = np.random.default_rng(0)
                n = len(b)
                rs = []
                for _ in range(1000):
                    k = rng.integers(0, n, n)
                    den = (g[k] - b[k]).mean()
                    if abs(den) > 1e-12:
                        rs.append((x[k] - b[k]).mean() / den)
                out.setdefault("closure_ci", {})[f"{c}|{metric}"] = [float(np.quantile(rs, 0.025)), float(np.quantile(rs, 0.975))]
    adj = stats.holm(pvals)
    for k in out["contrasts"]:
        out["contrasts"][k]["p_holm"] = adj[k]
    out["gine_depth_curve"] = {c: float(np.mean([r["test"]["sis"] for r, _ in cells[c].values()])) for c in gnn_keys}
    return out


def hypothesis_tests_stratified(runs: dict, split="scaffold", mod="raman", adapt: str = "lora", dataset: str = "",
                                seeds: list[int] | None = None, n_boot: int = 2000, sesoi_floor: float = 0.01) -> dict:
    """The pre-registered contrasts of hypothesis_tests(), for seeds that each carry their own
    scaffold split. Every contrast is computed within a seed (identical test molecules) and
    pooled over seeds with equal weight (stats.stratified_paired). Closure fractions are ratios
    of pooled means, with a stratified bootstrap that resamples numerator and gap jointly.
    The smallest effect size of interest of a gap is max(sesoi_floor, 2 x SD over seeds of the
    seed-level gap) (protocol Section 7)."""
    tag = f"|data={dataset}" if dataset else ""
    cells = {c[: len(c) - len(tag)] if tag else c: s for (sp, md, c), s in runs.items()
             if sp == split and md == mod and "|frac=" not in c and (c.endswith(tag) if tag else "|data=" not in c)}
    base_key = next((c for c in cells if c.startswith(f"chemberta|{adapt}|canonical|tta=0|none")), None)
    gnn_keys = sorted([c for c in cells if c.startswith("gine|") and c.endswith("|none")])
    if base_key is None or not gnn_keys:
        return {"status": "insufficient runs for hypothesis tests"}
    if seeds is None:
        seeds = sorted(set.intersection(*[set(v) for v in cells.values()]))
    cells = {c: v for c, v in cells.items() if all(s in v for s in seeds)}
    val = {c: float(np.mean([max(h["val_sis"] for h in cells[c][s][0]["history"]) for s in seeds])) for c in gnn_keys if c in cells}
    ref = max(val, key=val.get)
    out = {"baseline": base_key, "reference_gnn": ref, "seeds": seeds, "gine_val_sis": val,
           "contrasts": {}, "closure": {}, "closure_ci": {}, "closure_per_seed": {}, "sesoi": {}}

    def arr(c, s, metric):
        pm = cells[c][s][1]
        return pm["test_idx"], np.asarray(pm[metric], float)

    sizes = [len(cells[base_key][s][1]["test_idx"]) for s in seeds]
    idx = stats.boot_indices(sizes, n_boot)
    pvals = {}
    for metric in ["sis"] + [f"sis_{r}" for r in REG]:
        b, g = {}, {}
        for s in seeds:
            ib, b[s] = arr(base_key, s, metric)
            ig, g[s] = arr(ref, s, metric)
            assert np.array_equal(ib, ig), "models of one seed must share the test molecules"
        gap = stats.stratified_paired([g[s] - b[s] for s in seeds], idx)
        gboot = gap.pop("_boot")
        out["contrasts"][f"gap|{metric}"] = gap
        pvals[f"gap|{metric}"] = gap["p"]
        out["sesoi"][metric] = max(sesoi_floor, 2 * gap["sd_strata"]) if gap["sd_strata"] is not None else sesoi_floor
        for c in cells:
            if c in (base_key, ref) or not c.startswith(f"chemberta|{adapt}"):
                continue
            x = {s: arr(c, s, metric)[1] for s in seeds}
            d = stats.stratified_paired([x[s] - b[s] for s in seeds], idx)
            dboot = d.pop("_boot")
            out["contrasts"][f"{c} - base|{metric}"] = d
            pvals[f"{c} - base|{metric}"] = d["p"]
            if abs(gap["mean_diff"]) > 1e-9:
                out["closure"][f"{c}|{metric}"] = d["mean_diff"] / gap["mean_diff"]
                ok = np.abs(gboot) > 1e-12
                rs = dboot[ok] / gboot[ok]
                out["closure_ci"][f"{c}|{metric}"] = [float(np.quantile(rs, 0.025)), float(np.quantile(rs, 0.975))]
                out["closure_per_seed"][f"{c}|{metric}"] = [float(dm / gm) if abs(gm) > 1e-12 else None
                                                           for dm, gm in zip(d["per_stratum"], gap["per_stratum"])]
    adj = stats.holm(pvals)
    for k in out["contrasts"]:
        out["contrasts"][k]["p_holm"] = adj[k]
    out["gine_depth_curve"] = {c: float(np.mean([cells[c][s][0]["test"]["sis"] for s in seeds])) for c in gnn_keys if c in cells}
    return out


def collect_expA(root: Path) -> list[dict]:
    rows = []
    for rj in root.glob("expA/**/results.json"):
        r = json.load(open(rj))
        c = r["config"]
        row = {"name": c["name"], "split": c.get("split"), "seed": c.get("seed"), "pe": c["model"]["pe"],
               "adapt": c["model"]["adapt"], "lambda_msm": c["train"].get("lambda_msm", 0),
               "phys_aug": c["train"].get("phys_aug"), "params_mol": r.get("params_mol"), "compute": r.get("compute")}
        for k, v in r["retrieval"].items():
            for cons, mets in v.items():
                for mk, mv in mets.items():
                    row[f"ret|{k}|{cons}|{mk}"] = mv
        for k, v in r.get("truncation", {}).items():
            for cons, mets in v.items():
                row[f"trunc|{k}|{cons}|R@1"] = mets["R@1"]
        for view, blk in r.get("conformal", {}).items():
            for a, rep in blk.items():
                for meth, rr in rep.items():
                    row[f"cp|{view}|{a}|{meth}|coverage"] = rr["coverage"]
                    row[f"cp|{view}|{a}|{meth}|mean_size"] = rr["mean_size"]
        for view, blk in r.get("conformal", {}).items():
            for a, rep in blk.items():
                for meth, rr in rep.items():
                    for g, gg in rr.get("by_group", {}).items():
                        row[f"cpg|{view}|{a}|{meth}|g{g}|coverage"] = gg["coverage"]
                        row[f"cpg|{view}|{a}|{meth}|g{g}|mean_size"] = gg["mean_size"]
                        row[f"cpg|{view}|{a}|{meth}|g{g}|n"] = gg["n"]
                    row[f"cp|{view}|{a}|{meth}|n_eval"] = rr["n"]
        row["n_test"] = r.get("n", {}).get("test")
        for view, blk in r.get("dft_to_exp", {}).items():
            row[f"d2e|{view}|n"] = blk.get("n")
            for k2, cpr in blk.get("conformal_alpha0.1", {}).items():
                row[f"d2e|{view}|cp|{k2}|coverage"] = cpr["coverage"]
                row[f"d2e|{view}|cp|{k2}|mean_size"] = cpr["mean_size"]
            for dom in ("dft", "exp"):
                for cons, mets in blk[dom].items():
                    row[f"d2e|{view}|{dom}|{cons}|R@1"] = mets["R@1"]
                    row[f"d2e|{view}|{dom}|{cons}|R@10"] = mets["R@10"]
        rows.append(row)
    return rows


def collect_meta(root: Path) -> dict:
    """Dataset / split statistics from the first scaffold-split seed-0 run of Experiment B."""
    meta = {}
    for rj in sorted(root.glob("expB/**/results.json")):
        r = json.load(open(rj))
        c = r["config"]
        if c.get("split") != "scaffold" or int(c.get("seed", 0)) != 0 or _dataset_tag(c) or float(c.get("train_fraction", 1) or 1) < 1:
            continue
        meta["n"] = r["n"]
        nov = np.load(rj.parent / "per_molecule.npz")["novelty"]
        meta["novelty_counts"] = [int((nov < 0.4).sum()), int(((nov >= 0.4) & (nov < 0.6)).sum()), int((nov >= 0.6).sum())]
        try:
            from . import utils
            d = utils.load_npz(c["data"])
            meta["n_molecules"] = int(len(d["smiles"]))
            if "n_dropped" in d:
                meta["n_dropped"] = int(d["n_dropped"])
            tr, va, te = utils.get_split(d, "scaffold", 0, cache_dir=c.get("split_dir"))
            sc = utils.scaffold_ids(d["smiles"])
            meta["n_scaffolds_train"], meta["n_scaffolds_test"] = int(len(set(sc[tr]))), int(len(set(sc[te])))
        except Exception as e:      # data not available where the report runs
            meta["note"] = f"dataset statistics unavailable: {e}"
        break
    return meta


def collect_compute(root: Path) -> dict:
    out = {}
    for exp in ("expA", "expB"):
        walls, mems, vram = [], [], []
        for rj in root.glob(f"{exp}/**/results.json"):
            cpt = json.load(open(rj)).get("compute") or {}
            walls.append(cpt.get("wall_s", 0.0))
            mems.append(cpt.get("peak_rss_mb", 0.0))
            vram.append(cpt.get("peak_vram_mb", 0.0))
        if walls:
            out[exp] = {"runs": len(walls), "mean_wall_h": float(np.mean(walls) / 3600), "total_wall_h": float(np.sum(walls) / 3600),
                        "max_rss_mb": float(np.max(mems)), "max_vram_mb": float(np.max(vram))}
    return out


# ------------------------------------------------------------------ figures
def fig_gap_by_region(tests: dict, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if "closure" not in tests:
        return
    cells = sorted({k.split("|sis")[0] for k in tests["closure"]})
    fig, ax = plt.subplots(figsize=(7.0, 3.2), dpi=300)
    w = 0.8 / max(len(cells), 1)
    for i, c in enumerate(cells):
        y = [tests["closure"].get(f"{c}|sis_{r}", np.nan) for r in REG]
        ax.bar(np.arange(len(REG)) + i * w, y, w, label=c.split("|", 2)[-1].replace("|tta=0", ""))
    ax.axhline(1.0, ls="--", lw=0.8, c="k")
    ax.axhline(0.0, lw=0.6, c="k")
    ax.set_xticks(np.arange(len(REG)) + w * (len(cells) - 1) / 2)
    ax.set_xticklabels(["Fingerprint\n500–1500", "Multiple-bond\n1500–2500", "X–H stretch\n2500–4000"])
    ax.set_ylabel("Fraction of GNN gap closed")
    ax.legend(fontsize=6, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig_gap_closure.png")
    fig.savefig(out / "fig_gap_closure.tiff")
    plt.close(fig)


# ------------------------------------------------------------------ further figures (Figures 3-5, S-figs)
PAL = {"chemberta": "#257de0", "gine": "#f47230", "ecfp_mlp": "#00b894", "knn": "#9e9e9e"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.linewidth": 0.6})
    return plt


def fig_locality_curves(table: list[dict], out: Path, split="scaffold", mod="raman", dataset: str = ""):
    """Figure 3: SIS vs receptive field - GINE depth L and ECFP radius r (MLP and ChemBERTa+ECFP_r)."""
    import re
    plt = _plt()
    tag = f"|data={dataset}" if dataset else ""
    rows = [dict(r, cell=r["cell"][: len(r["cell"]) - len(tag)] if tag else r["cell"]) for r in table
            if r["split"] == split and r["modality"] == mod and "|frac=" not in r["cell"]
            and (r["cell"].endswith(tag) if tag else "|data=" not in r["cell"])]
    fig, ax = plt.subplots(figsize=(3.3, 2.4), dpi=300)
    def series(prefix, parse):
        pts = sorted((parse(r["cell"]), r["sis"], r.get("sis_sd", 0)) for r in rows if r["cell"].startswith(prefix)
                     and parse(r["cell"]) is not None)
        return [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]
    num = lambda pat, c: int(re.search(pat, c).group(1)) if re.search(pat, c) else None
    gx, gy, ge = series("gine|L=", lambda c: num(r"L=(\d+)", c) if c.endswith("|none") else None)
    ex, ey, ee = series("ecfp_mlp|ecfp", lambda c: num(r"ecfp(\d+)$", c))
    cx, cy, ce = series("chemberta|lora|canonical|tta=0|ecfp", lambda c: num(r"ecfp(\d+)$", c))
    for x, y, e, lab, col, mk in [(gx, gy, ge, "GINE (L = hops)", PAL["gine"], "o"),
                                  (ex, ey, ee, "ECFP$_r$-MLP", PAL["ecfp_mlp"], "s"),
                                  (cx, cy, ce, "ChemBERTa + ECFP$_r$", PAL["chemberta"], "^")]:
        if x:
            ax.errorbar(x, y, yerr=e, color=col, marker=mk, ms=4, lw=1.5, capsize=2, label=lab)
    base = [r["sis"] for r in rows if r["cell"].startswith(f"chemberta|lora|canonical|tta=0|none")]
    if base:
        ax.axhline(base[0], color=PAL["chemberta"], ls="--", lw=1, label="ChemBERTa (canonical)")
    ax.set_xlabel("receptive field (bond hops L, or ECFP radius r)")
    ax.set_ylabel("test SIS")
    ax.legend(fontsize=5.5, frameon=False)
    fig.tight_layout()
    for ext in ("png", "tiff"):
        fig.savefig(out / f"fig_locality_curves.{ext}")
    plt.close(fig)


def fig_invariance(root: Path, out: Path, split="scaffold", mod="raman"):
    """Figure 4: per-molecule SMILES inconsistency vs prediction error (canonical-trained model)."""
    plt = _plt()
    for rj in root.glob("expB/**/results.json"):
        r = json.load(open(rj))
        c = r["config"]
        if (c["model"]["family"] == "chemberta" and c["model"].get("smiles_mode") == "canonical"
                and c.get("split") == split and c.get("modality") == mod and int(c.get("seed", 0)) == 0
                and (rj.parent / "per_mol_inconsistency.npy").exists() and c["model"].get("feats", "none") == "none"):
            inc = np.load(rj.parent / "per_mol_inconsistency.npy")
            sis = np.load(rj.parent / "per_molecule.npz")["sis"]
            from scipy.stats import spearmanr
            rho = spearmanr(inc, 1 - sis).statistic
            fig, ax = plt.subplots(figsize=(3.3, 2.4), dpi=300)
            ax.scatter(inc, 1 - sis, s=3, alpha=0.35, color=PAL["chemberta"], lw=0)
            ax.set_xscale("log")
            ax.set_xlabel("SMILES inconsistency (mean SID to TTA mean)")
            ax.set_ylabel("error (1 − SIS)")
            ax.set_title(f"Spearman ρ = {rho:.2f}", fontsize=7)
            fig.tight_layout()
            for ext in ("png", "tiff"):
                fig.savefig(out / f"fig_invariance.{ext}")
            plt.close(fig)
            return float(rho)
    return None


def fig_conformal(rowsA: list[dict], out: Path, view="both"):
    """Figure 5: empirical coverage vs nominal for threshold / APS / Mondrian sets."""
    plt = _plt()
    main = [r for r in rowsA if r["name"] == "main" and r["split"] == "scaffold"]
    if not main:
        return
    fig, ax = plt.subplots(figsize=(3.3, 2.4), dpi=300)
    for meth, col, mk in [("THR", "#257de0", "o"), ("APS", "#f47230", "s"), ("THR_mondrian", "#00b894", "^")]:
        xs, ys = [], []
        for a in (0.1, 0.05):
            v = [r.get(f"cp|{view}|alpha={a}|{meth}|coverage") for r in main]
            v = [x for x in v if x is not None]
            if v:
                xs.append(1 - a)
                ys.append(np.mean(v))
        if xs:
            ax.plot(xs, ys, marker=mk, color=col, lw=1.5, ms=4, label=meth.replace("_", " "))
    ax.plot([0.88, 0.97], [0.88, 0.97], color="#9e9e9e", ls="--", lw=0.8, label="nominal")
    ax.set_xlabel("nominal coverage 1 − α")
    ax.set_ylabel("empirical coverage")
    ax.legend(fontsize=5.5, frameon=False)
    fig.tight_layout()
    for ext in ("png", "tiff"):
        fig.savefig(out / f"fig_conformal.{ext}")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/summary")
    ap.add_argument("--adapt", default="lora")
    ap.add_argument("--dataset", default="", help="'' = QM9S; otherwise the data file stem (e.g. mol2raman)")
    a = ap.parse_args(argv)
    root, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runsB = collect_expB(root)
    summary = {"expB_table": seed_table(runsB), "expA_rows": collect_expA(root), "tests": {},
               "meta": collect_meta(root), "compute": collect_compute(root)}
    for split in ("scaffold", "random"):
        for mod in ("raman", "ir"):
            t = hypothesis_tests(runsB, split, mod, adapt=a.adapt, dataset=a.dataset)
            summary["tests"][f"{split}|{mod}"] = t
            if split == "scaffold" and mod == "raman":
                fig_gap_by_region(t, out)
    fig_locality_curves(summary["expB_table"], out, dataset=a.dataset)
    if not a.dataset:   # replication on a second DFT dataset (Mol2Raman), if present
        summary["tests"]["scaffold|raman|mol2raman"] = hypothesis_tests(runsB, "scaffold", "raman", adapt=a.adapt,
                                                                        dataset="mol2raman_grid4")
    summary["invariance_spearman_scaffold_raman"] = fig_invariance(root, out)
    fig_conformal(summary["expA_rows"], out)
    json.dump(summary, open(out / "summary.json", "w"), indent=2, default=float)
    print("wrote", out / "summary.json")


if __name__ == "__main__":
    main()
