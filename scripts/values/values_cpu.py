"""Run outputs of the CPU-scale study -> manuscript/values.json.

Every number that appears in the manuscript or the Supporting Information is a key here and
is read from the archived run folders (results.json, per-molecule files) or from the
prepared data files; nothing is typed by hand. A key whose result does not exist is left
out, and the document builders print it as a visible placeholder.

    PYTHONPATH=src python manuscript/values_cpu.py --runs <work>/runs --cache <work>/.cache \
        --out results/values.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats as sst

from vibspec import report

B_TAG = {"knn": "knn", "ecfp1": "ecfp1", "ecfp2": "ecfp2", "ecfp3": "ecfp3", "gine1": "gine_L1",
         "gine2": "gine_L2", "gine4": "gine_L4", "cb": "cb_canon", "cb_ecfp2": "cb_canon_ecfp2", "cb_rand": "cb_rand"}
CELL = {"cb": "chemberta|lora|canonical|tta=0|none", "cb_tta": "chemberta|lora|canonical|tta=1|none",
        "cb_rand": "chemberta|lora|randomized|tta=0|none", "cb_rand_tta": "chemberta|lora|randomized|tta=1|none",
        "cb_ecfp2": "chemberta|lora|canonical|tta=0|ecfp2"}
REG = {"sis": "sis", "r1": "sis_R1_fingerprint", "r2": "sis_R2_multiple_bond", "r3": "sis_R3_XH_stretch",
       "cos": "cosine", "f1": "f1_15", "f1_10": "f1_10", "f1_20": "f1_20"}
TAGREG = {"ALL": "sis", "R1": "sis_R1_fingerprint", "R2": "sis_R2_multiple_bond", "R3": "sis_R3_XH_stretch"}


def f3(x):
    return f"{x:.3f}"


def signed(x, nd=3):
    return f"{x:+.{nd}f}".replace("-", "−")


def num(x, nd=3):
    return f"{x:.{nd}f}".replace("-", "−")


SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")


def pfmt(p):
    """p value as plain text with Unicode superscripts (values are inserted without markup)."""
    if p < 1e-100:
        return "< 10" + "-100".translate(SUP)
    e = int(np.floor(np.log10(p)))
    if e >= -2:
        return f"{p:.2f}"
    m = p / 10 ** e
    return f"{m:.1f} × 10" + str(e).translate(SUP)


def expB_values(runs: Path, v: dict, mod="raman", split="scaffold", seed=0):
    root = runs / "expB"
    res = {}
    for alias, tag in B_TAG.items():
        f = root / f"{tag}_{mod}_{split}_s{seed}" / "results.json"
        if f.exists():
            res[alias] = json.load(open(f))
    for alias, r in res.items():
        rows = [(alias, r["test"])]
        if "test_tta" in r:
            rows.append((alias + ("_tta" if alias == "cb" else "_tta"), r["test_tta"]))
        for a, t in rows:
            for k, col in REG.items():
                if col in t:
                    v[f"B:{a}:{k}"] = f3(t[col])
        c = r.get("conformal", {}).get("alpha=0.1")
        if c:
            v[f"B:{alias}:cov"] = f3(c["coverage_sis_bound"])
            v[f"B:{alias}:lb"] = f3(c["sis_lower_bound"])
            v[f"B:{alias}:bandcov"] = f3(c["band_coverage"])
            for g, cv in c["coverage_sis_bound_by_novelty"].items():
                v[f"B:{alias}:cov_g{g}"] = f3(cv)
        c5 = r.get("conformal", {}).get("alpha=0.05")
        if c5:
            v[f"B:{alias}:cov05"] = f3(c5["coverage_sis_bound"])
        for g, (nk, t) in enumerate(sorted(r.get("test_by_novelty", {}).items(), key=lambda kv: float(kv[0].split("<")[1]))):
            v[f"B:{alias}:nov{g}"] = f3(t["sis"])
        if "invariance" in r:
            inv = r["invariance"]
            v[f"B:{alias}:incons"] = f"{inv['mean_sid_to_tta_mean']:.4f}"
            v[f"B:{alias}:sis_randin"] = f3(inv["sis_random_input_mean"])
        if "compute" in r:
            v[f"B:{alias}:wall_min"] = f"{r['compute']['wall_s'] / 60:.0f}"
            v[f"B:{alias}:rss_gb"] = f"{r['compute']['peak_rss_mb'] / 1024:.1f}"
        if "params" in r:
            p = r["params"]
            v[f"B:{alias}:params"] = f"{p['trainable']:,}" if isinstance(p, dict) else f"{p:,}"
        if r.get("history"):
            v[f"B:{alias}:epochs"] = str(len(r["history"]))
            v[f"B:{alias}:val"] = f3(max(h["val_sis"] for h in r["history"]))
    if "knn" in res:
        n = res["knn"]["n"]
        v["B_NTRAIN"], v["B_NVAL"], v["B_NTEST"] = (f"{n[k]:,}" for k in ("train", "val", "test"))
    knn_dir = root / f"knn_{mod}_{split}_s{seed}"
    if (knn_dir / "per_molecule.npz").exists():
        pmk = np.load(knn_dir / "per_molecule.npz")
        g = np.digitize(pmk["novelty"], (0.4, 0.6))
        for i in range(3):
            v[f"B_NNOV{i}"] = f"{int((g == i).sum()):,}"
        data = np.load(res["knn"]["config"]["data"], allow_pickle=True)
        from vibspec import chem, utils
        sc = utils.scaffold_ids(data["smiles"])
        te = pmk["test_idx"]
        cal, ev = chem.split_calibration(np.arange(len(te)), sc[te], 0.5, seed)
        v["B_NCAL"], v["B_NEVAL"] = f"{len(cal):,}", f"{len(ev):,}"
    walls = [r["compute"]["wall_s"] for r in res.values() if "compute" in r]
    if walls:
        v["WALL_B_TOTAL"] = f"{sum(walls) / 3600:.1f}"
        v["N_RUNS_B"] = str(len(walls))
    one = next(iter(res.values()), None)
    if one and "compute" in one:
        v["TORCH_VER"] = one["compute"]["torch"].split("+")[0]
        v["N_THREADS"] = str(one["compute"]["n_threads"])
    # ---------------- paired tests and closure fractions (report.hypothesis_tests)
    allruns = report.collect_expB(runs)
    tests = report.hypothesis_tests(allruns, split, mod, dataset="mol2raman_grid4")
    if "contrasts" not in tests:
        return res, tests
    ref = tests["reference_gnn"]
    ref_alias = "gine" + ref.split("L=")[1].split("|")[0]
    for k in list(v):
        if k.startswith(f"B:{ref_alias}:"):
            v["B:REF:" + k.split(":", 2)[2]] = v[k]
    v["REF_ALIAS"] = ref_alias
    v["REF_GNN"] = ref.replace("gine|L=", "GINE with L = ").replace("|none", "")
    v["REF_GNN_L"] = ref.split("L=")[1].split("|")[0]
    for c, val in (tests.get("gine_val_sis") or {}).items():
        v[f"VAL_GINE_{c.split('L=')[1].split('|')[0]}"] = f3(val)
    for tag, reg in TAGREG.items():
        g = tests["contrasts"][f"gap|{reg}"]
        v[f"GAP_{tag}"] = signed(g["mean_diff"])
        v[f"GAP_{tag}_ABS"] = f3(g["mean_diff"])
        v[f"GAP_{tag}_CI"] = f"{signed(g['ci_lo'])} to {signed(g['ci_hi'])}"
        v[f"GAP_{tag}_P"] = pfmt(g["p_holm"])
        v[f"GAP_{tag}_P_REL"] = pfmt(g["p_holm"]) if pfmt(g["p_holm"]).startswith("<") else "= " + pfmt(g["p_holm"])
        if "rank_biserial" in g:
            v[f"GAP_{tag}_RB"] = num(g["rank_biserial"], 2)
        for fac, alias in (("CINV", "cb_rand_tta"), ("CRAND", "cb_rand"), ("CTTA", "cb_tta"), ("CLOC2", "cb_ecfp2")):
            cell = CELL[alias]
            cl = tests["closure"].get(f"{cell}|{reg}")
            ci = tests.get("closure_ci", {}).get(f"{cell}|{reg}")
            d = tests["contrasts"].get(f"{cell} - base|{reg}")
            if cl is not None:
                v[f"{fac}_{tag}"] = num(cl, 2)
                v[f"{fac}_{tag}_CI"] = f"{num(ci[0], 2)} to {num(ci[1], 2)}"
                v[f"{fac}_{tag}_CI_HI"] = num(ci[1], 2)
                v[f"{fac}_{tag}_PCT"] = f"{100 * cl:.0f}%"
            if d:
                v[f"D_{fac}_{tag}"] = signed(d["mean_diff"])
                v[f"D_{fac}_{tag}_CI"] = f"{signed(d['ci_lo'])} to {signed(d['ci_hi'])}"
                v[f"D_{fac}_{tag}_P"] = pfmt(d["p_holm"])
    return res, tests


def expA_values(runs: Path, v: dict, seed=0):
    out = {}
    for name in ("main", "pe_index", "no_msm"):
        f = runs / "expA" / f"{name}_scaffold_s{seed}" / "results.json"
        if not f.exists():
            continue
        r = json.load(open(f))
        out[name] = r
        ret = r["retrieval"]
        for view in ("both", "ir", "raman"):
            b = ret.get(f"{view}|test_library")
            if b:
                for k in ("R@1", "R@5", "R@10", "MRR", "median_rank"):
                    if k in b["unconstrained"]:
                        key = k.replace("@", "").replace("median_rank", "med").lower()
                        v[f"A:{name}:{view}:{key}"] = f3(b["unconstrained"][k]) if k != "median_rank" else f"{b['unconstrained'][k]:g}"
                if "R@1" in b["formula"]:
                    v[f"A:{name}:{view}:r1form_test"] = f3(b["formula"]["R@1"])
            b2 = ret.get(f"{view}|full_library")
            if b2:
                v[f"A:{name}:{view}:r1full"] = f3(b2["unconstrained"]["R@1"])
                v[f"A:{name}:{view}:r10full"] = f3(b2["unconstrained"]["R@10"])
                v[f"A:{name}:{view}:r1form"] = f3(b2["formula"]["R@1"])
                v[f"A:{name}:{view}:r10form"] = f3(b2["formula"]["R@10"])
        for k, b in r.get("truncation", {}).items():
            view, tname, how = k.split("|")
            v[f"A:{name}:trunc:{view}:{tname}:{how}"] = f3(b["unconstrained"]["R@1"])
            v[f"A:{name}:trunc10:{view}:{tname}:{how}"] = f3(b["unconstrained"]["R@10"])
        for view, cp in r.get("conformal", {}).items():
            for a, rep in cp.items():
                al = a.split("=")[1]
                for meth, s in rep.items():
                    v[f"A:{name}:cp:{view}:{al}:{meth}:cov"] = f3(s["coverage"])
                    v[f"A:{name}:cp:{view}:{al}:{meth}:size"] = f"{s['mean_size']:.1f}"
                    if "median_size" in s:
                        v[f"A:{name}:cp:{view}:{al}:{meth}:med"] = f"{s['median_size']:g}"
                    for g, gs in (s.get("by_group") or {}).items():
                        v[f"A:{name}:cp:{view}:{al}:{meth}:g{g}:cov"] = f3(gs["coverage"])
                        v[f"A:{name}:cp:{view}:{al}:{meth}:g{g}:size"] = f"{gs['mean_size']:.1f}"
                        if "n" in gs:
                            v[f"A_NEVAL_G{g}"] = f"{gs['n']:,}"
                    if "n" in s:
                        v["A_NEVAL"] = f"{s['n']:,}"
        n = r["n"]
        v["A_NTRAIN"], v["A_NVAL"], v["A_NTEST"] = (f"{n[k]:,}" for k in ("train", "val", "test"))
        pm = r.get("params_mol")
        if isinstance(pm, dict):
            v["A_TRAINABLE"] = f"{pm['trainable']:,}"
            v["A_TRAINABLE_PCT"] = f"{pm['trainable_pct']:.2f}"
        if r.get("history"):
            h = r["history"]
            best = max(h, key=lambda x: x["val_R@1"])
            v[f"A:{name}:best_epoch"] = str(best["epoch"] + 1)
            v[f"A:{name}:val_r1"] = f3(best["val_R@1"])
            v[f"A:{name}:tau"] = f"{best['temperature']:.3f}"
        if "compute" in r:
            v[f"A:{name}:wall_h"] = f"{r['compute']['wall_s'] / 3600:.1f}"
            v[f"A:{name}:rss_gb"] = f"{r['compute']['peak_rss_mb'] / 1024:.1f}"
    if out:
        r0 = next(iter(out.values()))
        cfg = r0["config"]
        from vibspec import chem, utils
        data = utils.load_npz(cfg["data"])
        keep = np.sort(np.random.default_rng(0).permutation(len(data["smiles"]))[: int(cfg["max_molecules"])])
        sm = data["smiles"][keep]
        tr, va, te = utils.get_split({"smiles": sm}, cfg.get("split", "scaffold"), seed, cache_dir=cfg.get("split_dir"))
        nov = chem.max_train_similarity(chem.bit_fps(list(sm[te]), "morgan"), chem.bit_fps(list(sm[tr]), "morgan"))
        g = np.digitize(nov, (0.4, 0.6))
        for i in range(3):
            v[f"A_NNOV{i}"] = f"{int((g == i).sum()):,}"
        if "A_NEVAL" in v:
            v["A_NCAL"] = f"{len(te) - int(v['A_NEVAL'].replace(',', '')):,}"
    walls = [r["compute"]["wall_s"] for r in out.values() if "compute" in r]
    if walls:
        v["WALL_A_TOTAL"] = f"{sum(walls) / 3600:.1f}"
        v["N_RUNS_A"] = str(len(walls))
    return out


def data_values(cache: Path, v: dict):
    m = cache / "mol2raman_grid4.npz"
    if m.exists():
        z = np.load(m, allow_pickle=True)
        v["M2R_NSRC"], v["M2R_NDROP"], v["M2R_N"] = f"{int(z['n_source']):,}", f"{int(z['n_dropped']):,}", f"{len(z['smiles']):,}"
        from rdkit import Chem
        v["M2R_MAXHEAVY"] = str(max(Chem.MolFromSmiles(str(s)).GetNumHeavyAtoms() for s in z["smiles"]))
    q = cache / "qm9s_grid4.npz"
    if q.exists():
        z = np.load(q, allow_pickle=True)
        v["QM9S_NREC"] = f"{int(z['n_source']):,}"
        v["QM9S_NDROP"] = f"{int(z['n_dropped']):,}"
        v["QM9S_N"] = f"{len(z['smiles']):,}"


def derived_values(runs: Path, v: dict):
    """Summary numbers used in the prose: calibration-split study, test-set structure,
    chance levels, spreads and ratios."""
    f = runs / "conformal_split_study.json"
    if f.exists():
        st = json.load(open(f))
        for k in ("B", "A"):
            g = st.get(f"{k}_groups")
            if g:
                v[f"{k}_NGROUPS"] = str(g["n_groups"])
                v[f"{k}_TOP3"] = f"{100 * g['top3_share']:.0f}%"
                v[f"{k}_LARGEST"] = ", ".join(f"{x:,}" for x in g["largest"])
        for view in ("both", "ir", "raman"):
            for name in ("main", "pe_index"):
                s_ = st.get("A", {}).get(name, {}).get(view)
                if not s_:
                    continue
                pre = f"SPLIT_A_{view}" if name == "main" else f"SPLIT_A_{name}_{view}"
                for kind, tag in (("group", "group"), ("molecule", "mol")):
                    v[f"{pre}_{tag}_mean"] = f"{s_[kind]['mean']:.3f}"
                    v[f"{pre}_{tag}_q05"] = f"{s_[kind]['q05']:.3f}"
                    v[f"{pre}_{tag}_q95"] = f"{s_[kind]['q95']:.3f}"
                    v[f"{pre}_{tag}_frac"] = f"{100 * s_[kind]['frac_below_nominal']:.0f}%"
        for name, x in st.get("B", {}).items():
            for kind in ("group", "molecule"):
                v[f"SPL:B:{name}:{kind}"] = f"{x[kind]['mean']:.3f} ({x[kind]['q05']:.3f}–{x[kind]['q95']:.3f})"
            v[f"SPL:B:{name}:groupfrac"] = f"{100 * x['group']['frac_below_nominal']:.0f}%"
        for name, views in st.get("A", {}).items():
            for view, x in views.items():
                for kind in ("group", "molecule"):
                    v[f"SPL:A:{name}:{view}:{kind}"] = f"{x[kind]['mean']:.3f} ({x[kind]['q05']:.3f}–{x[kind]['q95']:.3f})"
                v[f"SPL:A:{name}:{view}:groupfrac"] = f"{100 * x['group']['frac_below_nominal']:.0f}%"
        bm = [x for x in st.get("B", {}).values()]
        if bm:
            gm = [x["group"]["mean"] for x in bm]
            mm = [x["molecule"]["mean"] for x in bm]
            rng_ = lambda xs: (f"mean {min(xs):.3f} for every model" if f"{min(xs):.3f}" == f"{max(xs):.3f}"
                               else f"means {min(xs):.3f}–{max(xs):.3f} across models")
            v["SPLIT_B_group_range"] = rng_(gm)
            v["SPLIT_B_mol_range"] = rng_(mm)
            s0 = [x["group"]["seed0"] for x in bm]
            v["B_COV_MIN"], v["B_COV_MAX"] = f"{min(s0):.3f}", f"{max(s0):.3f}"
    if "A_NTEST" in v:
        n = int(v["A_NTEST"].replace(",", ""))
        v["CHANCE_R1"], v["CHANCE_R10"] = f"{1 / n:.4f}", f"{10 / n:.3f}"
    if "INC_MEAN_cb" in v and "INC_MEAN_cb_rand" in v:
        v["INC_RATIO"] = f"{float(v['INC_MEAN_cb']) / float(v['INC_MEAN_cb_rand']):.0f}"
    r1 = [float(v[f"B:{a}:r1"]) for a in ("ecfp1", "ecfp2", "ecfp3", "gine1", "gine2", "gine4", "cb", "cb_rand", "cb_ecfp2")
          if f"B:{a}:r1" in v]
    if r1:
        v["R1_SPREAD"] = f"{max(r1) - min(r1):.3f}"


def build(runs: Path, cache: Path, extra: str | None = None):
    """Seed-0 (CPU) values of the paper's design, as in the first version of the manuscript."""
    runs, cache = Path(runs), Path(cache)
    v = {"A_NSUB": f"{json.load(open(next(runs.glob('expA/main_*/results.json'))))['config']['max_molecules']:,}"}
    stick = runs / "stick_check" / "knn_unbroadened_raman_scaffold_s0" / "results.json"
    if not stick.exists():            # flattened layout of the code archive
        stick = runs / "stick_check" / "results.json"
    if stick.exists():
        v["M2R_STICK_KNN"] = f3(json.load(open(stick))["test"]["sis"])
    data_values(cache, v)
    resB, tests = expB_values(runs, v)
    expA_values(runs, v)
    if extra and Path(extra).exists():
        v.update(json.load(open(extra)))
    pc = runs / "qm9s_pairing_check.json"
    if pc.exists():
        for name, c in json.load(open(pc)).items():
            v[f"PAIR:{name}:nwith"], v[f"PAIR:{name}:nwithout"] = f"{c['n_with']:,}", f"{c['n_without']:,}"
            v[f"PAIR:{name}:with"] = f"{100 * c['frac_with_band_gt5pct']:.1f}"
            v[f"PAIR:{name}:without"] = f"{100 * c['frac_without_band_gt5pct']:.1f}"
    derived_values(runs, v)
    if "WALL_A_TOTAL" in v and "WALL_B_TOTAL" in v:
        v["WALL_TOTAL"] = f"{float(v['WALL_A_TOTAL']) + float(v['WALL_B_TOTAL']):.1f}"
    if extra and Path(extra).exists():
        v.update(json.load(open(extra)))
    return v, tests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--extra", default=None, help="json of values computed in the figure cells")
    ap.add_argument("--out", default="results/values.json")
    a = ap.parse_args()
    v, tests = build(a.runs, a.cache, a.extra)
    json.dump(v, open(a.out, "w"), indent=1, ensure_ascii=False)
    json.dump(tests, open(Path(a.out).with_name("tests_expB.json"), "w"), indent=1, default=float)
    print(f"wrote {len(v)} values to {a.out}")


if __name__ == "__main__":
    main()
