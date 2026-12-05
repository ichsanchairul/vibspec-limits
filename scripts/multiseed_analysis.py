"""Pool the scaffold-split seeds of the paper's design and summarise the GPU arms.

Seed 0 of the paper ran on two CPU cores (results/expB, results/expA); seeds 1 and 2 and
two extension arms ran on a Colab T4 GPU with the same configurations (results/colab).
Each seed draws its own Bemis-Murcko scaffold split, so contrasts are computed within a
seed and pooled over seeds (report.hypothesis_tests_stratified, stats.stratified_paired).

    PYTHONPATH=src python scripts/multiseed_analysis.py --results results --out results/multiseed.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats as sst

from vibspec import report, stats

B_ALIAS = {"knn": "knn", "ecfp1": "ecfp_mlp|ecfp1", "ecfp2": "ecfp_mlp|ecfp2", "ecfp3": "ecfp_mlp|ecfp3",
           "gine1": "gine|L=1|none", "gine2": "gine|L=2|none", "gine3": "gine|L=3|none", "gine4": "gine|L=4|none",
           "gine6": "gine|L=6|none", "cb": "chemberta|lora|canonical|tta=0|none", "cb_tta": "chemberta|lora|canonical|tta=1|none",
           "cb_rand": "chemberta|lora|randomized|tta=0|none", "cb_rand_tta": "chemberta|lora|randomized|tta=1|none",
           "cb_ecfp1": "chemberta|lora|canonical|tta=0|ecfp1", "cb_ecfp2": "chemberta|lora|canonical|tta=0|ecfp2",
           "cb_ecfp3": "chemberta|lora|canonical|tta=0|ecfp3", "cb_rdkit": "chemberta|lora|canonical|tta=0|rdkit"}
METRICS = ["sis", "sis_R1_fingerprint", "sis_R2_multiple_bond", "sis_R3_XH_stretch", "cosine", "f1_10", "f1_15", "f1_20"]
DIRS = {"knn": "knn", "ecfp1": "ecfp1", "ecfp2": "ecfp2", "ecfp3": "ecfp3", "gine1": "gine_L1", "gine2": "gine_L2",
        "gine3": "gine_L3", "gine4": "gine_L4", "gine6": "gine_L6", "cb": "cb_canon", "cb_rand": "cb_rand",
        "cb_ecfp1": "cb_canon_ecfp1", "cb_ecfp2": "cb_canon_ecfp2", "cb_ecfp3": "cb_canon_ecfp3", "cb_rdkit": "cb_canon_rdkit"}


def ms(xs):
    xs = [float(x) for x in xs]
    return {"per_seed": xs, "mean": float(np.mean(xs)), "sd": float(np.std(xs, ddof=1)) if len(xs) > 1 else None}


def clean(t):
    if isinstance(t, dict):
        return {k: clean(v) for k, v in t.items() if not k.startswith("_")}
    if isinstance(t, (list, tuple)):
        return [clean(x) for x in t]
    if isinstance(t, (np.floating, np.integer)):
        return t.item()
    return t


def merge(*runs):
    out = defaultdict(dict)
    for r in runs:
        for k, v in r.items():
            out[k].update(v)
    return out


def model_table(runs, mod, dataset, seeds):
    tag = f"|data={dataset}" if dataset else ""
    cells = {c[: len(c) - len(tag)] if tag else c: s for (sp, md, c), s in runs.items()
             if sp == "scaffold" and md == mod and (c.endswith(tag) if tag else "|data=" not in c)}
    tab = {}
    for alias, cell in B_ALIAS.items():
        if cell not in cells or not all(s in cells[cell] for s in seeds):
            continue
        rs = [cells[cell][s][0] for s in seeds]
        row = {m: ms([r["test"][m] for r in rs]) for m in METRICS if m in rs[0]["test"]}
        if all("conformal" in r for r in rs):
            c = [r["conformal"]["alpha=0.1"] for r in rs]
            row["cp_cov"] = ms([x["coverage_sis_bound"] for x in c])
            row["cp_lb"] = ms([x["sis_lower_bound"] for x in c])
            row["cp_band"] = ms([x["band_coverage"] for x in c])
            row["cp_cov05"] = ms([r["conformal"]["alpha=0.05"]["coverage_sis_bound"] for r in rs])
            gs_ = sorted(c[0]["coverage_sis_bound_by_novelty"])
            row["cp_cov_by_nov"] = {g: ms([x["coverage_sis_bound_by_novelty"][g] for x in c]) for g in gs_}
        nov = [sorted(r.get("test_by_novelty", {}).items(), key=lambda kv: float(kv[0].split("<")[1])) for r in rs]
        if nov[0]:
            row["sis_by_nov"] = [ms([n[g][1]["sis"] for n in nov]) for g in range(len(nov[0]))]
        if all(r.get("history") for r in rs):
            row["epochs"] = [len(r["history"]) for r in rs]
            row["val_sis_best"] = ms([max(h["val_sis"] for h in r["history"]) for r in rs])
        if all("compute" in r for r in rs):
            row["wall_min"] = [r["compute"]["wall_s"] / 60 for r in rs]
            row["device"] = [r["compute"]["device"] for r in rs]
            row["torch"] = [r["compute"].get("torch", "") for r in rs]
        if all("invariance" in r for r in rs):
            row["incons_mean"] = ms([r["invariance"]["mean_sid_to_tta_mean"] for r in rs])
            row["sis_random_input"] = ms([r["invariance"]["sis_random_input_mean"] for r in rs])
        row["n_test"] = [r["n"]["test"] for r in rs]
        row["n_train"] = [r["n"]["train"] for r in rs]
        row["n_val"] = [r["n"]["val"] for r in rs]
        if "novelty" in cells[cell][seeds[0]][1]:
            row["nov_counts"] = [np.bincount(np.digitize(cells[cell][s][1]["novelty"], (0.4, 0.6)), minlength=3).tolist() for s in seeds]
        if all("params" in r for r in rs):
            p_ = rs[0]["params"]
            row["params"] = p_["trainable"] if isinstance(p_, dict) else p_
        if all("compute" in r for r in rs):
            row["rss_gb"] = [r["compute"]["peak_rss_mb"] / 1024 for r in rs]
        tab[alias] = row
    return tab


def inconsistency(dirs_by_seed: dict):
    """Per-molecule SMILES inconsistency of canonically and randomly trained ChemBERTa, its
    rank correlation with prediction error (1 - SIS) per seed, and pooled summaries."""
    out = {"cb": [], "cb_rand": [], "rho": [], "rho_p": []}
    for s, root in sorted(dirs_by_seed.items()):
        for a in ("cb", "cb_rand"):
            d = root / f"{DIRS[a]}_raman_scaffold_s{s}"
            out[a].append(np.load(d / "per_mol_inconsistency.npy"))
        d = root / f"cb_canon_raman_scaffold_s{s}"
        sis = np.load(d / "per_molecule.npz")["sis"]
        rho, p = sst.spearmanr(out["cb"][-1], 1 - sis)
        out["rho"].append(float(rho))
        out["rho_p"].append(float(p))
    res = {}
    for a in ("cb", "cb_rand"):
        x = np.concatenate(out[a])
        res[a] = {"mean_per_seed": [float(v.mean()) for v in out[a]], "median_per_seed": [float(np.median(v)) for v in out[a]],
                  "mean_pooled": float(np.mean([v.mean() for v in out[a]])), "median_pooled": float(np.median(x))}
    res["ratio_per_seed"] = [float(c.mean() / r.mean()) for c, r in zip(out["cb"], out["cb_rand"])]
    res["ratio_pooled"] = res["cb"]["mean_pooled"] / res["cb_rand"]["mean_pooled"]
    res["rho"] = ms(out["rho"])
    res["rho_p_max"] = max(out["rho_p"])
    return res


def expA(dirs: dict):
    """dirs: {(name, seed): run folder}. Per-seed summaries and pooled paired contrasts of the
    physical against the index wavenumber code."""
    R = {k: json.load(open(d / "results.json")) for k, d in dirs.items()}
    K = {k: dict(np.load(d / "per_query_ranks.npz")) for k, d in dirs.items()}
    seeds = sorted({s for _, s in dirs})
    out = {"seeds": seeds, "models": {}, "paired": {}}
    for name in sorted({n for n, _ in dirs}):
        rs = [R[(name, s)] for s in seeds]
        m = {}
        for view in ("both", "ir", "raman"):
            for k in ("R@1", "R@5", "R@10", "MRR", "median_rank"):
                m[f"{view}|{k}"] = ms([r["retrieval"][f"{view}|test_library"]["unconstrained"][k] for r in rs])
            if all(f"{view}|full_library" in r["retrieval"] for r in rs):
                for k in ("R@1", "R@10"):
                    m[f"{view}|form|{k}"] = ms([r["retrieval"][f"{view}|full_library"]["formula"][k] for r in rs])
                    m[f"{view}|full|{k}"] = ms([r["retrieval"][f"{view}|full_library"]["unconstrained"][k] for r in rs])
        for tk in rs[0].get("truncation", {}):
            for k in ("R@1", "R@10"):
                m[f"trunc|{tk}|{k}"] = ms([r["truncation"][tk]["unconstrained"][k] for r in rs])
        for view in ("both", "ir", "raman"):
            for a in ("alpha=0.1", "alpha=0.05"):
                for meth in rs[0]["conformal"][view][a]:
                    blk = [r["conformal"][view][a][meth] for r in rs]
                    m[f"cp|{view}|{a}|{meth}|cov"] = ms([b["coverage"] for b in blk])
                    m[f"cp|{view}|{a}|{meth}|size"] = ms([b["mean_size"] for b in blk])
                    for g in blk[0].get("by_group", {}):
                        m[f"cp|{view}|{a}|{meth}|g{g}|cov"] = ms([b["by_group"][g]["coverage"] for b in blk])
                        m[f"cp|{view}|{a}|{meth}|g{g}|size"] = ms([b["by_group"][g]["mean_size"] for b in blk])
                        m[f"cp|{view}|{a}|{meth}|g{g}|n"] = [b["by_group"][g]["n"] for b in blk]
                    m[f"cp|{view}|{a}|{meth}|n"] = [b["n"] for b in blk]
        if all(r.get("history") for r in rs):
            m["val_r1_best"] = ms([max(h["val_R@1"] for h in r["history"]) for r in rs])
            m["epochs"] = [len(r["history"]) for r in rs]
        m["n"] = [r["n"] for r in rs]
        m["wall_h"] = [r["compute"]["wall_s"] / 3600 for r in rs]
        m["device"] = [r["compute"]["device"] for r in rs]
        out["models"][name] = m
    if all(("main", s) in K and ("pe_index", s) in K for s in seeds):
        for view in ("both", "ir", "raman"):
            rm = [K[("main", s)][f"{view}_test"].astype(float) for s in seeds]
            ri = [K[("pe_index", s)][f"{view}_test"].astype(float) for s in seeds]
            for s in seeds:
                assert np.array_equal(K[("main", s)]["test_idx"], K[("pe_index", s)]["test_idx"])
            idx = stats.boot_indices([len(x) for x in rm])
            for met, f in (("rr", lambda r: 1.0 / r), ("hit1", lambda r: (r <= 1).astype(float)),
                           ("hit10", lambda r: (r <= 10).astype(float))):
                out["paired"][f"{view}|{met}"] = clean(stats.stratified_paired([f(a) - f(b) for a, b in zip(rm, ri)], idx))
            out["paired"][f"{view}|recall_curve"] = {
                name: [[float((K[(name, s)][f"{view}_test"] <= k).mean()) for k in range(1, 51)] for s in seeds]
                for name in ("main", "pe_index")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/multiseed.json")
    a = ap.parse_args()
    root = Path(a.results)
    col = root / "colab"
    out = {}
    # ---- representation map, Mol2Raman, seeds 0-2 (seed 0 CPU, seeds 1-2 GPU)
    m2r = merge(report.collect_expB(root, "expB"), report.collect_expB(col, "expB_m2r"))
    seeds = [0, 1, 2]
    T = report.hypothesis_tests_stratified(m2r, "scaffold", "raman", dataset="mol2raman_grid4", seeds=seeds)
    out["B"] = {"seeds": seeds, "tests": clean(T), "table": model_table(m2r, "raman", "mol2raman_grid4", seeds),
                "inconsistency": inconsistency({0: root / "expB", 1: col / "expB_m2r", 2: col / "expB_m2r"})}
    # ---- hardware check: the seed-0 baseline (ChemBERTa, canonical SMILES) retrained on the GPU,
    # same split and configuration as the CPU run of the paper; per-molecule paired differences
    hw = col / "expB_m2r_hwcheck" / "cb_canon_raman_scaffold_s0"
    if (hw / "per_molecule.npz").exists():
        cpu = np.load(root / "expB" / "cb_canon_raman_scaffold_s0" / "per_molecule.npz")
        gpu = np.load(hw / "per_molecule.npz")
        assert np.array_equal(cpu["test_idx"], gpu["test_idx"])
        rc = json.load(open(root / "expB" / "cb_canon_raman_scaffold_s0" / "results.json"))
        rg = json.load(open(hw / "results.json"))
        out["HW"] = {"n": int(len(cpu["test_idx"])), "cpu": {m: rc["test"][m] for m in METRICS},
                     "gpu": {m: rg["test"][m] for m in METRICS},
                     "cpu_compute": rc.get("compute"), "gpu_compute": rg.get("compute"),
                     "paired": {m: clean({k: v for k, v in stats.stratified_paired(
                         [np.asarray(gpu[m], float) - np.asarray(cpu[m], float)]).items() if k != "_boot"})
                         for m in ["sis", "sis_R1_fingerprint", "sis_R2_multiple_bond", "sis_R3_XH_stretch"]}}
        # the seed-0 cells ChemBERTa + ECFP radius 1 and 3 were run on the GPU only: their closure
        # with the seed-0 baseline replaced by its GPU retraining (all-GPU contrast at seed 0)
        alt = {k: dict(v) for k, v in m2r.items()}
        for k, v in report.collect_expB(col, "expB_m2r_hwcheck").items():
            alt[k][0] = v[0]
        Tg = report.hypothesis_tests_stratified(alt, "scaffold", "raman", dataset="mol2raman_grid4", seeds=seeds)
        keep = [f"chemberta|lora|canonical|tta=0|ecfp{r}|{m}" for r in (1, 3) for m in METRICS[:4]]
        out["HW"]["closure_gpu_baseline"] = {k: {"closure": Tg["closure"][k], "ci": Tg["closure_ci"][k],
                                                 "per_seed": Tg["closure_per_seed"][k]} for k in keep}
    # ---- QM9S replication arm (GPU, one seed, Raman and IR)
    q = report.collect_expB(col, "expB")
    out["Q"] = {}
    for mod in ("raman", "ir"):
        Tq = report.hypothesis_tests_stratified(q, "scaffold", mod, dataset="", seeds=[0])
        out["Q"][mod] = {"tests": clean(Tq), "table": model_table(q, mod, "", [0])}
    # ---- contrastive alignment, paper configuration, seeds 0-2
    dirs = {(n, 0): root / "expA" / f"{n}_scaffold_s0" for n in ("main", "pe_index")}
    dirs.update({(n, s): col / "expA_paper" / f"{n}_scaffold_s{s}" for n in ("main", "pe_index") for s in (1, 2)})
    out["A"] = expA(dirs)
    # ---- full-scale alignment (protocol configuration; physical code only, evaluated on the test library)
    out["AF"] = expA({("main", 0): col / "expA" / "main_scaffold_s0"})
    rf = json.load(open(col / "expA" / "main_scaffold_s0" / "results.json"))
    out["AF"]["config"] = {k: rf["config"][k] for k in ("model", "tokens", "train", "max_molecules")}
    out["AF"]["resumed"] = rf.get("resumed_from_saved_state")
    # this run was evaluated from its saved weights after the first evaluation ran out of host
    # memory, so its training history is read from the Colab log (first 30-epoch block)
    # (the block of epoch lines that ends where that run was killed; earlier blocks are
    # interrupted attempts, the later one an aborted retraining before the resume)
    blocks, cur = [], []
    for line in open(col / "log_A_s0.txt"):
        if line.startswith("{'epoch'"):
            h = eval(line, {"__builtins__": {}})
            if h["epoch"] == 0:
                cur = []
                blocks.append(cur)
            cur.append(h)
        elif "Killed" in line and "name=main" in line:
            out["AF"]["history_from_log"] = cur
            break
    json.dump(clean(out), open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
