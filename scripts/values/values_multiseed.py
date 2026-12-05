"""All reported values: seed 0 (CPU) as before, overlaid with the three-seed pooled results
and the GPU arms (results/multiseed.json from scripts/multiseed_analysis.py).

Key conventions
  B:<model>:<metric>, A:<encoder>:<...>   pooled over seeds 0-2, "mean ± SD" (table cells)
  Bm:..., Am:...                           pooled mean only (prose)
  B0:..., A0:..., S0:<key>                 seed 0 alone (CPU run; figures that need it)
  GAP_*, C*_*, D_*, PE_D_*                 contrasts pooled over seeds (stratified)
  Q:<mod>:..., QGAP_*, QC*_*               QM9S replication arm (GPU, seed 0)
  AF:...                                   full-scale alignment run (GPU, seed 0)

    PYTHONPATH=src python scripts/values/values_multiseed.py --results results \
        --cache <dir with mol2raman_grid4.npz, qm9s_grid4.npz> --out results/values.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import values_cpu as vc  # noqa: E402

f3, signed, num, pfmt = vc.f3, vc.signed, vc.num, vc.pfmt
TAGREG = vc.TAGREG
MET = {"sis": "sis", "r1": "sis_R1_fingerprint", "r2": "sis_R2_multiple_bond", "r3": "sis_R3_XH_stretch",
       "cos": "cosine", "f1": "f1_15", "f1_10": "f1_10", "f1_20": "f1_20"}
CELLS = {"CINV": "chemberta|lora|randomized|tta=1|none", "CRAND": "chemberta|lora|randomized|tta=0|none",
         "CTTA": "chemberta|lora|canonical|tta=1|none", "CLOC1": "chemberta|lora|canonical|tta=0|ecfp1",
         "CLOC2": "chemberta|lora|canonical|tta=0|ecfp2", "CLOC3": "chemberta|lora|canonical|tta=0|ecfp3",
         "CRDKIT": "chemberta|lora|canonical|tta=0|rdkit"}


def pm(x, nd=3):
    """'mean ± SD' (SD over seeds); a single seed gives the value alone."""
    if x.get("sd") is None:
        return f"{x['mean']:.{nd}f}"
    return f"{x['mean']:.{nd}f} ± {x['sd']:.{nd}f}"


def seeds_list(xs, nd=2, f=None):
    f = f or (lambda x: num(x, nd))
    xs = [f(x) for x in xs]
    return ", ".join(xs[:-1]) + " and " + xs[-1] if len(xs) > 1 else xs[0]


def contrasts(T: dict, v: dict, pre: str = "", cells=CELLS, regs=TAGREG):
    for tag, reg in regs.items():
        g = T["contrasts"][f"gap|{reg}"]
        v[f"{pre}GAP_{tag}"] = signed(g["mean_diff"])
        v[f"{pre}GAP_{tag}_ABS"] = f3(g["mean_diff"])
        v[f"{pre}GAP_{tag}_CI"] = f"{signed(g['ci_lo'])} to {signed(g['ci_hi'])}"
        v[f"{pre}GAP_{tag}_P"] = pfmt(g["p_holm"])
        v[f"{pre}GAP_{tag}_P_REL"] = pfmt(g["p_holm"]) if pfmt(g["p_holm"]).startswith("<") else "= " + pfmt(g["p_holm"])
        v[f"{pre}GAP_{tag}_RB"] = num(g["rank_biserial"], 2)
        if len(g["per_stratum"]) > 1:
            v[f"{pre}GAP_{tag}_SEEDS"] = seeds_list(g["per_stratum"], 3, signed)
            v[f"{pre}SESOI_{tag}"] = f3(T["sesoi"][reg])
            v[f"{pre}GAP_{tag}_SD"] = f3(g["sd_strata"])
        for fac, cell in cells.items():
            cl = T["closure"].get(f"{cell}|{reg}")
            ci = T["closure_ci"].get(f"{cell}|{reg}")
            d = T["contrasts"].get(f"{cell} - base|{reg}")
            if cl is not None:
                v[f"{pre}{fac}_{tag}"] = num(cl, 2)
                v[f"{pre}{fac}_{tag}_CI"] = f"{num(ci[0], 2)} to {num(ci[1], 2)}"
                v[f"{pre}{fac}_{tag}_CI_LO"] = num(ci[0], 2)
                v[f"{pre}{fac}_{tag}_CI_HI"] = num(ci[1], 2)
                v[f"{pre}{fac}_{tag}_PCT"] = f"{100 * cl:.0f}%"
                ps = T.get("closure_per_seed", {}).get(f"{cell}|{reg}")
                if ps and len(ps) > 1:
                    v[f"{pre}{fac}_{tag}_SEEDS"] = seeds_list(ps, 2)
            if d:
                v[f"{pre}D_{fac}_{tag}"] = signed(d["mean_diff"])
                v[f"{pre}D_{fac}_{tag}_CI"] = f"{signed(d['ci_lo'])} to {signed(d['ci_hi'])}"
                v[f"{pre}D_{fac}_{tag}_P"] = pfmt(d["p_holm"])


def model_rows(tab: dict, v: dict, pre: str, mean_pre: str | None = None):
    for alias, row in tab.items():
        for k, col in MET.items():
            if col in row:
                v[f"{pre}:{alias}:{k}"] = pm(row[col])
                if mean_pre:
                    v[f"{mean_pre}:{alias}:{k}"] = f3(row[col]["mean"])
        if "val_sis_best" in row:
            v[f"{pre}:{alias}:val"] = pm(row["val_sis_best"])
            v[f"{pre}:{alias}:epochs"] = "/".join(str(e) for e in row["epochs"])
        for k, src in (("cov", "cp_cov"), ("cov05", "cp_cov05"), ("lb", "cp_lb"), ("bandcov", "cp_band")):
            if src in row:
                v[f"{pre}:{alias}:{k}"] = pm(row[src])
                if mean_pre:
                    v[f"{mean_pre}:{alias}:{k}"] = f3(row[src]["mean"])
        for g, x in (row.get("cp_cov_by_nov") or {}).items():
            v[f"{pre}:{alias}:cov_g{g}"] = pm(x)
        for g, x in enumerate(row.get("sis_by_nov") or []):
            v[f"{pre}:{alias}:nov{g}"] = pm(x)
        if "sis_random_input" in row:
            v[f"{pre}:{alias}:sis_randin"] = pm(row["sis_random_input"])
            if mean_pre:
                v[f"{mean_pre}:{alias}:sis_randin"] = f3(row["sis_random_input"]["mean"])
        if "wall_min" in row:
            v[f"{pre}:{alias}:wall_min_seeds"] = " / ".join(f"{w:.0f}" for w in row["wall_min"])
            v[f"{pre}:{alias}:rss_gb_max"] = f"{max(row['rss_gb']):.1f}"
        if "params" in row:
            v[f"{pre}:{alias}:params"] = f"{row['params']:,}"


def expA_rows(mod: dict, v: dict, name: str, pre="A", mean_pre="Am"):
    for view in ("both", "ir", "raman"):
        for k, key in (("R@1", "r1"), ("R@5", "r5"), ("R@10", "r10"), ("MRR", "mrr"), ("median_rank", "med")):
            x = mod.get(f"{view}|{k}")
            if x:
                nd = 0 if key == "med" else 3
                v[f"{pre}:{name}:{view}:{key}"] = pm(x, nd) if key != "med" else (f"{x['mean']:.0f} ± {x['sd']:.0f}" if x["sd"] is not None else f"{x['mean']:g}")
                v[f"{mean_pre}:{name}:{view}:{key}"] = f3(x["mean"]) if key != "med" else f"{x['mean']:.0f}"
        for k, key in (("form|R@1", "r1form"), ("form|R@10", "r10form"), ("full|R@1", "r1full"), ("full|R@10", "r10full")):
            x = mod.get(f"{view}|{k}")
            if x:
                v[f"{pre}:{name}:{view}:{key}"] = pm(x)
                v[f"{mean_pre}:{name}:{view}:{key}"] = f3(x["mean"])
    for k, x in mod.items():
        if k.startswith("trunc|"):
            _, view, t, how, met = k.split("|")
            key = "trunc" if met == "R@1" else "trunc10"
            v[f"{pre}:{name}:{key}:{view}:{t}:{how}"] = pm(x)
            v[f"{mean_pre}:{name}:{key}:{view}:{t}:{how}"] = f3(x["mean"])
        if k.startswith("cp|") and isinstance(x, dict) and "mean" in x:
            parts = k.split("|")
            view, a, meth = parts[1], parts[2].split("=")[1], parts[3]
            if len(parts) == 5:
                stat = parts[4]
                v[f"{pre}:{name}:cp:{view}:{a}:{meth}:{stat}"] = pm(x, 3 if stat == "cov" else 1)
                v[f"{mean_pre}:{name}:cp:{view}:{a}:{meth}:{stat}"] = f3(x["mean"]) if stat == "cov" else f"{x['mean']:.1f}"
                if stat == "cov" and len(x["per_seed"]) > 1:
                    v[f"{pre}:{name}:cp:{view}:{a}:{meth}:cov_seeds"] = seeds_list(x["per_seed"], 3)
                    v[f"{pre}:{name}:cp:{view}:{a}:{meth}:cov_min"] = f3(min(x["per_seed"]))
                    v[f"{pre}:{name}:cp:{view}:{a}:{meth}:cov_max"] = f3(max(x["per_seed"]))
            else:
                g, stat = parts[4], parts[5]
                v[f"{pre}:{name}:cp:{view}:{a}:{meth}:{g}:{stat}"] = pm(x, 3 if stat == "cov" else 1)
    if "val_r1_best" in mod:
        v[f"{pre}:{name}:val_r1"] = pm(mod["val_r1_best"])
        v[f"{mean_pre}:{name}:val_r1"] = f3(mod["val_r1_best"]["mean"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default="results/values.json")
    a = ap.parse_args()
    R = Path(a.results)
    v, tests0 = vc.build(R, Path(a.cache), str(R / "extra_values.json"))
    # ---- keep seed-0 values under their own prefixes
    for k in list(v):
        if k.startswith("B:"):
            v["B0:" + k[2:]] = v[k]
        elif k.startswith("A:"):
            v["A0:" + k[2:]] = v[k]
        elif k.startswith(("GAP_", "CINV_", "CRAND_", "CTTA_", "CLOC2_", "D_", "PE_D_", "INC_", "RHO_")):
            v["S0:" + k] = v[k]
    M = json.load(open(R / "multiseed.json"))
    # ---- representation map, three seeds
    B = M["B"]
    v["N_SEEDS"] = str(len(B["seeds"]))
    model_rows(B["table"], v, "B", "Bm")
    T = B["tests"]
    ref = T["reference_gnn"]
    ref_alias = "gine" + ref.split("L=")[1].split("|")[0]
    v["REF_ALIAS"], v["REF_GNN_L"] = ref_alias, ref.split("L=")[1].split("|")[0]
    v["REF_GNN"] = f"GINE with L = {v['REF_GNN_L']}"
    for c, val in T["gine_val_sis"].items():
        v[f"VAL_GINE_{c.split('L=')[1].split('|')[0]}"] = f3(val)
    for k in [k for k in v if k.startswith(f"B:{ref_alias}:") or k.startswith(f"Bm:{ref_alias}:")]:
        pre, _, rest = k.split(":", 2)
        v[f"{pre}:REF:{rest}"] = v[k]
    contrasts(T, v)
    # ---- hardware check (seed-0 baseline retrained on the GPU) and the all-GPU seed-0 closures
    HW = M.get("HW")
    if HW:
        for tag, reg in TAGREG.items():
            d = HW["paired"][reg]
            v[f"HW_D_{tag}"] = signed(d["mean_diff"], 4)
            v[f"HW_D_{tag}_CI"] = f"{signed(d['ci_lo'], 4)} to {signed(d['ci_hi'], 4)}"
        v["HW_CPU_SIS"], v["HW_GPU_SIS"] = f3(HW["cpu"]["sis"]), f3(HW["gpu"]["sis"])
        v["HW_GAP_PCT"] = f"{100 * abs(HW['paired']['sis']['mean_diff']) / T['contrasts']['gap|sis']['mean_diff']:.0f}%"
        v["HW_WALL_GPU_MIN"] = f"{HW['gpu_compute']['wall_s'] / 60:.0f}"
        v["HW_WALL_CPU_MIN"] = f"{HW['cpu_compute']['wall_s'] / 60:.0f}"
        rtag = {reg: tag for tag, reg in TAGREG.items()}
        for k, x in HW["closure_gpu_baseline"].items():
            r, reg = k.split("|ecfp")[1][0], k.rsplit("|", 1)[1]
            v[f"CLOC{r}_{rtag[reg]}_GPU0"] = num(x["closure"], 2)
            v[f"CLOC{r}_{rtag[reg]}_GPU0_CI"] = f"{num(x['ci'][0], 2)} to {num(x['ci'][1], 2)}"
    # ---- local environments of the test sets never seen in training, by ECFP radius
    ue = R / "unseen_environments.json"
    if ue.exists():
        U = json.load(open(ue))
        for ds, pre in (("mol2raman", "M2R"), ("qm9s", "QM9S")):
            for r in (1, 2, 3):
                xs = [x for k, x in U[ds].items() if k.endswith(f"|{r}")]
                env = float(np.mean([x["mean_unseen_env_frac"] for x in xs]))
                mol = float(np.mean([x["mol_with_unseen_env"] for x in xs]))
                v[f"UNSEEN_{pre}_R{r}_ENV"] = f"{100 * env:.1f}%" if env >= 0.001 else f"{100 * env:.2f}%"
                v[f"UNSEEN_{pre}_R{r}_MOL"] = f"{100 * mol:.0f}%" if mol >= 0.01 else f"{100 * mol:.1f}%"
                v[f"NENV_{pre}_R{r}"] = f"{np.mean([x['n_env_train'] for x in xs]):,.0f}"
    t0 = B["table"]["knn"]
    v["B_NTEST"], v["B_NTRAIN"], v["B_NVAL"] = (f"{t0[k][0]:,}" for k in ("n_test", "n_train", "n_val"))
    for s, c in enumerate(t0["nov_counts"]):
        for i in range(3):
            v[f"B_NNOV_S{s}_{i}"] = f"{c[i]:,}"
    inc = B["inconsistency"]
    v["INC_MEAN_cb"], v["INC_MEAN_cb_rand"] = f3(inc["cb"]["mean_pooled"]), f3(inc["cb_rand"]["mean_pooled"])
    v["INC_MED_cb"], v["INC_MED_cb_rand"] = f3(inc["cb"]["median_pooled"]), f3(inc["cb_rand"]["median_pooled"])
    v["INC_RATIO"] = f"{inc['ratio_pooled']:.0f}"
    v["INC_RATIO_SEEDS"] = seeds_list(inc["ratio_per_seed"], 1)
    v["RHO_INV"] = f"{inc['rho']['mean']:.2f}"
    v["RHO_INV_RANGE"] = f"{min(inc['rho']['per_seed']):.2f}–{max(inc['rho']['per_seed']):.2f}"
    v["RHO_INV_P"] = pfmt(inc["rho_p_max"])
    r1 = [B["table"][x]["sis_R1_fingerprint"]["mean"] for x in ("ecfp1", "ecfp2", "ecfp3", "gine1", "gine2", "gine4", "cb", "cb_rand", "cb_ecfp1", "cb_ecfp2", "cb_ecfp3")]
    v["R1_SPREAD"] = f3(max(r1) - min(r1))
    covs = [B["table"][x]["cp_cov"]["mean"] for x in B["table"] if "cp_cov" in B["table"][x]]
    v["B_COV_MIN"], v["B_COV_MAX"] = f3(min(covs)), f3(max(covs))
    allc = [c for x in B["table"].values() if "cp_cov" in x for c in x["cp_cov"]["per_seed"]]
    v["B_COV_SEED_MIN"], v["B_COV_SEED_MAX"] = f3(min(allc)), f3(max(allc))
    # TTA rows reuse the run above them, so they are left out of compute totals
    for x in B["table"].values():
        for d_, tv in zip(x.get("device", []), x.get("torch", [])):
            if "Tesla" in d_ or "T4" in d_:
                v["TORCH_VER_GPU"] = tv.split("+")[0]
        for d_ in x.get("device", []):
            if "Tesla" in d_ or "T4" in d_:
                v["GPU_NAME"] = d_
    gpu = [w for a_, x in B["table"].items() if "wall_min" in x and not a_.endswith("_tta")
           for w, d in zip(x["wall_min"], x["device"]) if "Tesla" in d or "T4" in d]
    v["WALL_B_GPU_TOTAL"] = f"{sum(gpu) / 60:.1f}"
    v["N_RUNS_B_GPU"] = str(len(gpu))
    # ---- calibration-split study, per seed (post hoc)
    ss = R / "conformal_split_study_seeds.json"
    if ss.exists():
        SS = json.load(open(ss))
        for s, blk in SS.items():
            g = blk["groups"]
            v[f"GRP:B:{s}:n"], v[f"GRP:B:{s}:top3"] = f"{g['n_groups']:,}", f"{100 * g['top3_share']:.0f}%"
            gm = [x["group"]["mean"] for x in blk["models"].values()]
            pr = [x["group"]["protocol"] for x in blk["models"].values()]
            v[f"SPLS:B:{s}:group_mean_range"] = f"{min(gm):.3f}–{max(gm):.3f}"
            v[f"SPLS:B:{s}:protocol_range"] = f"{min(pr):.3f}–{max(pr):.3f}"
            mm = [x["molecule"]["mean"] for x in blk["models"].values()]
            v[f"SPLS:B:{s}:mol_mean_range"] = f"{min(mm):.3f}–{max(mm):.3f}"
            for name, x in blk["models"].items():
                v[f"SPLS:B:{s}:{name}:group"] = f"{x['group']['mean']:.3f} ({x['group']['q05']:.3f}–{x['group']['q95']:.3f})"
                v[f"SPLS:B:{s}:{name}:protocol"] = f"{x['group']['protocol']:.3f}"
        allmol = [x["molecule"]["mean"] for blk in SS.values() for x in blk["models"].values()]
        v["SPLS_B_MOL_ALL"] = f"{min(allmol):.3f}–{max(allmol):.3f}"
        allw = [x["group"]["q95"] - x["group"]["q05"] for s_, blk in SS.items() if s_ != "0" for x in blk["models"].values()]
        v["SPLS_B_GROUP_WIDTH_MAX"] = f"{max(allw):.3f}"
    tg = R / "test_set_groups.json"
    if tg.exists():
        G = json.load(open(tg))
        for part in ("A", "B"):
            for s, g in G[part].items():
                v[f"GRP:{part}:{s}:n"], v[f"GRP:{part}:{s}:top3"] = f"{g['n_groups']:,}", f"{100 * g['top3_share']:.0f}%"
                v[f"GRP:{part}:{s}:eff"] = f"{g['eff_n']:.0f}"
        g = G["AF"]
        v["GRP:AF:n"], v["GRP:AF:top3"], v["GRP:AF:eff"] = f"{g['n_groups']:,}", f"{100 * g['top3_share']:.0f}%", f"{g['eff_n']:.0f}"
    # ---- contrastive alignment, three seeds
    A = M["A"]
    for name, mod in A["models"].items():
        expA_rows(mod, v, name)
        v[f"A:{name}:wall_h_gpu"] = " / ".join(f"{w * 60:.0f}" for w, d in zip(mod["wall_h"], mod["device"]) if "Tesla" in d or "T4" in d)
    v["A_NTEST"] = f"{A['models']['main']['n'][0]['test']:,}"
    for view in ("both", "ir", "raman"):
        for met, key in (("rr", "MRR"), ("hit1", "R1"), ("hit10", "R10")):
            d = A["paired"][f"{view}|{met}"]
            v[f"PE_D_{key}_{view}"] = signed(d["mean_diff"])
            v[f"PE_D_{key}_{view}_CI"] = f"{signed(d['ci_lo'])} to {signed(d['ci_hi'])}"
            v[f"PE_D_{key}_{view}_P"] = pfmt(d["p"])
            v[f"PE_D_{key}_{view}_SEEDS"] = seeds_list(d["per_stratum"], 3, signed)
    # ---- QM9S replication arm
    for mod, blk in M["Q"].items():
        model_rows(blk["table"], v, f"Q:{mod}")
        Tq = blk["tests"]
        contrasts(Tq, v, pre=f"Q{mod.upper()}_")
        v[f"Q{mod.upper()}_REF_L"] = Tq["reference_gnn"].split("L=")[1].split("|")[0]
        for c, val in Tq["gine_val_sis"].items():
            v[f"Q{mod.upper()}_VAL_GINE_{c.split('L=')[1].split('|')[0]}"] = f3(val)
        t = blk["table"]["knn"]
        v["Q_NTEST"], v["Q_NTRAIN"], v["Q_NVAL"] = (f"{t[k][0]:,}" for k in ("n_test", "n_train", "n_val"))
        w = [x["wall_min"][0] for a_, x in blk["table"].items() if "wall_min" in x and not a_.endswith("_tta")]
        v[f"N_RUNS_Q_{mod.upper()}"] = str(len(w))
        v[f"WALL_Q_{mod.upper()}"] = f"{sum(w) / 60:.1f}"
    # ---- full-scale alignment
    AF = M["AF"]
    mod = AF["models"]["main"]
    expA_rows(mod, v, "full", pre="AF", mean_pre="AFm")
    n = mod["n"][0]
    v["AF_NTEST"], v["AF_NTRAIN"], v["AF_NVAL"] = f"{n['test']:,}", f"{n['train']:,}", f"{n['val']:,}"
    v["AF_CHANCE_R1"], v["AF_CHANCE_R10"] = f"{1 / n['test']:.5f}", f"{10 / n['test']:.4f}"
    h = AF["history_from_log"]
    best = max(h, key=lambda x: x["val_R@1"])
    v["AF_VAL_R1"], v["AF_BEST_EPOCH"], v["AF_EPOCHS"] = f3(best["val_R@1"]), str(best["epoch"] + 1), str(len(h))
    v["AF_EVAL_MIN"] = f"{mod['wall_h'][0] * 60:.0f}"
    cfg = AF["config"]
    v["AF_WINDOW"] = f"{cfg['tokens']['window']:g}"
    v["AF_D"], v["AF_LAYERS"], v["AF_HEADS"] = str(cfg["model"]["spec_d"]), str(cfg["model"]["spec_layers"]), str(cfg["model"]["spec_heads"])
    v["AF_TRAIN_EPOCHS"] = str(cfg["train"]["epochs"])
    # chance levels of the paper configuration
    nt = int(v["A_NTEST"].replace(",", ""))
    v["CHANCE_R1"], v["CHANCE_R10"] = f"{1 / nt:.4f}", f"{10 / nt:.3f}"
    json.dump(v, open(a.out, "w"), indent=1, ensure_ascii=False)
    json.dump(T, open(Path(a.out).with_name("tests_expB.json"), "w"), indent=1)
    print(f"wrote {len(v)} values to {a.out}")


if __name__ == "__main__":
    main()
