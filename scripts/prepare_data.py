"""Prepare datasets into the common .npz format (see vibspec.data).

    # 0) look inside an unfamiliar download first
    python scripts/prepare_data.py inspect raw/qm9s_csv.zip

    # 1) QM9S (Zou et al. 2023): broadened IR + Raman CSVs + a SMILES table
    python scripts/prepare_data.py qm9s --ir raw/ir_boraden.csv --raman raw/raman_boraden.csv \
        --smiles raw/qm9s_csv.zip --out data/qm9s_grid4.npz

    # 2) Mol2Raman DFT Raman set (Zenodo 10.5281/zenodo.15391264): inspect, then import
    python scripts/prepare_data.py generic --csv raw/mol2raman/<spectra>.csv --modality raman \
        --source "Mol2Raman BP86/def2-SVP" --out data/mol2raman_grid4.npz

    # 3) toy data for the smoke test (tests only)
    python scripts/prepare_data.py toy --out data/toy.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vibspec import chem, data, utils  # noqa: E402
from vibspec.spectra import bin_average, make_grid, normalize_max  # noqa: E402


def prep_qm9s(a):
    grid = make_grid()
    out = {"grid": grid}
    ids = None
    for key, path in (("ir", a.ir), ("raman", a.raman)):
        if not path:
            continue
        i, x = data.read_broadened_csv(path, grid, max_rows=a.max_rows)
        if ids is not None and not np.array_equal(ids, i):
            raise SystemExit("IR and Raman row identifiers differ; align them before preparing.")
        ids = i
        out[key] = normalize_max(x).astype(np.float16)
    df, col = data.read_smiles_table(a.smiles)
    smi = df[col].astype(str).to_numpy()
    if a.max_rows:
        smi = smi[: a.max_rows]
    if len(smi) != len(ids):
        raise SystemExit(f"SMILES table has {len(smi)} rows but spectra have {len(ids)}; check alignment.")
    ok, can = [], []
    for s in smi:
        try:
            can.append(chem.canonical(s))
            ok.append(True)
        except ValueError:
            can.append("")
            ok.append(False)
    ok = np.array(ok)
    print(f"RDKit-parsable SMILES: {ok.sum()} / {len(ok)}")
    out = {k: (v[ok] if k in ("ir", "raman") else v) for k, v in out.items()}
    out["smiles"] = np.array(can)[ok]
    out["n_dropped"] = np.array(int((~ok).sum()))
    out["n_source"] = np.array(int(len(ok)))
    out["source"] = "QM9S (Zou et al., Nat. Comput. Sci. 2023; B3LYP/def-TZVP; authors' broadened spectra), binned to 4 cm-1"
    utils.save_npz(a.out, out)
    print("wrote", a.out, {k: getattr(v, "shape", None) for k, v in out.items()})


def prep_generic(a):
    """CSV with a SMILES column and one column per wavenumber (numeric headers), e.g. the
    Mol2Raman reference spectra after `inspect`. Spectra are binned onto the canonical grid."""
    import pandas as pd
    grid = make_grid()
    df = pd.read_csv(a.csv)
    scol = a.smiles_col or next(c for c in df.columns if "smile" in c.lower())
    num = [c for c in df.columns if data._numeric_header([c]) is not None]
    src = data._numeric_header(num)
    order = np.argsort(src)
    X = df[num].to_numpy(np.float64)[:, order]
    Y = data.bin_average(X, src[order], grid)
    Y[:, (grid < src.min()) | (grid > src.max())] = 0.0      # outside the computed range: no bands
    ok, can = [], []
    for s_ in df[scol].astype(str):
        try:
            can.append(chem.canonical(s_)); ok.append(True)
        except ValueError:
            can.append(""); ok.append(False)
    ok = np.array(ok)
    out = {"grid": grid, a.modality: normalize_max(Y[ok]).astype(np.float16), "smiles": np.array(can)[ok],
           "n_dropped": np.array(int((~ok).sum())), "n_source": np.array(len(ok)), "source": a.source}
    utils.save_npz(a.out, out)
    print("wrote", a.out, out[a.modality].shape)


def prep_mol2raman(a):
    """Mol2Raman final dataframe (Zenodo 10.5281/zenodo.15391264, dtf_data_smile.pickle):
    columns SMILE, RAMAN_SPECTRUM (array) and WAVELENGTH (array, cm^-1)."""
    import pandas as pd
    grid = make_grid()
    df = pd.read_pickle(a.pickle)
    print("columns:", list(df.columns), "rows:", len(df))
    spec = np.stack([np.asarray(x, dtype=np.float64) for x in df["RAMAN_SPECTRUM"]])
    wl = df["WAVELENGTH"].iloc[0]
    wl = np.asarray(wl, dtype=np.float64)
    same = all(np.array_equal(np.asarray(w, dtype=np.float64), wl) for w in df["WAVELENGTH"].iloc[:: max(1, len(df) // 200)])
    print(f"source grid {wl.min():.1f}-{wl.max():.1f} cm-1, {len(wl)} points, shared by all rows (sampled): {same}")
    if not same:
        raise SystemExit("rows use different wavenumber grids; resample per row before binning")
    order = np.argsort(wl)
    spec, wl = spec[:, order], wl[order]
    # The dataframe holds near-stick spectra (about 40 non-zero 2 cm-1 points, FWHM ~4 cm-1).
    # Broaden with an area-normalised Lorentzian so that the line shape matches QM9S's
    # broadened Raman spectra (tallest-peak FWHM ~16 cm-1 on the 4 cm-1 grid).
    if a.fwhm > 0:
        step = float(np.median(np.diff(wl)))
        half = int(np.ceil(8 * a.fwhm / step))
        k = np.arange(-half, half + 1) * step
        ker = (a.fwhm / 2) / np.pi / (k ** 2 + (a.fwhm / 2) ** 2)
        ker /= ker.sum()
        from scipy.signal import fftconvolve
        spec = np.clip(fftconvolve(spec, ker[None, :], mode="same", axes=1), 0, None)
        print(f"applied Lorentzian broadening, FWHM {a.fwhm} cm-1")
    Y = bin_average(spec, wl, grid)
    Y[:, (grid < wl.min()) | (grid > wl.max())] = 0.0          # outside the computed range: no bands
    ok, can = [], []
    for s_ in df["SMILE"].astype(str):
        try:
            can.append(chem.canonical(s_))
            ok.append(True)
        except ValueError:
            can.append("")
            ok.append(False)
    ok = np.array(ok)
    can = np.array(can)
    # duplicates after canonicalisation (e.g. the same molecule twice) would leak across splits
    _, first = np.unique(can[ok], return_index=True)
    keep = np.zeros(len(can), bool)
    keep[np.nonzero(ok)[0][np.sort(first)]] = True
    nonzero = Y.sum(1) > 0
    print(f"unparsable {int((~ok).sum())}, duplicates removed {int(ok.sum() - keep.sum())}, all-zero spectra {int((keep & ~nonzero).sum())}")
    keep &= nonzero
    out = {"grid": grid, "raman": normalize_max(Y[keep]).astype(np.float16), "smiles": can[keep],
           "n_dropped": np.array(int(len(keep) - keep.sum())), "n_source": np.array(len(keep)),
           "source": f"Mol2Raman DFT Raman (BP86/def2-SVP), Zenodo 10.5281/zenodo.15391264, Lorentzian FWHM {a.fwhm} cm-1, binned to 4 cm-1"}
    utils.save_npz(a.out, out)
    print("wrote", a.out, out["raman"].shape)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inspect")
    s.add_argument("path")
    s = sub.add_parser("qm9s")
    s.add_argument("--ir")
    s.add_argument("--raman")
    s.add_argument("--smiles", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--max_rows", type=int, default=None)
    s = sub.add_parser("mol2raman")
    s.add_argument("--pickle", required=True)
    s.add_argument("--fwhm", type=float, default=16.0, help="Lorentzian FWHM (cm-1) applied to the stick spectra")
    s.add_argument("--out", required=True)
    s = sub.add_parser("generic")
    s.add_argument("--csv", required=True)
    s.add_argument("--smiles_col", default=None)
    s.add_argument("--modality", default="raman", choices=["raman", "ir"])
    s.add_argument("--source", default="generic table")
    s.add_argument("--out", required=True)
    s = sub.add_parser("toy")
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=600)
    a = ap.parse_args()
    if a.cmd == "inspect":
        data.inspect_file(a.path)
    elif a.cmd == "qm9s":
        prep_qm9s(a)
    elif a.cmd == "mol2raman":
        prep_mol2raman(a)
    elif a.cmd == "generic":
        prep_generic(a)
    else:
        utils.save_npz(a.out, data.toy_dataset(a.n))
        print("wrote", a.out)


if __name__ == "__main__":
    main()
