"""Recompute QM9S IR and Raman spectra from the per-molecule records (Hessian, atomic polar
tensors, polarizability derivatives) in qm9s_csv.zip, so that each spectrum comes from the
same file as its SMILES.

Why: in the files as downloaded (2026-12-02), rows 1-18 of the authors' broadened CSVs match
spectra recomputed from records 000001-000018 (cosine >= 0.94 IR, >= 0.997 Raman), but from
row 19 on they do not, so those CSVs cannot be paired with SMILES by row number.
Settings reproduce the authors' broadening on the aligned rows: harmonic frequencies scaled
by 0.965, Lorentzian line shape, FWHM 15 cm^-1 (IR) and 10 cm^-1 (Raman) on 500-4000 cm^-1.

    python scripts/qm9s_from_hessian.py --zip raw/qm9s_csv.zip --out .cache/qm9s_grid4.npz
"""
from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vibspec import chem, harmonic, utils  # noqa: E402
from vibspec.spectra import bin_average, make_grid, normalize_max  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.965)
    ap.add_argument("--fwhm_ir", type=float, default=15.0)
    ap.add_argument("--fwhm_raman", type=float, default=10.0)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    grid, g1 = make_grid(), np.arange(500.0, 4001.0, 1.0)
    zf = zipfile.ZipFile(a.zip)
    names = sorted(n for n in zf.namelist() if n.endswith(".csv"))[: a.limit]
    smiles, ids, qm9, IR, RA, nmodes, bad = [], [], [], [], [], [], []
    buf_ir, buf_ra, t0 = [], [], time.time()

    def flush():
        if buf_ir:
            IR.append(bin_average(np.array(buf_ir), g1, grid).astype(np.float32))
            RA.append(bin_average(np.array(buf_ra), g1, grid).astype(np.float32))
            buf_ir.clear()
            buf_ra.clear()

    for k, name in enumerate(names):
        try:
            rec = harmonic.parse_record(zf.read(name).decode())
            nu, ir_s, ra_s = harmonic.intensities(rec)
        except Exception as e:  # malformed record: count it, keep going
            bad.append((name, str(e)[:80]))
            continue
        buf_ir.append(harmonic.broaden(nu * a.scale, ir_s, g1, a.fwhm_ir))
        buf_ra.append(harmonic.broaden(nu * a.scale, ra_s, g1, a.fwhm_raman))
        smiles.append(rec["smiles"])
        ids.append(rec["qm9s_id"])
        qm9.append(rec["qm9_id"])
        nmodes.append(len(nu))
        if len(buf_ir) == 2000:
            flush()
        if k % 10000 == 0:
            print(f"{k} records, {time.time() - t0:.0f} s", flush=True)
    flush()
    IR, RA = np.concatenate(IR), np.concatenate(RA)
    can, ok = [], []
    for s in smiles:
        try:
            can.append(chem.canonical(s))
            ok.append(True)
        except ValueError:
            can.append("")
            ok.append(False)
    ok, can = np.array(ok), np.array(can)
    keep = ok & (IR.sum(1) > 0) & (RA.sum(1) > 0)
    _, first = np.unique(can[keep], return_index=True)
    sel = np.zeros(len(can), bool)
    sel[np.nonzero(keep)[0][np.sort(first)]] = True
    print(f"records {len(names)}; failed {len(bad)}; unparsable SMILES {int((~ok).sum())}; "
          f"empty spectra {int((ok & ~keep).sum())}; duplicates removed {int(keep.sum() - sel.sum())}; kept {int(sel.sum())}")
    utils.save_npz(a.out, {
        "grid": grid, "smiles": can[sel], "qm9s_id": np.array(ids)[sel], "qm9_id": np.array(qm9)[sel],
        "ir": normalize_max(IR[sel]).astype(np.float16), "raman": normalize_max(RA[sel]).astype(np.float16),
        "n_source": np.array(len(names)), "n_dropped": np.array(int(len(names) - sel.sum())),
        "source": (f"QM9S per-molecule records (Zou et al., Nat. Comput. Sci. 2023; B3LYP/def-TZVP); harmonic spectra "
                   f"recomputed here: scale {a.scale}, Lorentzian FWHM {a.fwhm_ir} (IR) / {a.fwhm_raman} (Raman) cm-1, 4 cm-1 bins")})
    print("wrote", a.out, f"in {time.time() - t0:.0f} s")
    if bad:
        print("failed records (first 5):", bad[:5])


if __name__ == "__main__":
    main()
