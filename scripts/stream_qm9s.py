"""Stream QM9S's broadened spectra straight from figshare and bin them onto the 4 cm^-1 grid,
so the 8.7-8.8 GB CSV files never touch the disk; then read the SMILES of every molecule
from qm9s_csv.zip (line 0, column 2 of each per-molecule CSV) and assemble the npz.

    python scripts/stream_qm9s.py spectra --which raman --out .cache/qm9s_raman_grid4.npy
    python scripts/stream_qm9s.py spectra --which ir    --out .cache/qm9s_ir_grid4.npy
    python scripts/stream_qm9s.py smiles  --zip .cache/raw/qm9s_csv.zip --out .cache/qm9s_smiles.csv
    python scripts/stream_qm9s.py assemble --cache .cache --out .cache/qm9s_grid4.npz

Source: Zou et al., Nat. Comput. Sci. 2023; figshare 10.6084/m9.figshare.24235333 (CC BY 4.0).
Broadened CSV: first column = QM9S molecule number, then 3501 columns 500..4000 cm^-1 (1 cm^-1).
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vibspec import chem, utils  # noqa: E402
from vibspec.spectra import bin_average, make_grid, normalize_max  # noqa: E402

URLS = {"ir": "https://ndownloader.figshare.com/files/43011226",
        "raman": "https://ndownloader.figshare.com/files/43011415"}


def stream_spectra(which: str, out: str, chunksize: int = 2000):
    import pandas as pd
    grid = make_grid()
    src = np.arange(500.0, 4001.0, 1.0)
    ids, parts, t0, n = [], [], time.time(), 0
    with urllib.request.urlopen(URLS[which], timeout=120) as resp:
        for chunk in pd.read_csv(resp, chunksize=chunksize, index_col=0, dtype=np.float64):
            assert chunk.shape[1] == 3501, chunk.shape
            parts.append(bin_average(chunk.to_numpy(), src, grid).astype(np.float32))
            ids.append(chunk.index.to_numpy())
            n += len(chunk)
            if (n // chunksize) % 10 == 0:
                print(f"{which}: {n} rows, {time.time() - t0:.0f} s", flush=True)
    X = np.concatenate(parts)
    np.save(out, X)
    np.save(out.replace(".npy", "_ids.npy"), np.concatenate(ids))
    print(f"{which}: wrote {out} {X.shape} in {time.time() - t0:.0f} s")


def read_smiles(zip_path: str, out: str):
    rows = []
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        for k, name in enumerate(names):
            with z.open(name) as f:
                f.readline()                                   # pandas header row
                first = f.readline().decode().strip().split(",")
            # line 0: row label, QM9S number (1-based), QM9 number, SMILES, number of atoms
            rows.append((int(float(first[1])), int(float(first[2])), first[3]))
            if k % 20000 == 0:
                print(k, rows[-1], flush=True)
    rows.sort()
    with open(out, "w") as f:
        f.write("qm9s_id,qm9_id,smiles\n")
        for a, b, s in rows:
            f.write(f"{a},{b},{s}\n")
    print("wrote", out, len(rows))


def assemble(cache: str, out: str):
    import pandas as pd
    c = Path(cache)
    sm = pd.read_csv(c / "qm9s_smiles.csv")
    out_d = {"grid": make_grid()}
    ids = None
    for which in ("ir", "raman"):
        X = np.load(c / f"qm9s_{which}_grid4.npy")
        i = np.load(c / f"qm9s_{which}_grid4_ids.npy").astype(int)
        ids = i if ids is None else ids
        assert np.array_equal(ids, i), "IR and Raman rows are not aligned"
        out_d[which] = X
    # broadened CSVs are indexed 0..N-1 in QM9S order; per-molecule files are numbered 1..N
    pos = pd.Series(np.arange(len(ids)), index=ids + 1)
    sm = sm[sm["qm9s_id"].isin(ids)]
    rows = pos.loc[sm["qm9s_id"].to_numpy()].to_numpy()
    can, ok = [], []
    for s in sm["smiles"].astype(str):
        try:
            can.append(chem.canonical(s))
            ok.append(True)
        except ValueError:
            can.append("")
            ok.append(False)
    ok = np.array(ok)
    can = np.array(can)
    keep = ok & (out_d["ir"][rows].sum(1) > 0) & (out_d["raman"][rows].sum(1) > 0)
    _, first = np.unique(can[keep], return_index=True)        # one row per canonical molecule
    sel = np.zeros(len(can), bool)
    sel[np.nonzero(keep)[0][np.sort(first)]] = True
    r = rows[sel]
    res = {"grid": out_d["grid"], "smiles": can[sel], "qm9s_id": ids[r] + 1,
           "ir": normalize_max(out_d["ir"][r]).astype(np.float16),
           "raman": normalize_max(out_d["raman"][r]).astype(np.float16),
           "n_source": np.array(len(ids)), "n_dropped": np.array(int(len(ids) - sel.sum())),
           "source": "QM9S (Zou et al., Nat. Comput. Sci. 2023; B3LYP/def-TZVP; authors' broadened spectra), binned to 4 cm-1"}
    print(f"rows {len(ids)}; unparsable {int((~ok).sum())}; empty spectra {int((ok & ~keep).sum())}; "
          f"duplicate canonical SMILES removed {int(keep.sum() - sel.sum())}; kept {int(sel.sum())}")
    utils.save_npz(out, res)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spectra"); s.add_argument("--which", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("smiles"); s.add_argument("--zip", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("assemble"); s.add_argument("--cache", required=True); s.add_argument("--out", required=True)
    a = ap.parse_args()
    {"spectra": lambda: stream_spectra(a.which, a.out), "smiles": lambda: read_smiles(a.zip, a.out),
     "assemble": lambda: assemble(a.cache, a.out)}[a.cmd]()
