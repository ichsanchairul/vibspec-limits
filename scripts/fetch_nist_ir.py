"""Build the experimental IR test set (DFT -> experiment) from the NIST Chemistry WebBook.

For QM9S molecules (optionally pre-filtered to <= 7 heavy atoms, where WebBook coverage is
densest) we look the compound up by InChI, download its IR JCAMP-DX file(s), convert
transmittance to absorbance, keep gas-phase spectra when available, and bin onto the
canonical 4 cm^-1 grid.

Terms of use: NIST Standard Reference Data are copyrighted by the U.S. Secretary of Commerce;
many IR spectra in the WebBook come from the Coblentz Society collection. We therefore do NOT
redistribute the spectra. The repository ships only the list of InChIKeys/NIST IDs used and
this script, so anyone can rebuild the identical set. Please respect NIST's rate limits
(the default here is one request per second).

    python scripts/fetch_nist_ir.py --qm9s data/qm9s_grid4.npz --out data/nist_ir_exp.npz --max_heavy 7

NOTE: the WebBook URL patterns used below (cbook.cgi?InChI=..., ?JCAMP=<ID>&Type=IR&Index=n)
were correct when this script was written; verify on a few molecules before a full run.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vibspec import chem, utils  # noqa: E402
from vibspec.spectra import bin_average, normalize_max  # noqa: E402

BASE = "https://webbook.nist.gov/cgi/cbook.cgi"


def nist_id_for_inchi(session, inchi: str) -> str | None:
    r = session.get(BASE, params={"InChI": inchi, "Units": "SI"}, timeout=30)
    if r.status_code != 200 or "IR Spectrum" not in r.text:
        return None
    m = re.search(r"ID=(C\d+|[A-Z]\d+)", r.text)
    return m.group(1) if m else None


def jcamp_to_absorbance(text: str):
    import jcamp
    d = jcamp.jcamp_read(text.splitlines())
    x, y = np.asarray(d["x"], float), np.asarray(d["y"], float)
    xu, yu = str(d.get("xunits", "")).upper(), str(d.get("yunits", "")).upper()
    state = str(d.get("state", "")).lower()
    if "MICROMETERS" in xu or "MICRON" in xu:
        x = 1e4 / x
    if "TRANSMITTANCE" in yu:
        if y.max() > 1.5:
            y = y / 100.0
        y = -np.log10(np.clip(y, 1e-3, 1.0))
    order = np.argsort(x)
    return x[order], y[order], state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qm9s", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_heavy", type=int, default=7)
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    import requests
    from rdkit import Chem
    d = utils.load_npz(a.qm9s)
    grid = d["grid"]
    cand = [s for s in d["smiles"] if Chem.MolFromSmiles(s).GetNumHeavyAtoms() <= a.max_heavy]
    if a.limit:
        cand = cand[: a.limit]
    print(f"querying {len(cand)} molecules")
    sess = requests.Session()
    sess.headers["User-Agent"] = "vibspec-limits research script (contact: see repository)"
    smiles, spectra, ids, states = [], [], [], []
    for k, s in enumerate(cand):
        inchi = Chem.MolToInchi(Chem.MolFromSmiles(s))
        try:
            nid = nist_id_for_inchi(sess, inchi)
            time.sleep(a.delay)
            if nid is None:
                continue
            best = None
            for idx in range(4):                      # a compound can have several IR records
                r = sess.get(BASE, params={"JCAMP": nid, "Type": "IR", "Index": idx}, timeout=30)
                time.sleep(a.delay)
                if r.status_code != 200 or "##TITLE" not in r.text:
                    break
                x, y, state = jcamp_to_absorbance(r.text)
                if x.min() > 700 or x.max() < 3000:
                    continue                          # require coverage of most of the grid
                spec = bin_average(y[None], x, grid)[0]
                spec[(grid < x.min()) | (grid > x.max())] = np.nan
                if best is None or "gas" in state:
                    best = (spec, state)
                if "gas" in state:
                    break
            if best is not None:
                smiles.append(s)
                spectra.append(best[0])
                ids.append(nid)
                states.append(best[1] or "unknown")
        except Exception as e:  # network hiccups: skip, keep going
            print("skip", s, e)
        if k % 100 == 0:
            print(k, "found", len(smiles), flush=True)
    S = np.array(spectra)
    S = np.where(np.isnan(S), np.nan, normalize_max(np.nan_to_num(S)))   # NaN = not measured
    utils.save_npz(a.out, {"smiles": np.array(smiles), "grid": grid, "ir": S.astype(np.float32),
                           "nist_id": np.array(ids), "state": np.array(states),
                           "source": "NIST Chemistry WebBook IR (not redistributed)"})
    Path(a.out).with_suffix(".ids.csv").write_text(
        "inchikey,nist_id,state\n" + "\n".join(f"{chem.inchikey(s)},{i},{st}" for s, i, st in zip(smiles, ids, states)))
    print("wrote", a.out, len(smiles), "spectra")


if __name__ == "__main__":
    main()
