"""Harmonic IR and Raman spectra from QM9S per-molecule records (Hessian, atomic polar
tensors and polarizability derivatives), so that every spectrum is computed from the same
file that holds its SMILES.

Per-molecule CSV layout (QM9S readme; data rows, after the pandas header line):
  row 0      : _, QM9S number, QM9 number, SMILES, number of atoms n
  rows 10..  : n rows "Z, x, y, z" (Angstrom)
  next n     : dipole derivative per atom, 9 values (Debye/Angstrom)
  next n     : polarizability derivative per atom, 18 values = 3 displacement directions
               x 6 components (xx, xy, yy, zx, zy, zz) (Bohr^3/Angstrom)
  next 3n    : Hessian, 3n x 3n (eV/Angstrom^2)
"""
from __future__ import annotations

import numpy as np

MASS = {1: 1.00794, 6: 12.0107, 7: 14.0067, 8: 15.9994, 9: 18.9984}
EV_A2_AMU_TO_CM = 521.4709      # sqrt(eV / (Angstrom^2 amu)) -> cm^-1


def parse_record(text: str):
    rows = [l.split(",")[1:] for l in text.splitlines()[1:]]
    head = rows[0]
    n = int(float(head[3]))
    vals = lambda r, k: np.array([float(x) for x in r[:k]])
    atoms = np.array([vals(r, 4) for r in rows[10:10 + n]])
    apt = np.array([vals(r, 9) for r in rows[10 + n:10 + 2 * n]])
    dpol = np.array([vals(r, 18) for r in rows[10 + 2 * n:10 + 3 * n]])
    hess = np.array([vals(r, 3 * n) for r in rows[10 + 3 * n:10 + 6 * n]])
    return {"qm9s_id": int(float(head[0])), "qm9_id": int(float(head[1])), "smiles": head[2],
            "Z": atoms[:, 0].astype(int), "xyz": atoms[:, 1:], "apt": apt, "dpol": dpol, "hess": hess}


def normal_modes(Z, hess, min_cm=50.0):
    m = np.repeat([MASS[int(z)] for z in Z], 3)
    hm = hess / np.sqrt(np.outer(m, m))
    hm = 0.5 * (hm + hm.T)
    lam, L = np.linalg.eigh(hm)
    nu = np.sign(lam) * np.sqrt(np.abs(lam)) * EV_A2_AMU_TO_CM
    keep = nu > min_cm                     # drops translations/rotations (and any imaginary mode)
    disp = L[:, keep] / np.sqrt(m)[:, None]  # Cartesian displacement per unit normal coordinate
    return nu[keep], disp


def intensities(rec, apt_order="row"):
    """IR intensity ~ |dmu/dQ|^2 and Raman activity 45 a'^2 + 7 g'^2 (relative units)."""
    nu, disp = normal_modes(rec["Z"], rec["hess"])
    n = len(rec["Z"])
    P = rec["apt"].reshape(n, 3, 3)                        # [atom, displacement dir, dipole comp]
    if apt_order == "col":
        P = P.transpose(0, 2, 1)
    P = P.reshape(3 * n, 3)                                 # d mu_i / d x_(atom, dir)
    dmu = disp.T @ P                                        # [mode, 3]
    ir = (dmu ** 2).sum(1)
    A = rec["dpol"].reshape(3 * n, 6)                       # d alpha_c / d x_(atom, dir); c = xx, xy, yy, zx, zy, zz
    da = disp.T @ A                                         # [mode, 6]
    xx, xy, yy, zx, zy, zz = da.T
    a = (xx + yy + zz) / 3
    g2 = 0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2 + 6 * (xy ** 2 + zy ** 2 + zx ** 2))
    raman = 45 * a ** 2 + 7 * g2
    return nu, ir, raman


def broaden(nu, inten, grid, fwhm, shape="lorentzian"):
    x = grid[None, :] - nu[:, None]
    if shape == "lorentzian":
        g = fwhm / 2
        k = (g / np.pi) / (x ** 2 + g ** 2)
    else:
        s = fwhm / 2.354820045
        k = np.exp(-0.5 * (x / s) ** 2) / (s * np.sqrt(2 * np.pi))
    return (inten[:, None] * k).sum(0)
