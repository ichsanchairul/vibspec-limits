#!/usr/bin/env bash
# Build the analysis-ready spectra from the raw downloads (deterministic; ~45 min on 2 CPU cores).
set -euo pipefail
export PYTHONPATH=src
mkdir -p data
# QM9S: recompute IR + Raman from each record's Hessian, APT and polarizability derivatives
python scripts/qm9s_from_hessian.py --zip raw/qm9s_csv.zip --out data/qm9s_grid4.npz
# Mol2Raman: near-stick DFT Raman -> Lorentzian FWHM 10 cm^-1, 4 cm^-1 bins, de-duplicated
python scripts/prepare_data.py mol2raman --pickle raw/mol2raman/dtf_data_smile.pickle --fwhm 10 --out data/mol2raman_grid4.npz
