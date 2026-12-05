#!/usr/bin/env bash
# Download raw data (run on Colab / any Linux box with open internet; ~4.6 GB).
# QM9S: Zou et al., Nat. Comput. Sci. 2023, 3, 957-964; figshare 10.6084/m9.figshare.24235333 (CC BY 4.0).
#       Please cite the article DOI (10.1038/s43588-023-00550-y), as the dataset authors request.
#       Only the per-molecule archive is needed: spectra are recomputed from its Hessians and
#       derivatives (scripts/qm9s_from_hessian.py; see docs/DEVIATIONS.md, D2).
# Mol2Raman: Zenodo 10.5281/zenodo.15391264 (BP86/def2-SVP Raman, 31,818 records).
set -euo pipefail
mkdir -p raw && cd raw
wget -c -O readme_qm9s.txt https://ndownloader.figshare.com/files/43724400
wget -c -O qm9s_csv.zip    https://ndownloader.figshare.com/files/42544561   # 3.7 GB: geometry, Hessian, APT, dpol, SMILES
mkdir -p mol2raman   # only dtf_data_smile.pickle (0.8 GB) of the 39.9 GB Zenodo record is needed
wget -c -O mol2raman/dtf_data_smile.pickle "https://zenodo.org/records/15391264/files/dtf_data_smile.pickle?download=1"
sha256sum readme_qm9s.txt qm9s_csv.zip mol2raman/* > SHA256SUMS.txt
# ChemBERTa-2 weights (DeepChem/ChemBERTa-77M-MLM, revision ed8a537) are fetched by transformers on first use.
echo "done; now: bash scripts/01_prepare.sh"
