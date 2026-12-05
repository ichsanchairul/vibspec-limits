#!/usr/bin/env bash
# Core of Experiment B at CPU scale (Mol2Raman DFT Raman, scaffold split, seed 0).
# Order: cheap references first, then GINE depths, then the ChemBERTa factorial cells.
set -uo pipefail
export PYTHONPATH=src HF_HUB_OFFLINE=1
B="python -m vibspec.train_s2s --config configs/expB_cpu.yaml"
$B model.family=knn run_tag=knn
for r in 1 2 3; do $B model.family=ecfp_mlp model.feats=ecfp$r run_tag=ecfp$r; done
for L in 1 2 4; do $B model.family=gine model.gine_layers=$L run_tag=gine_L$L; done
$B model.family=chemberta model.smiles_mode=canonical  model.tta=10 run_tag=cb_canon
$B model.family=chemberta model.smiles_mode=canonical  model.feats=ecfp2 model.tta=0 run_tag=cb_canon_ecfp2
$B model.family=chemberta model.smiles_mode=randomized model.tta=10 run_tag=cb_rand
echo "CORE DONE"
