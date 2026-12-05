#!/usr/bin/env bash
# Second queue over the same cells as run_cpu_core.sh, in reverse order, one thread per job,
# so that two jobs share the two cores without oversubscription. Cells are claimed by
# whichever queue starts them first (train_s2s writes CLAIMED), so none runs twice.
set -uo pipefail
export PYTHONPATH=src HF_HUB_OFFLINE=1 VIBSPEC_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
B="python -m vibspec.train_s2s --config configs/expB_cpu.yaml"
$B model.family=chemberta model.smiles_mode=randomized model.tta=10 run_tag=cb_rand
$B model.family=chemberta model.smiles_mode=canonical  model.feats=ecfp2 model.tta=0 run_tag=cb_canon_ecfp2
$B model.family=chemberta model.smiles_mode=canonical  model.tta=10 run_tag=cb_canon
$B model.family=gine model.gine_layers=4 run_tag=gine_L4
echo "Q2 DONE"
