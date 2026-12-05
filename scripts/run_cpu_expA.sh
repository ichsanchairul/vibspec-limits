#!/usr/bin/env bash
# Experiments A + C at CPU scale (2 cores): 25,000-molecule QM9S subsample, scaffold split,
# seed 0. Main model and the position-code ablation; same evaluation and conformal code as
# the full protocol (configs/expA_clip.yaml).
set -uo pipefail
export PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=2 PYTHONPATH=src HF_HUB_OFFLINE=1 VIBSPEC_THREADS=${VIBSPEC_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
A="python -m vibspec.train_clip --config configs/expA_cpu.yaml"
$A name=main
$A name=pe_index model.pe=index
echo "EXP A DONE"
