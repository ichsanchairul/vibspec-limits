#!/usr/bin/env bash
# Full experimental matrix (pre-registered in docs/PROTOCOL.md; GPU scale, e.g. Colab).
# The subset reported in the paper was run at CPU scale by scripts/run_cpu_core.sh and
# scripts/run_cpu_expA.sh; everything here extends it. Each line is independent and
# resumable; on Colab run the blocks in order across sessions. SEEDS and SPLITS are fixed.
set -euo pipefail
export PYTHONPATH=src
SEEDS="0 1 2"
B="python -m vibspec.train_s2s --config configs/expB_repr.yaml"
A="python -m vibspec.train_clip --config configs/expA_clip.yaml"

# ---------------- Experiment B: representation map (scaffold split primary, random secondary)
for split in scaffold random; do for mod in raman ir; do for s in $SEEDS; do
  common="split=$split modality=$mod seed=$s"
  $B $common model.family=knn run_tag=knn
  for r in 0 1 2 3; do $B $common model.family=ecfp_mlp model.feats=ecfp$r run_tag=ecfp$r; done
  for L in 1 2 3 4 6; do $B $common model.family=gine model.gine_layers=$L run_tag=gine_L$L; done
  $B $common model.family=gine model.gine_layers=4 model.feats=ecfp2 run_tag=gine_L4_ecfp2   # Mol2Raman-like
  # each ChemBERTa run with tta=10 also yields its TTA predictor and the invariance probe
  $B $common model.smiles_mode=canonical  model.tta=10 run_tag=cb_canon
  $B $common model.smiles_mode=randomized model.tta=10 run_tag=cb_rand
  for f in ecfp1 ecfp2 ecfp3 rdkit; do $B $common model.smiles_mode=canonical model.feats=$f model.tta=0 run_tag=cb_canon_$f; done
  $B $common model.smiles_mode=randomized model.feats=ecfp2 model.tta=10 run_tag=cb_rand_ecfp2
done; done; done
# replication on the Mol2Raman DFT set (Raman only; requires data/mol2raman_grid4.npz)
if [ -f data/mol2raman_grid4.npz ]; then for s in $SEEDS; do
  c="data=data/mol2raman_grid4.npz split_dir=data/splits_m2r split=scaffold modality=raman seed=$s"
  $B $c model.family=gine model.gine_layers=4 run_tag=m2r_gine_L4
  $B $c model.smiles_mode=canonical model.tta=10 run_tag=m2r_cb_canon
  $B $c model.smiles_mode=randomized model.tta=10 run_tag=m2r_cb_rand
  $B $c model.smiles_mode=canonical model.feats=ecfp2 model.tta=0 run_tag=m2r_cb_canon_ecfp2
done; fi
# adaptation regime x data size (scaffold, Raman): LoRA vs full vs frozen
for frac in 0.01 0.1 1.0; do for ad in lora full frozen; do for s in $SEEDS; do
  lr=5e-4; [ "$ad" = full ] && lr=5e-5
  $B split=scaffold modality=raman seed=$s train_fraction=$frac model.adapt=$ad train.lr_mol=$lr model.tta=0 run_tag=cb_${ad}_f${frac}
done; done; done

# ---------------- Experiments A + C: contrastive alignment and spectral-token ablations
for s in $SEEDS; do
  $A seed=$s name=main                                                     # physical PE + MSM + aug + LoRA
  $A seed=$s name=pe_index    model.pe=index
  $A seed=$s name=pe_learned  model.pe=learned
  $A seed=$s name=no_msm      train.lambda_msm=0
  $A seed=$s name=msm_pre     train.lambda_msm=0 train.msm_pretrain_epochs=10
  $A seed=$s name=no_physaug  train.phys_aug=false
  $A seed=$s name=full_ft     model.adapt=full train.lr_mol=5e-5
  $A seed=$s name=frozen      model.adapt=frozen
  $A seed=$s name=main_random split=random
done
# DFT -> experiment (requires data/nist_ir_exp.npz from scripts/fetch_nist_ir.py)
[ -f data/nist_ir_exp.npz ] && for s in $SEEDS; do $A seed=$s name=main_exp exp_data=data/nist_ir_exp.npz; done

# ---------------- Experiment E: RamanBench (frozen spectral encoder as featuriser)
python -m vibspec.ramanbench_eval --checkpoint results/expA/main_scaffold_s0/model_state.pt \
       --config configs/expA_clip.yaml --results_dir results/ramanbench/ours

python -m vibspec.report --results results --out results/summary
