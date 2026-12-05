# vibspec-limits
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24870369.svg)](https://doi.org/10.5281/zenodo.24870369)

Code, data and analysis for a study of why graph neural networks predict vibrational (IR and Raman) spectra better than a SMILES chemical language model, and of cross-modal spectrum–structure retrieval with calibrated (conformal) candidate sets.

What the code does:

* **Representation map.** A pre-specified factorial comparison on Bemis–Murcko scaffold splits of DFT Raman spectra (Mol2Raman, three seeds), with a replication arm on QM9S Raman and IR spectra: LoRA-adapted ChemBERTa-2 against GINE, ECFP-MLP and Tanimoto kNN, with an invariance arm (randomized SMILES, test-time augmentation) and a locality arm (ECFP counts added to the language model). Every effect is resolved into skeletal (R1), multiple-bond (R2) and X–H (R3) regions.
* **Contrastive SMILES–spectrum alignment** (QM9S) with a spectral transformer whose tokens carry a Fourier code of their physical wavenumber, masked spectral modelling and a range-truncation test.
* **Split-conformal** retrieval sets and conformal bounds on predicted spectra, by structural-novelty stratum, with a post hoc calibration-split study.

Seed 0 of every comparison ran on two CPU cores without a GPU; the other seeds and the extension arms ran on the free tier of Google Colab (T4 GPU) with the same code and configurations. Hypotheses, metrics and decision rules are fixed in [`docs/PROTOCOL.md`](docs/PROTOCOL.md); every later change, and which cells are exploratory, is logged in [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md).

## Data-integrity notes (read before reusing QM9S or Mol2Raman)

* **QM9S.** The broadened IR/Raman tables distributed with QM9S are not in the order of the per-molecule records (rows 1–18 match; later rows do not), so they cannot be paired with SMILES by row number. This repository recomputes every spectrum from each record's Hessian, atomic polar tensors and polarizability derivatives (`scripts/qm9s_from_hessian.py`; scale 0.965; Lorentzian FWHM 15 cm⁻¹ IR, 10 cm⁻¹ Raman). The check is in `results/qm9s_pairing_check.json`.
* **Mol2Raman.** The deposited spectra are near-stick; they are broadened with a 10 cm⁻¹ Lorentzian before binning (`scripts/prepare_data.py mol2raman --fwhm 10`).

## Layout

```
src/vibspec/
  spectra.py         grids, Lorentzian broadening, area-preserving binning, physics augmentation,
                     wavenumber-window tokenizer (explicit physical centres)
  harmonic.py        normal modes, IR intensities and Raman activities from QM9S records
  chem.py            canonical/randomized SMILES, Bemis-Murcko scaffold split, ECFP counts,
                     RDKit descriptors, heavy-atom graphs, Tanimoto kNN baseline
  models.py          ChemBERTa + LoRA/full/frozen, spectral transformer (physical/index/learned PE,
                     MSM head), GINE (plain PyTorch), spectrum head, CLIP projector, InfoNCE, SID
  data.py            raw-file readers, toy generator (tests only), PyTorch datasets
  metrics.py         SIS, cosine, peak F1, region-wise SIS, retrieval ranks, formula masks
  conformal.py       split CP: threshold and APS retrieval sets, Mondrian, SIS bound, functional bands
  stats.py           bootstrap CIs, paired Wilcoxon, rank-biserial, Holm; seed-stratified pooling
  train_s2s.py       spectrum prediction (representation map)
  train_clip.py      alignment, retrieval, truncation and conformal sets
  ramanbench_eval.py frozen spectral encoder under RamanBench's protocol (not run in the study)
  report.py          paired tests and gap-closure fractions (single seed and pooled over seeds)
configs/             expB_cpu.yaml, expA_cpu.yaml (seed-0 CPU runs); expB_repr.yaml, expA_clip.yaml (protocol)
scripts/             00_download.sh, 01_prepare.sh, qm9s_from_hessian.py, prepare_data.py   data
                     run_cpu_core.sh, run_cpu_core_q2.sh, run_cpu_expA.sh, run_all.sh       training
                     multiseed_analysis.py        pools the seeds; GPU arms; hardware check
                     conformal_split_study*.py    post hoc calibration-split study
                     unseen_environments.py       post hoc count of unseen local environments
                     test_similarity.py           test similarity matrices from saved weights
                     values/values_multiseed.py   every reported number, from the run outputs
notebooks/           colab_run_all.ipynb (all GPU runs)
splits/              cached scaffold-split indices (seed 0)
results/             run outputs and analysis results; see results/README.md
tests/               unit tests (conformal guarantee, metrics, splits, tokenizer, pooled statistics)
docs/                PROTOCOL.md, DEVIATIONS.md, DATA_DICTIONARY.md, COMPUTE.md
```

## Reproduce

Seed 0 on two CPU cores (about 10 h):

```bash
pip install -r requirements.txt && export PYTHONPATH=src
pytest -q tests
bash scripts/00_download.sh && bash scripts/01_prepare.sh       # about 4.6 GB; about 45 min
bash scripts/run_cpu_core.sh                                     # representation map
bash scripts/run_cpu_expA.sh                                     # alignment + conformal sets
```

Seeds 1 and 2, the exploratory radius-1/radius-3 cells, the QM9S arm and the full-scale alignment run: `notebooks/colab_run_all.ipynb` on a free T4 GPU. Then pool the seeds and regenerate the reported numbers:

```bash
python scripts/multiseed_analysis.py --results results --out results/multiseed.json
python scripts/unseen_environments.py --cache data --results results --out results/unseen_environments.json
python scripts/values/values_multiseed.py --results results --cache data --out results/values.json
```

Every reported number is read from the run outputs by `scripts/values/values_multiseed.py`; none is typed by hand. The configuration files use paths relative to the repository root (`data/`, `results/`); the ChemBERTa backbone is `DeepChem/ChemBERTa-77M-MLM` (revision ed8a537).

## Data

QM9S is available from figshare (DOI: 10.6084/m9.figshare.24235333; CC BY 4.0) and Mol2Raman from Zenodo (DOI: 10.5281/zenodo.15391264). The processed spectra are not redistributed; `scripts/00_download.sh` and `scripts/01_prepare.sh` regenerate them deterministically.

## Licence

MIT (see `LICENSE`). Please cite this repository with the metadata in `CITATION.cff`.
