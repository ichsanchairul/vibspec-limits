# Pre-specified study protocol

**Study:** *Invariance or Locality? Representation Limits of Chemical Language Models for Vibrational Spectra*
**Protocol version:** 1.0 (frozen before any run on real data). **Author:** Chairul Ichsan (Chem2RG, UIN Raden Fatah Palembang).

This document fixes the questions, data, splits, models, metrics, statistics and decision
rules *before* results exist. Deviations must be logged in `docs/DEVIATIONS.md` with a reason.
Everything below is implemented in `src/vibspec`, and `scripts/run_all.sh` executes it.

---

## 1. Position relative to prior work (why this is not "another CLIP model")

| Prior work | What it already shows | What it leaves open |
|---|---|---|
| Vib2Mol (Lu et al., arXiv 2503.07014) | A SMILES transformer trained from scratch and aligned to IR/Raman by contrastive learning; Recall@1 ≈ 97–98 % on QM9S with formula; SDBS/NIST fine-tuning | No pretrained chemical LM; no PEFT; random splits; no uncertainty |
| VibraCLIP (Rocabert-Oriols et al., *Digital Discovery* 2025, 4, 3818) | Graph + IR + Raman tri-modal CLIP on QM9S; light fine-tuning from theory to experiment | Graph encoder only; no account of *why* representations differ |
| MolSpectra (Wang et al., ICLR 2025) | SpecFormer with masked patch reconstruction + contrastive alignment to a 3D encoder | Index-based patches; spectra serve 3D property pre-training, not retrieval or prediction |
| Mol2Raman (Sorrentino et al., *Digital Discovery* 2026, 5, 161) | GINE + fingerprints predict DFT Raman (BP86/def2-SVP, 31,776 molecules) better than Chemprop and Tanimoto kNN | **Random 80/10/10 split only**; no sequence-model comparison; no ablation of why GINE wins |
| Chemprop-IR (McGill et al., *JCIM* 2021, 61, 2594) | D-MPNN + SID loss for IR | No sequence models; no scaffold-level analysis |
| RamanBench (Koddenbrock et al., arXiv 2605.02003) | 74 datasets; spectrum→label tasks; tabular foundation models lead | Every model trained from scratch per task; no structure-grounded pre-training |
| Physics-aware Raman SSL (Davalas et al., arXiv 2610.23955) | SSL on about 0.8 M mostly experimental spectra (masked + Voigt + denoising) | No molecular structure, no DFT spectra, not run on RamanBench |

**Main contribution (primary):** a controlled, pre-specified *representation map*. It locates
where, in which spectral region, and for which reason graph networks beat SMILES language
models at predicting vibrational spectra on a scaffold split. **Secondary contributions:**
(i) calibrated, coverage-guaranteed retrieval sets, and what happens to them under
scaffold and DFT→experiment shift; (ii) a wavenumber-anchored spectral tokeniser,
tested directly on instruments with a truncated spectral range; (iii) an evidence-based
account of LoRA versus full fine-tuning versus a frozen backbone across data sizes.
Contrastive alignment and masked spectral modelling are the *platform*. They are not
claimed as novel in themselves.

## 2. Research questions and hypotheses

**RQ1 (representation map).** On a Bemis–Murcko scaffold split of QM9S, does a GNN (GINE)
predict Raman/IR spectra better than LoRA-adapted ChemBERTa, and if so, why?

* **H-gap.** SIS(GINE_ref) − SIS(ChemBERTa-canonical) > 0, where GINE_ref is the GINE depth chosen on
  **validation** SIS.
* **H-inv (invariance).** If the gap comes from permutation/topological invariance, then
  making the sequence model approximately invariant (randomized-SMILES training plus
  10-fold test-time augmentation, TTA) closes most of it. Operationally, the closure fraction
  C_inv = ΔSIS(rand+TTA − canon) / gap has a 95 % CI whose lower bound is ≥ 0.5.
  Supporting evidence: per-molecule SMILES inconsistency (mean SID between predictions from
  different SMILES of one molecule) correlates positively with error.
* **H-loc (local environment).** If the gap comes from explicit local chemical environments,
  then concatenating ECFP counts of radius r to the ChemBERTa embedding closes it, with
  closure increasing in r. The GINE depth curve should also saturate at small L (≤ 2).
* **Band-resolved prediction (physics).** Localised group modes (R2 multiple-bond stretches,
  1500–2500 cm⁻¹, and R3 X–H stretches, 2500–4000 cm⁻¹) depend mainly on the first- and
  second-neighbour environment. Delocalised skeletal modes (R1, 500–1500 cm⁻¹) depend on
  global topology. H-loc therefore predicts the largest closure in R2/R3, and H-inv the
  largest in R1.

The hypotheses are not mutually exclusive. The outcome is reported as a 2-D map of closure
fractions (factor × region) with CIs, not as a winner.

**RQ2 (alignment and retrieval).** Does LoRA-ChemBERTa ↔ spectrum alignment support accurate
retrieval on a scaffold split? We report Recall@k and MRR (test library, full QM9S library,
and formula-constrained), compared across adaptation regimes (LoRA / full / frozen) and
against published numbers as context only (different splits).

**RQ3 (spectral tokens).** (a) Does a wavenumber-anchored (physical Fourier) position encoding
beat index and learned encodings? (b) When the input covers only part of the range
(fingerprint-only 500–1800 cm⁻¹; no X–H region 500–2600 cm⁻¹), does dropping the unmeasured
windows, which only a physical encoding permits, beat zero-filling? (c) Does masked spectral
modelling (joint λ = 0.5, or pre-training then CLIP) help?

**RQ4 (uncertainty).** Do split-conformal retrieval sets (threshold and APS) and spectral
bands keep nominal coverage (1 − α, α ∈ {0.10, 0.05}) under a scaffold split? How much
coverage is lost (i) for structurally novel molecules (max Tanimoto to train < 0.4) and
(ii) on experimental spectra? Do Mondrian (novelty-conditional) calibration or a small
experimental calibration set restore it?

**RQ5 (transfer).** Does the DFT-trained, structure-aligned spectral encoder, used frozen as a
featuriser under RamanBench's own protocol, rank above PLS and the Raman-specific
architectures on the leaderboard? (Exploratory. A negative result will be reported.)

## 3. Data

| Source | Use | Size | Level / nature | Licence |
|---|---|---|---|---|
| QM9S (Zou et al., *Nat. Comput. Sci.* 2023) | RQ1–RQ4 primary | 133,885 molecules (≤ 9 heavy atoms; C, H, O, N, F) | B3LYP/def-TZVP harmonic IR and Raman, authors' broadening | CC BY 4.0 |
| Mol2Raman DFT set (Zenodo 10.5281/zenodo.15391264) | RQ1 replication on a second level of theory | 31,776 molecules | BP86/def2-SVP Raman, 500–3500 cm⁻¹ | per record |
| NIST WebBook IR (gas phase preferred) | RQ2/RQ4 DFT→experiment | expected 10²–10³ QM9S molecules | experimental | not redistributed; IDs and script only |
| RamanBench v1 | RQ5 | 135 tasks | experimental Raman | per dataset (mostly CC BY 4.0) |

**Pre-processing.** Spectra are binned (area-preserving) onto 500–4000 cm⁻¹ at 4 cm⁻¹ (875 bins).
Prediction targets are area-normalised; encoder inputs are max-normalised. SMILES are RDKit-
canonicalised; unparsable entries are dropped and counted. Molecules with experimental
spectra are forced into the test split *before* training (no leakage).

## 4. Splits and seeds

* **Primary:** balanced Bemis–Murcko scaffold split (80/10/10), seeds {0, 1, 2}. The split is
  computed once per seed and cached (`data/splits`), so every model sees identical molecules.
  QM9's acyclic molecules share the empty scaffold. That group is larger than half the test
  set, so it is assigned to training; the test set is therefore all cyclic. This is reported.
* **Secondary:** random split (80/10/10), same seeds, to quantify how much a random split
  inflates scores (relevant to Mol2Raman's protocol).
* **Conformal:** the test set is divided 50/50 into calibration and evaluation by **whole
  scaffold groups**, so no scaffold appears in both parts.
* **Novelty strata:** maximum Morgan(r = 2, 2048) Tanimoto similarity of each test molecule to
  the training set: < 0.4, 0.4–0.6, ≥ 0.6.

## 5. Models (Experiment B unless stated)

All families share the spectrum head (2 × 1024 MLP, softplus, area-normalised), the SID loss,
AdamW, cosine schedule, early stopping on validation SIS (patience 10), batch 128 and ≤ 60 epochs.

| Family | Variants (factor levels) |
|---|---|
| ChemBERTa-77M-MLM (3 layers, d = 384) | adaptation {LoRA r = 8 on q, k, v, dense; full; frozen}; SMILES {canonical, randomized}; TTA {off, K = 10}; explicit features {none, ECFP r = 1/2/3 counts, RDKit 2D descriptors} |
| GINE (plain PyTorch) | depth L ∈ {1, 2, 3, 4, 6}; ± ECFP2 counts (Mol2Raman-like) |
| ECFP-MLP | r ∈ {0, 1, 2, 3} (local environment only, no learned topology) |
| Tanimoto kNN | k = 10, RDKit path fingerprint (Mol2Raman's baseline) |

Adaptation × data size: training fraction ∈ {1 %, 10 %, 100 %} for LoRA / full / frozen.

**Experiment A/C (alignment).** ChemBERTa-LoRA (mean pooling) and the spectral transformer
(20 cm⁻¹ windows × 5 points; d = 256, 4 layers, 8 heads; pooled = [CLS; mean; band-weighted
mean]) each feed a projector (Linear–BatchNorm–GELU–Linear) into a 256-d L2-normalised space.
Training uses symmetric InfoNCE with a learnable temperature, + λ·MSM (30 % span masking,
spans of 2–6 windows), physics-informed augmentation (frequency scaling 0.95–1.00, extra
Lorentzian broadening ≤ 15 cm⁻¹, smooth intensity jitter, fluorescence-like baseline for Raman,
noise SNR 20–200) and randomized-SMILES augmentation. Each item shows IR+Raman (p = 0.5),
IR only (0.25) or Raman only (0.25). Model selection uses validation Recall@1.
Ablations: PE {physical, index, learned}; MSM {joint, none, pre-train}; physics augmentation
{on, off}; adaptation {LoRA, full, frozen}; split {scaffold, random}.

## 6. Metrics

* **Spectra:** SIS = 1/(1 + SID) (McGill et al. 2021), cosine, peak F1 at ±10/15/20 cm⁻¹
  (prominence ≥ 5 % of maximum, greedy one-to-one matching), and region-wise SIS (R1/R2/R3,
  renormalised within the region).
* **Retrieval:** Recall@1/5/10, MRR and median rank, for three candidate libraries.
* **Conformal:** empirical coverage and mean/median set size (retrieval); coverage of the
  SIS lower bound and of the simultaneous band, plus mean band width (spectra); all
  overall, by novelty stratum and by domain.
* **Invariance:** mean SID of each randomized-SMILES prediction to the TTA mean.
* **Compute:** wall-clock, peak RAM/VRAM, trainable and total parameters, device.

## 7. Statistical analysis

* The unit of analysis is the molecule. Per-molecule scores are averaged over the three seeds,
  and models are compared **paired** on identical test molecules.
* For each contrast: mean difference with a 2,000-resample bootstrap 95 % CI, a Wilcoxon
  signed-rank p value, and the rank-biserial effect size. Holm–Bonferroni correction across
  all contrasts in a family (one family per split × modality).
* Seed variability is reported as the mean ± SD of seed-level means.
* **Smallest effect size of interest:** |ΔSIS| ≥ max(0.01, 2 × seed SD). Differences below it
  are called "no practical difference" even when significant.
* The reference GNN depth and every hyper-parameter are chosen on validation data, never on
  test data.

## 8. Decision rules for RQ1 (written before results)

| Observation | Conclusion |
|---|---|
| CI(gap) includes 0, or the absolute gap is below the SESOI | No GNN advantage on this split; the map then describes parity |
| C_inv lower CI ≥ 0.5 **and** C_loc(r = 2) upper CI < 0.5 | Gap attributed mainly to invariance |
| C_loc(r = 2) lower CI ≥ 0.5 **and** C_inv upper CI < 0.5 | Gap attributed mainly to local-environment encoding |
| Both ≥ 0.5 | Redundant explanations: either remedy suffices |
| Neither ≥ 0.5 | Neither factor explains the gap; residual attributed to learned topology beyond r = 3 / L = 6 |
| Region pattern opposite to Section 2 | Reported explicitly as evidence against the physical rationale |

## 9. Threats to validity (to be discussed in the paper)

QM9 contains only small molecules (≤ 9 heavy atoms), so long-range effects are
under-represented. QM9S spectra are harmonic, single-conformer and gas-phase. NIST spectra
are mostly gas-phase, so the measured DFT→experiment gap is a *lower bound* for
condensed-phase Raman. The scaffold split leaves acyclic molecules in training.
Experimental Raman for small organics lacks an openly redistributable bulk source (SDBS
terms forbid bulk download), so the Raman DFT→experiment arm is optional and small.
RamanBench tasks are far from the QM9S domain.

## 10. Out of scope for this paper

The "Digital Twin of chemistry" loop (raw spectra → representations → autonomous decisions) is
the long-term motivation. It is mentioned in the Outlook only and is **not** claimed as a result.
