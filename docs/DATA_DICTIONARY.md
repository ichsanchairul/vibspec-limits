# Data dictionary

## Prepared spectra (`data/*.npz`, written by scripts/prepare_data.py)
| Key | Shape / type | Meaning |
|---|---|---|
| smiles | [N] str | RDKit canonical isomeric SMILES |
| grid | [875] float64 | bin centres, cm^-1 (502, 506, ..., 3998); 4 cm^-1 bins over 500-4000 cm^-1 |
| ir | [N, 875] float16/32 | IR intensity, area-preserving binned, max-normalised; NaN = not measured (experimental only) |
| raman | [N, 875] float16 | Raman activity, binned, max-normalised |
| source | str | provenance (dataset, level of theory, broadening) |
| nist_id, state | [N] str | NIST WebBook ID and phase (experimental set only) |

## Splits (`data/splits/split_<kind>_s<seed>.npz`)
`train`, `val`, `test`: integer row indices into the prepared npz. `kind` is scaffold or random, and `seed` is 0, 1 or 2.

## Run outputs (`results/<exp>/<run>/`)
| File | Content |
|---|---|
| results.json | config, training history, parameter counts, test metrics, conformal results, compute log |
| per_molecule.npz | test_idx, novelty (max Tanimoto to train), per-molecule SIS/cosine/F1/region SIS |
| per_molecule_tta.npz | same, for test-time-augmented predictions (ChemBERTa runs with tta > 0) |
| per_mol_inconsistency.npy | mean SID between random-SMILES predictions and their mean |
| pred_test.npy | predicted area-normalised spectra on the canonical grid |
| per_query_ranks.npz | retrieval rank of the true molecule for every query (Experiment A) |
| model_state.pt | best (validation) weights |
