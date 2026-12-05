# Compute

Each run writes wall-clock time, peak RAM, device and thread count to `results.json["compute"]`; the compute table of the study
is generated from those logs.

## Seed 0 (CPU)
A cloud virtual machine with two x86-64 cores and 7.6 GB of RAM, no GPU (PyTorch 2.15.0). Summed
wall-clock time: 7.2 h for the representation map (Experiment B, 10 runs) and 3.2 h for the
contrastive models (Experiments A and C, 2 runs). Up to three jobs shared the two cores, so per-run
times are upper bounds for a dedicated machine. Lessons for small CPUs:

* run each job with one thread (`VIBSPEC_THREADS=1`) and two jobs side by side: two-thread jobs
  that share two cores slowed down several-fold;
* the spectral transformer needs activation checkpointing (`model.grad_checkpoint: true`) to train
  with a batch of 256 in 7.6 GB.

## Seeds 1 and 2 and the extension arms (GPU)
The free tier of Google Colaboratory with one Tesla T4 (16 GB) and about 12 GB of host memory (PyTorch
2.14.1), `notebooks/colab_run_all.ipynb`:

* representation map on Mol2Raman, seeds 1 and 2: 20 runs, 0.6 h in total;
* exploratory ChemBERTa + ECFP counts of radius 1 and 3, seeds 0–2, and the GPU retraining of the
  seed-0 baseline (hardware check): 7 runs, about 0.3 h;
* contrastive models, paper configuration, seeds 1 and 2: 4 runs of 5–6 min each;
* QM9S arm (all 129,734 molecules, ≤ 60 epochs): 6.6 h (Raman) and 7.2 h (IR), 12 runs each;
* full-scale contrastive model (protocol configuration, 30 epochs): several hours of training (not
  logged; see `docs/DEVIATIONS.md`), 9 min of evaluation from the saved weights.

Free-tier sessions disconnect after inactivity and have daily GPU limits; keep `results/` on Google Drive
(notebook cell 2) so that finished runs survive.

The ChemBERTa-77M-MLM backbone has 3 layers, hidden size 384 and about 3.4 M parameters; LoRA (r = 8 on
query/key/value/dense) trains 114,432 parameters (3.37% of the backbone).
