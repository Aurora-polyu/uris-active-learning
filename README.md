# uris-active-learning

**Uncertainty-Guided Active Learning for 2D Hybrid Perovskite Organic Spacer Frontier Orbitals**

`uris-active-learning` is a reproducible Python workflow evaluating whether **uncertainty-guided Gaussian Process Regression (GPR)** using the SMILES Subsequence String Kernel ([FlowMO](https://github.com/Ryan-Rhys/FlowMO)) reduces the labelled-data requirement for predicting DFT HOMO and LUMO energies of organic spacers in two-dimensional (2D) hybrid perovskites.

The study uses the 3,239 organic-spacer dataset from [Lyu et al. (2026)](https://doi.org/10.1126/sciadv.aeb4144) (pinned via the read-only git submodule [`yongxinlyu/inverse-design-2d-perovskites`](https://github.com/yongxinlyu/inverse-design-2d-perovskites) at commit `18aff85`). Raw upstream CSVs are not duplicated in `data/raw/` (see [data/raw/README.md](data/raw/README.md)).

> **Protocols & Technical Records**: This repository is a completed retrospective research record. For frozen experimental contracts, validation checks, and HPC execution logs, see [docs/AL_v1_protocol.md](docs/AL_v1_protocol.md), [docs/ucaic_run_plan.md](docs/ucaic_run_plan.md), [docs/database_validation.md](docs/database_validation.md), and [docs/flowmo_windows_compatibility.md](docs/flowmo_windows_compatibility.md).

---

## Motivation

Screening organic spacers for 2D hybrid perovskites requires frontier-orbital energies (HOMO and LUMO) across thousands of candidate molecules, yet three practical pitfalls frequently obscure active-learning benchmarks in materials ML:

1. **Label acquisition cost**: First-principles HOMO/LUMO calculations scale poorly across expanded chemical spaces, motivating pool-based active learning that prioritizes high-uncertainty molecules.
2. **Noise in single-seed benchmarks**: A single active-learning trajectory is highly sensitive to its initial seed—as confirmed by our own single-repetition pipeline check (`AL-v1`), which cannot support a directional claim on its own and requires paired repeated initializations on a frozen test set.
3. **Mean error hides reliability**: Mean RMSE alone misses run-to-run stability, predictive-interval calibration, and catastrophic worst-case test errors that govern whether a surrogate model can be trusted for downstream screening.

This project implements a strictly audited, reproducible benchmark comparing uncertainty-guided active learning (`AL`) against paired random sampling across **10 independent initializations** on a fixed 648-molecule held-out test set.

---

## Key Findings

### 1. Paired Learning Curves: Lower Mean RMSE, 2–3× Smaller Variance, and Calibrated Coverage

Across 10 paired repetitions starting from shared 64-molecule initial sets (batch size 64, budgets 64 / 128 / 192 / 256), uncertainty-guided AL outperforms random sampling in mean HOMO and LUMO RMSE at every acquired budget while cutting across-repetition standard deviation by **2.0–2.9×** and maintaining empirical 95% predictive coverage right on the nominal 95% target:

| Labels | Strategy | HOMO RMSE (eV) | LUMO RMSE (eV) | Derived Gap RMSE (eV) | HOMO 95% Cov. | LUMO 95% Cov. |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 64 | Shared initial set | 0.436 ± 0.083 | 0.450 ± 0.098 | 0.401 ± 0.042 | 88.8% ± 6.0% | 91.3% ± 2.3% |
| 128 | **AL** | **0.289 ± 0.021** | **0.278 ± 0.027** | 0.376 ± 0.040 | **95.2% ± 3.1%** | **96.0% ± 2.5%** |
| 128 | Random | 0.310 ± 0.029 | 0.322 ± 0.045 | **0.346 ± 0.029** | 89.6% ± 4.6% | 92.3% ± 1.6% |
| 192 | **AL** | **0.256 ± 0.018** | **0.255 ± 0.018** | 0.341 ± 0.028 | **94.4% ± 2.8%** | **94.7% ± 2.3%** |
| 192 | Random | 0.266 ± 0.031 | 0.279 ± 0.040 | **0.320 ± 0.026** | 91.5% ± 5.4% | 92.1% ± 3.1% |
| 256 | **AL** | **0.228 ± 0.011** | **0.230 ± 0.015** | 0.311 ± 0.025 | **95.4% ± 3.0%** | **95.7% ± 1.8%** |
| 256 | Random | 0.245 ± 0.033 | 0.244 ± 0.030 | **0.302 ± 0.025** | 91.9% ± 5.9% | 94.0% ± 1.1% |

At 256 labels, AL reduces mean RMSE by **7.1%** (HOMO) and **5.9%** (LUMO) while shrinking run-to-run SD from `0.033 → 0.011 eV` (HOMO) and `0.030 → 0.015 eV` (LUMO). By contrast, because HOMO and LUMO are fit by independent GPR models without cross-target covariance, the derived molecular gap (`LUMO - HOMO`) shows no accuracy advantage for AL (`0.311` vs. `0.302 eV`).

![Active learning vs. random sampling learning curves and 95% coverage across 10 paired repetitions](outputs/figures/fig1_learning_curves.png)

*Data & vector output: [summary.csv](outputs/al_rep_summary/20261115T111846Z/summary.csv) · [per_rep.csv](outputs/al_rep_summary/20261115T111846Z/per_rep.csv) · [fig1_learning_curves.pdf](outputs/figures/fig1_learning_curves.pdf)*

---

### 2. Accuracy, Uncertainty Calibration, and Tail-Error Suppression at 256 Labels

Inspecting the full 648-molecule test-error distribution at 256 labels reveals where AL's gain actually comes from—dramatic suppression of extreme tail errors rather than uniform reduction in typical (median/MAE) error:

| Target | Strategy | $R^2$ | MAE (eV) | RMSE (eV) | P95 \|err\| (eV) | P99 \|err\| (eV) | Max \|err\| (eV) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HOMO | **AL** | **0.977** | **0.179 ± 0.008** | **0.228 ± 0.011** | **0.453 ± 0.031** | **0.620 ± 0.052** | **0.811 ± 0.068** |
| HOMO | Random | 0.973 | 0.181 ± 0.020 | 0.245 ± 0.033 | 0.495 ± 0.064 | 0.748 ± 0.159 | 1.176 ± 0.360 |
| LUMO | **AL** | **0.961** | 0.178 ± 0.014 | **0.230 ± 0.015** | **0.457 ± 0.033** | **0.649 ± 0.053** | **0.942 ± 0.096** |
| LUMO | Random | 0.955 | **0.167 ± 0.012** | 0.244 ± 0.030 | 0.476 ± 0.037 | 0.853 ± 0.227 | 1.604 ± 0.536 |

- **Worst-case errors collapse**: Mean maximum test error drops by **31%** for HOMO (`1.18 → 0.81 eV`) and **41%** for LUMO (`1.60 → 0.94 eV`), with **5× smaller variance** across repetitions.
- **Better tail calibration**: Under random sampling, unqueried outlier molecules cause systematic under-coverage at the 95% confidence level (`91.9%` HOMO, `94.0%` LUMO); AL eliminates these high-error outliers and lands cleanly on nominal 95% coverage (`95.4%` / `95.7%`).

![Prediction parity, Gaussian uncertainty calibration, and tail-error suppression at 256 labels](outputs/figures/fig2_parity_calibration.png)

*Vector output: [fig2_parity_calibration.pdf](outputs/figures/fig2_parity_calibration.pdf)*

---

### 3. Mechanism: Boundary Exploration and Uncertainty Depletion

Analyzing the 1,920 acquired selections across all 10 repetitions (192 post-initial queries per run) explains *why* AL reduces RMSE and worst-case error while leaving MAE nearly unchanged:

| Subset (Post-Initial Acquisitions) | Unique Molecules | Chosen in ≥5/10 Runs | HOMO SD (eV) | LUMO SD (eV) | Median Distance from Pool Center |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full candidate pool | 2,591 | — | 1.50 | 1.16 | 0.93 σ |
| Random sampling (10 × 192 picks) | 1,376 / 1,920 | 1 | 1.50 (+0%) | 1.17 (+1%) | 0.94 σ |
| **Active learning (10 × 192 picks)** | **665 / 1,920** | **139** | **2.18 (+46%)** | **1.79 (+55%)** | **1.55 σ** |

- **Consistent boundary targeting**: Starting from 10 completely independent initial sets, AL repeatedly converges on the same **139 high-uncertainty boundary molecules** (chosen in ≥5/10 runs, vs. 1 for random), expanding the sampled energy spread by **+46%** (HOMO SD) and **+55%** (LUMO SD) relative to the pool.
- **Rapid uncertainty depletion**: The mean joint acquisition score $\sqrt{\sigma_H^2 + \sigma_L^2}$ of the top-64 acquired batch drops **40%** across the three active-learning rounds (`0.85 → 0.71 → 0.51 eV`).

![Boundary exploration in HOMO-LUMO energy space and acquisition uncertainty depletion across rounds](outputs/figures/fig3_acquisition_exploration.png)

*Vector output: [fig3_acquisition_exploration.pdf](outputs/figures/fig3_acquisition_exploration.pdf)*

---

## Methodology

1. **Molecular Database & Fixed Split (`build_database.py`, `make_split.py`)**: Joins and validates all 3,239 organic spacers with RDKit (`0` parse failures, `0` duplicate canonical SMILES, `0` non-positive gaps) into `data/processed/uris_molecules_v1.csv`, then freezes a deterministic 80/20 split (`2,591` candidate pool / `648` fixed test, seed `20260907`).
2. **Modernized FlowMO SSK-GPR (`flowmo_gpr.py`, `patches/`)**: Ports FlowMO's SMILES Subsequence String Kernel (`GP.kernels.SSK`, commit `924a4a2`) from legacy Python 3.7 to Python 3.11 / TensorFlow 2.16.1 / GPflow 2.9.2 via a minimal two-fix compatibility patch (`patches/flowmo-gpflow-compatibility.patch`). Separate standardized GPR models are fit for HOMO and LUMO with warm starts from the previous round.
3. **Pool-Based Acquisition & Paired Replication (`run_al_v1.py`, `run_al_rep.py`)**: Ranks unlabelled pool molecules by joint latent standard deviation in eV,
   $$a(x) = \sqrt{\sigma_H^2(x) + \sigma_L^2(x)},$$
   acquiring top-64 batches (ties broken deterministically by numeric molecule ID). Pipeline integrity was first validated via a 256-molecule pilot (`HOMO RMSE 0.237 eV`, `LUMO RMSE 0.214 eV`), a single-repetition `AL-v1` check, and a Windows-to-HPC port check reproducing selections and final RMSE to 4 decimal places before running all 10 paired repetitions on Torque/PBS (`jobs/`).
4. **Aggregation & Publication Figures (`summarize_al_rep.py`, `plot_publication_figures.py`)**: Computes across-repetition summary statistics and generates the 300-DPI PNG and vector PDF figures directly from the archived CSV outputs.

---

## Quickstart

### 1. Clone and Install the Environment

Requires Python 3.11 (`requirements-flowmo.txt`; on older glibc 2.17 Linux clusters, use `requirements-flowmo-ucaic.txt`).

```bash
git clone --recurse-submodules https://github.com/Aurora-polyu/uris-active-learning.git
cd uris-active-learning

# Using venv + pip (or: uv venv --python 3.11 .venv-flowmo)
python3.11 -m venv .venv-flowmo
source .venv-flowmo/bin/activate  # Windows: .\.venv-flowmo\Scripts\Activate.ps1
python -m pip install -r requirements-flowmo.txt
```

### 2. Clone and Patch FlowMO

```bash
git clone https://github.com/Ryan-Rhys/FlowMO.git vendor/FlowMO
git -C vendor/FlowMO checkout 924a4a2ed87a0aaef713131d8f003f8658e7798e
git -C vendor/FlowMO apply ../../patches/flowmo-gpflow-compatibility.patch
python scripts/flowmo_compat_smoke.py
```

### 3. Run Tests, Experiments, and Figure Generation

```bash
# Contract and reproducibility tests
python -m unittest discover -s tests -v

# AL-v1 preflight check (no fitting) or full single-repetition run
python scripts/run_al_v1.py --preflight-only
python scripts/run_al_v1.py

# One replicated trajectory (rep 1..10, strategy AL or random)
python scripts/run_al_rep.py --rep 1 --strategy AL

# Summarize archived runs and regenerate publication figures (matplotlib + numpy + scipy)
python scripts/summarize_al_rep.py
python scripts/plot_publication_figures.py
```

### Optional: Rebuild `uris_molecules_v1.csv` from the Submodule

The two immutable upstream CSVs are pinned via `external/inverse-design-2d-perovskites/` rather than duplicated in `data/raw/`. To copy them and rebuild `data/processed/uris_molecules_v1.csv` with strict SHA-256 verification:

```bash
git submodule update --init --recursive
cp external/inverse-design-2d-perovskites/02-metadata/06-csv-files/01-organic-genome.csv data/raw/
cp external/inverse-design-2d-perovskites/02-metadata/06-csv-files/13-machine-learning-input-dataframe.csv data/raw/
python scripts/build_database.py --strict-input-hashes
```

---

## Repository Structure

```text
uris-active-learning/
├── README.md
├── LICENSE                                  # MIT License (code & documentation)
├── CITATION.cff                             # Citation metadata
├── requirements-flowmo.txt                  # Exact Python 3.11 / TF 2.16 / GPflow 2.9 lock
├── requirements-flowmo-ucaic.txt            # Relaxed lock for glibc 2.17 HPC clusters
├── external/
│   └── inverse-design-2d-perovskites/       # Pinned upstream reference submodule (commit 18aff85)
├── patches/
│   └── flowmo-gpflow-compatibility.patch    # Minimal FlowMO SSK patch for TF 2.16 / GPflow 2.9
├── data/
│   ├── raw/README.md                        # Instructions & SHA-256 checksums for upstream CSVs
│   ├── processed/uris_molecules_v1.csv      # Validated 3,239-molecule dataset
│   ├── splits/                              # Frozen pool (2,591), test (648), and pilot (256) IDs
│   └── active_learning/v1/                  # Frozen AL-v1 manifests, seed ledger, and configs
├── scripts/
│   ├── build_database.py                    # Raw CSV join, RDKit validation, and report generation
│   ├── make_split.py                        # Deterministic 80/20 split generator (seed 20260907)
│   ├── flowmo_compat_smoke.py               # Toy SMILES SSK-GPR compatibility smoke test
│   ├── flowmo_gpr.py                        # Shared SSK-GPR training, warm-start, and prediction logic
│   ├── run_flowmo_pilot_256.py              # Frozen 256-molecule pilot runner
│   ├── freeze_al_v1.py                      # One-time AL-v1 manifest freezer
│   ├── al_v1_common.py                      # AL-v1 reproducibility contracts & hash verification
│   ├── run_al_v1.py                         # Single-repetition AL-v1 pipeline validation runner
│   ├── run_al_rep.py                        # Paired replicated active-learning runner (reps 1..10)
│   ├── summarize_al_rep.py                  # Cross-repetition summary CSVs and lightweight SVGs
│   └── plot_publication_figures.py          # 300-DPI PNG and vector PDF figure generator
├── jobs/                                    # Torque/PBS submission scripts for HPC runs
├── docs/                                    # Protocols, validation report, compatibility & HPC notes
├── tests/                                   # Split, pilot, and AL-v1 reproducibility unit tests
└── outputs/
    ├── flowmo_pilot_256/                    # Frozen 256-molecule pilot results
    ├── al_v1/                               # Windows baseline & HPC port-check AL-v1 runs
    ├── al_rep/                              # All 20 completed paired runs (10 AL + 10 random)
    ├── al_rep_summary/                      # Aggregated summary CSVs across the 10 repetitions
    └── figures/                             # Publication-grade PNG/PDF figures embedded above
```

---

## Limitations

- **Independent HOMO and LUMO surrogates**: Fitting separate single-output GPR models does not capture cross-target correlation between HOMO and LUMO, so the derived molecular gap (`LUMO - HOMO`) shows no RMSE improvement under AL (`0.311` vs. `0.302 eV`). Multi-output GPR or direct gap modeling would be required to target gap error directly.
- **Retrospective DFT pool, not experimental crystal gaps**: All labels are calculated molecular orbital energies on a fixed 3,239-spacer library (`648` held-out test molecules). Isolated-molecule HOMO/LUMO alignment does not equate to experimental 2D hybrid perovskite band-edge alignment in crystals.
- **Greedy batch uncertainty without diversity penalty**: Acquisitions select the top 64 molecules simultaneously using pure latent uncertainty without batch-diversity repulsion (e.g., Kriging believer or determinantal sampling) or goal-directed acquisition (e.g., expected improvement for narrow-gap spacers).
- **Warm-start recovery on one random run**: Repetition 9 (`random`) encountered a saturated `match_decay = 1.0` parameter during the 192-label HOMO warm start and was completed with `--recover-match-decay` to preserve the finite optimizer state (documented in [docs/ucaic_run_plan.md](docs/ucaic_run_plan.md)).

---

## Licensing and Citation

- **Code & documentation**: [MIT License](LICENSE).
- **Upstream molecular dataset**: Yongxin Lyu et al., *"Fingerprinting Organic Molecules for the Inverse Design of Two-Dimensional Hybrid Perovskites with Target Energetics"*, *Science Advances* (2026), [DOI: 10.1126/sciadv.aeb4144](https://doi.org/10.1126/sciadv.aeb4144), [`yongxinlyu/inverse-design-2d-perovskites`](https://github.com/yongxinlyu/inverse-design-2d-perovskites).
- **FlowMO string-kernel GPR**: Ryan-Rhys Griffiths, Philippe Schwaller, and Alpha A. Lee, *"Gaussian Process Molecular Property Prediction with FlowMO"*, [arXiv:2010.01118](https://arxiv.org/abs/2010.01118), [`Ryan-Rhys/FlowMO`](https://github.com/Ryan-Rhys/FlowMO).
- **Citation**: See [CITATION.cff](CITATION.cff).
