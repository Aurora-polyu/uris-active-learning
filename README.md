# URIS Molecular Property Prediction

> **Status:** Completed retrospective study (archived research record).

## Project Goal

This project studies whether **uncertainty-guided Gaussian Process Regression (GPR)** can achieve a given HOMO/LUMO prediction accuracy using fewer labelled molecular samples than random sampling.

The study is a retrospective pool-based active-learning experiment using an existing molecular dataset of organic spacers for 2D hybrid perovskites.

## Dataset

Primary dataset: **3,239 organic spacers** from the Wu-group workflow, with calculated HOMO and LUMO energies.

- **Representation:** canonical SMILES
- **Targets:** HOMO energy, LUMO energy, and derived molecular gap (`LUMO - HOMO`)

### Raw-data provenance

The upstream reference repository is [Yongxin Lyu's `inverse-design-2d-perovskites`](https://github.com/yongxinlyu/inverse-design-2d-perovskites), pinned as a read-only git submodule at `external/inverse-design-2d-perovskites/` (commit [`18aff85574e4c1f5ff065f699f8e8fb92a6e7c60`](https://github.com/yongxinlyu/inverse-design-2d-perovskites/commit/18aff85574e4c1f5ff065f699f8e8fb92a6e7c60)).

The raw CSVs are not duplicated in `data/raw/`; copy them from `external/inverse-design-2d-perovskites/02-metadata/06-csv-files/` if rebuilding `data/processed/uris_molecules_v1.csv` (see [data/raw/README.md](data/raw/README.md)):

- `01-organic-genome.csv` — SHA-256 `8d8217346b7895fa1e606725c8b3921490241f461c4d33f352e8a62c55c50230`
- `13-machine-learning-input-dataframe.csv` — SHA-256 `2e833fdc0213cf239cab49ee2a4c0e185f090e9e1a40b15d7f3f6195e9ec87fd`

`scripts/build_database.py` records actual raw-file hashes in its validation report and warns on reference-hash mismatches by default. Pass `--strict-input-hashes` to enforce the frozen reference hashes.

## Method

1. Build and validate a clean molecular database (`data/processed/uris_molecules_v1.csv`).
2. Train separate GPR models for HOMO and LUMO using [FlowMO](https://github.com/Ryan-Rhys/FlowMO) with the SMILES Subsequence String Kernel (SSK).
3. Compare random sampling and uncertainty-guided active learning from shared initial sets.
4. Retrain after each 64-molecule acquisition batch (budgets 64 / 128 / 192 / 256) and evaluate on a fixed 648-molecule test set across 10 repeated initializations.

Primary acquisition score:

$$
a(x) = \sqrt{\sigma_H^2(x) + \sigma_L^2(x)}
$$

where the HOMO and LUMO latent uncertainties are on a comparable scale (eV).

## Results Summary

| Stage | Status | Record |
| --- | --- | --- |
| Molecular database v1 (3,239 molecules) | Built and validated | [Database validation](docs/database_validation.md) |
| Fixed 80/20 split (2,591 pool / 648 test, seed `20260907`) | Frozen | [Split protocol](docs/experiment_protocol_v1.md) |
| FlowMO SSK compatibility (Python 3.11, TensorFlow 2.16.1, GPflow 2.9.2) | Patched and smoke-tested | [Compatibility audit](docs/flowmo_windows_compatibility.md) |
| FlowMO 256-molecule pilot | Passed (HOMO RMSE 0.237 eV, LUMO RMSE 0.214 eV) | [Pilot protocol](docs/flowmo_pilot_256_protocol.md), [Pilot metrics](outputs/flowmo_pilot_256/20260928T033231Z_694753cc8226/metrics.json) |
| AL-v1 (single repetition, CPU, budgets 64/128/192/256) | Passed pipeline validation | [AL-v1 protocol](docs/AL_v1_protocol.md), [AL-v1 metrics](outputs/al_v1/20261005T053505Z_53982945f87e/metrics.csv) |
| HPC port check | Reproduced AL-v1 selections and final RMSE to 4 decimal places | [Port-check results](outputs/al_v1/20261114T090849Z_cc305f163ad5/metrics.csv) |
| Replicated active-learning experiment (10 paired repetitions) | Completed on 2026-11-15 | [HPC run plan](docs/ucaic_run_plan.md) |

### Replicated results (10 paired repetitions)

Across 10 paired repetitions on the fixed 648-molecule test set, uncertainty-guided active learning achieved lower mean RMSE, 2–3× smaller cross-repetition variance, tighter tail errors, and better-calibrated 95% predictive intervals than random sampling. At 256 labels:

- **HOMO RMSE:** `0.228 ± 0.011 eV` (AL) vs `0.245 ± 0.033 eV` (random) — **7.1% lower mean**, **2.9× smaller SD**, **31% lower max error** (`0.81` vs `1.18 eV`)
- **LUMO RMSE:** `0.230 ± 0.015 eV` (AL) vs `0.244 ± 0.030 eV` (random) — **5.9% lower mean**, **2.0× smaller SD**, **41% lower max error** (`0.94` vs `1.60 eV`)
- **95% predictive coverage:** `95.4%` (HOMO) / `95.7%` (LUMO) with AL vs `91.9%` / `94.0%` with random sampling
- **Derived gap (`LUMO - HOMO` from independent GPRs):** `0.311 ± 0.025 eV` (AL) vs `0.302 ± 0.025 eV` (random)

[Summary CSV](outputs/al_rep_summary/20261115T111846Z/summary.csv) · [Per-repetition CSV](outputs/al_rep_summary/20261115T111846Z/per_rep.csv) · Vector PDFs: [Fig. 1](outputs/figures/fig1_learning_curves.pdf) · [Fig. 2](outputs/figures/fig2_parity_calibration.pdf) · [Fig. 3](outputs/figures/fig3_acquisition_exploration.pdf)

#### Figure 1 — Paired learning curves and 95% interval coverage

![Active learning vs random sampling learning curves](outputs/figures/fig1_learning_curves.png)

#### Figure 2 — Prediction parity, uncertainty calibration, and tail-error suppression (256 labels)

![Prediction parity, uncertainty calibration, and tail-error suppression](outputs/figures/fig2_parity_calibration.png)

#### Figure 3 — Mechanism: boundary exploration in HOMO–LUMO space and uncertainty depletion

![Boundary exploration and acquisition uncertainty depletion](outputs/figures/fig3_acquisition_exploration.png)

### Single-repetition AL-v1 pipeline check

Test-set RMSE (eV) from a single shared 64-molecule initial set (pipeline validation only; conclusions rely on the 10-repetition study above):

| Labels | AL HOMO | Random HOMO | AL LUMO | Random LUMO |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 0.372 | 0.372 | 0.343 | 0.343 |
| 128 | 0.324 | 0.503 | 0.313 | 0.262 |
| 192 | 0.282 | 0.232 | 0.272 | 0.212 |
| 256 | 0.258 | 0.226 | 0.223 | 0.210 |

## Quickstart & Reproduction

### 1. Clone and set up the environment

```bash
git clone --recurse-submodules https://github.com/Aurora-polyu/uris-active-learning.git
cd uris-active-learning

python3.11 -m venv .venv-flowmo
source .venv-flowmo/bin/activate  # On Windows: .\.venv-flowmo\Scripts\Activate.ps1
python -m pip install -r requirements-flowmo.txt
```

On older Linux clusters (glibc 2.17), use `requirements-flowmo-ucaic.txt` instead of `requirements-flowmo.txt`.

### 2. Clone and patch FlowMO

```bash
git clone https://github.com/Ryan-Rhys/FlowMO.git vendor/FlowMO
git -C vendor/FlowMO checkout 924a4a2ed87a0aaef713131d8f003f8658e7798e
git -C vendor/FlowMO apply ../../patches/flowmo-gpflow-compatibility.patch
python scripts/flowmo_compat_smoke.py
```

### 3. Run tests and experiments

```bash
# Contract and reproducibility tests
python -m unittest discover -s tests

# AL-v1 preflight check (without fitting) or full run
python scripts/run_al_v1.py --preflight-only
python scripts/run_al_v1.py

# Single replicated trajectory (rep 1..10, strategy AL or random)
python scripts/run_al_rep.py --rep 1 --strategy AL

# Summarize all completed replicated runs
python scripts/summarize_al_rep.py

# Regenerate the publication-quality figures (300-DPI PNG + vector PDF)
python scripts/plot_publication_figures.py
```

For strictly enforced AL-v1 frozen-final runs against an explicit Git baseline:

```bash
python scripts/run_al_v1.py --mode frozen-final --reference-commit <commit>
```

## Repository Layout

- `external/` — pinned upstream reference checkout (git submodule)
- `data/raw/` — provenance instructions for copying immutable upstream CSV inputs
- `data/processed/` — derived 3,239-molecule dataset (`uris_molecules_v1.csv`)
- `data/splits/` — frozen pool, test, and 256-molecule pilot identifier lists
- `data/active_learning/v1/` — frozen AL-v1 manifests, seed ledger, and configurations
- `scripts/` — database construction, validation, FlowMO / active-learning runners, and figure generation
- `patches/` — FlowMO TensorFlow 2.16 / GPflow 2.9 compatibility patch
- `jobs/` — Torque/PBS job scripts for HPC execution
- `docs/` — validation report, compatibility audit, and experiment protocols
- `tests/` — split, pilot, and AL-v1 contract tests
- `outputs/` — committed pilot, AL-v1, 10-repetition replicated results, and publication figures (`outputs/figures/`)
- `LICENSE` — MIT License for original code and documentation

## References & Attribution

- **Molecular dataset:** Yongxin Lyu et al., *"Fingerprinting Organic Molecules for the Inverse Design of Two-Dimensional Hybrid Perovskites with Target Energetics"*, [`yongxinlyu/inverse-design-2d-perovskites`](https://github.com/yongxinlyu/inverse-design-2d-perovskites).
- **String-kernel GPR (FlowMO):** Ryan-Rhys Griffiths, Philippe Schwaller, and Alpha A. Lee, *"Gaussian Process Molecular Property Prediction with FlowMO"*, [arXiv:2010.01118](https://arxiv.org/abs/2010.01118), [`Ryan-Rhys/FlowMO`](https://github.com/Ryan-Rhys/FlowMO).

## License

Original scripts, job definitions, patches, and documentation in this repository are released under the [MIT License](LICENSE). Third-party upstream data (`yongxinlyu/inverse-design-2d-perovskites`) and FlowMO (`Ryan-Rhys/FlowMO`) remain subject to their respective upstream terms.
