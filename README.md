# URIS Molecular Property Prediction

## Project Goal

This project studies whether **uncertainty-guided Gaussian Process Regression (GPR)** can achieve a given HOMO/LUMO prediction accuracy using fewer labelled molecular samples than random sampling.

The study is a retrospective pool-based active-learning experiment using an existing molecular dataset.

## Dataset

Primary dataset: **3,239 organic spacers** from the published Wu-group workflow, with calculated HOMO and LUMO energies.

Primary molecular representation:

- canonical SMILES

Targets:

- HOMO energy
- LUMO energy
- derived molecular gap: `LUMO - HOMO`

The original upstream data must remain unchanged and provenance must be recorded.

### Raw-data provenance

The upstream reference repository is [Yongxin Lyu's `inverse-design-2d-perovskites`](https://github.com/yongxinlyu/inverse-design-2d-perovskites), checked out at commit [`18aff85574e4c1f5ff065f699f8e8fb92a6e7c60`](https://github.com/yongxinlyu/inverse-design-2d-perovskites/commit/18aff85574e4c1f5ff065f699f8e8fb92a6e7c60).

It is retained under `external/inverse-design-2d-perovskites/` as a read-only reference checkout. The following files were copied byte-for-byte from `02-metadata/06-csv-files/` into `data/raw/` and must not be modified:

- `01-organic-genome.csv` — SHA-256 `8d8217346b7895fa1e606725c8b3921490241f461c4d33f352e8a62c55c50230`
- `13-machine-learning-input-dataframe.csv` — SHA-256 `2e833fdc0213cf239cab49ee2a4c0e185f090e9e1a40b15d7f3f6195e9ec87fd`

The database builder records actual raw-file hashes in its validation report and warns on reference-hash mismatches by default, so development builds can proceed after the structural and dataset sanity checks pass. Pass `--strict-input-hashes` to enforce the references for a deliberately frozen build.

## Method

Initial scope:

1. Build and validate a clean molecular database.
2. Train separate GPR models for HOMO and LUMO.
3. Use FlowMO with the SMILES Subsequence String Kernel (SSK).
4. Compare random sampling and uncertainty-guided active learning.
5. Retrain after each acquisition step using a fixed test set and repeated initializations.

Primary acquisition score:

$$
a(x) = \sqrt{\sigma_H^2(x) + \sigma_L^2(x)}
$$

where the HOMO and LUMO uncertainties are on a comparable standardized scale.

## Evaluation

Compare performance versus number of labelled molecules using:

- HOMO/LUMO RMSE and MAE
- HOMO-LUMO gap error
- learning curves
- labels required to reach target error levels
- 95% predictive-interval coverage

## Scope

Keep the first stage lightweight and reproducible.

Do not add targeted narrow-gap sampling, alternative representations, additional datasets, or more complex models until the basic SMILES-GPR active-learning experiment is complete and validated.

## Repository layout

- `external/` — immutable upstream reference checkout
- `data/raw/` — copied, immutable raw CSV inputs
- `data/processed/` — future derived data only
- `scripts/` — database construction, validation, and FlowMO/AL-v1 runners
- `docs/` — database validation report
- `tests/` — database, pilot, and AL-v1 contract tests

## AL-v1 reproducibility and execution

The committed files in `data/active_learning/v1/` are the canonical initial-set and random-order manifests, seed ledger, scientific/acquisition configurations, and manifest-generation environment. Create them once with `python scripts/freeze_al_v1.py --write-once`, then commit them before running AL-v1. The freezer refuses to replace existing artifacts. Exact seed replay is covered by regression tests under the recorded NumPy environment; the runner loads the committed manifests without regenerating them.

Development runs are the default. Preflight checks structural integrity, manifest membership/order, tracked configuration files, and scientific settings. Reference hash mismatches and relevant working-tree edits are prominently warned and recorded while valid development runs continue. Run `python scripts/run_al_v1.py --preflight-only` for checks without fitting, or `python scripts/run_al_v1.py` to run both trajectories.

Frozen-final runs require an explicit Git baseline and enforce reference hashes plus path-scoped execution-file integrity. Unrelated dirty files are allowed:

```powershell
python scripts/run_al_v1.py --mode frozen-final --reference-commit <commit>
```
