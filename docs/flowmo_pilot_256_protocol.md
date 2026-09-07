# FlowMO 256-molecule real-data pilot protocol

Status: **ready to freeze**
Protocol scope: design only; this document does not authorize a pilot run or changes to data, splits, or FlowMO compatibility code.
Repository baseline inspected: commit `b00189b` (`Add FlowMO compatibility setup`).

## 1. Purpose

This pilot is a real-data integration and validity check for the working FlowMO Subsequence String Kernel Gaussian Process Regression (SSK-GPR) pipeline on the frozen URIS dataset. Its primary purpose is to establish that two FlowMO SSK-GPR models can train and produce numerically valid, reproducible HOMO and LUMO predictions and uncertainties on real URIS molecules.

This pilot is not the active-learning experiment, a model-comparison study, a hyperparameter-tuning study, or the final scientific evaluation. It must not be used to make model-selection or scientific-superiority claims.

## 2. Frozen data contract

### 2.1 Authoritative artifacts and schema

The following repository-relative artifacts are authoritative:

| Role | Artifact | Contract |
| --- | --- | --- |
| Frozen URIS dataset | `data/processed/uris_molecules_v1.csv` | 3,239 rows; SHA-256 `1c33cc7aba922e69a44eb1677a800c32fd740d6660d7eb4f50af67657e26bcbb` |
| Frozen acquisition pool | `data/splits/pool_ids_v1.csv` | 2,591 unique IDs; SHA-256 `f8789138cc84111ffefcb580235d8eb582edb550f5454f706cc02bd4b1a5ee54` |
| Frozen test set | `data/splits/test_ids_v1.csv` | 648 unique IDs; SHA-256 `8b545e243601acabd5f255fa01a1fc0c1d064291f1ab93057bc5a4fd8e0288f7` |
| Canonical pilot subset | `data/splits/pilot256_ids_v1.csv` | 256 unique IDs in frozen pool-file order; SHA-256 `2d8f56daec6d564285d3525182c0e636820bb19cd503e0ffe4e173042c04f981` |
| Split definition and seed | `scripts/make_split.py` | Split v1, seed `20260907`; deterministic 80/20 allocation |
| Split policy | `docs/experiment_protocol_v1.md` | Test set is never used for acquisition or training |
| Split validation | `tests/test_split.py` | Completeness, uniqueness, disjointness, membership, and deterministic reproduction |

The dataset join key and molecule-ID column are `identifier`. The molecular input column is `smiles_canonical`. The target columns are `HOMO` and `LUMO`, in eV. The validation report is `docs/database_validation.md`.

The split files contain IDs only. Each split must be joined to the dataset by exact string equality on `identifier`; row number must never be treated as molecule identity. The implementation must fail on an unmatched or multiply matched ID. Output rows must follow the committed split-file order, not incidental dataframe or join order.

### 2.2 Training and test membership

- Training data must be exactly the predetermined canonical 256-molecule subset of the frozen acquisition pool.
- Test data must be exactly all 648 IDs in `data/splits/test_ids_v1.csv`.
- HOMO and LUMO must use exactly the same 256 training IDs and the same 648 test IDs, in the same order.
- No new split, resampling, replacement, filtering, or substitution is permitted.
- No test molecule may be used for training, preprocessing, optimization, model selection, or failure recovery.
- Test SMILES may be passed to the fitted models only for prediction. Test labels may be read for post-fit validation and metrics only.
- The implementation must verify that the canonical 256 IDs are unique, number exactly 256, are all in the frozen pool, and have empty intersection with the frozen test IDs.

### 2.3 Canonical 256 subset

`data/splits/pilot256_ids_v1.csv` is the canonical, committed training-subset artifact. It contains one `identifier` column and exactly 256 unique IDs. Its committed row order is authoritative.

The artifact was created once by selecting 256 indices uniformly without replacement from the 2,591-ID frozen pool using `np.random.default_rng(20260907).choice(..., size=256, replace=False)`, then retaining the selected IDs in their original `pool_ids_v1.csv` order. The seed and NumPy selection method are provenance only: implementation must read this committed CSV and must not regenerate, reseed, resample, stratify, or select according to either target. Both HOMO and LUMO use these exact IDs.

## 3. Prediction tasks

Run two independent single-output regressions:

1. canonical SMILES to HOMO energy;
2. canonical SMILES to LUMO energy.

Each task gets its own target preprocessing statistics, FlowMO SSK kernel instance, GPflow GPR model, optimization, predictions, timings, diagnostics, and model summary. A multitask model, shared fitted parameters, and joint likelihood are prohibited.

## 4. Target preprocessing and inverse transformation

For each target independently, let the 256 training labels be \(y_{train}\). Compute in float64:

\[
\text{mean}_{train}=\operatorname{mean}(y_{train})
\]

\[
\text{std}_{train}=\operatorname{std}(y_{train},\mathrm{ddof}=0)
\]

\[
z=(y-\text{mean}_{train})/\text{std}_{train}.
\]

The mean and population standard deviation must use only the 256 labels for that target. HOMO and LUMO statistics must be computed independently. Test labels must not influence preprocessing. A zero, negative, NaN, or infinite training standard deviation is a hard failure.

Fit the GP to standardized training labels. Transform predicted means and variances back to eV before saving predictions or computing reported metrics:

\[
\text{mean}_{eV}=\text{mean}_{train}+\text{std}_{train}\,\text{mean}_{z}
\]

\[
\text{variance}_{eV}=\text{std}_{train}^{2}\,\text{variance}_{z}.
\]

Standard deviation is the square root of variance. Scaling a random variable by `std_train` therefore scales its standard deviation by `std_train` and its variance by the square of that factor; this is why variance, not standard deviation, is multiplied by `std_train^2`.

## 5. FlowMO model contract

### 5.1 Required model family

Each target must use:

- FlowMO's patched `GP.kernels.SSK` over canonical SMILES;
- `gpflow.models.GPR` with a Gaussian likelihood;
- one separate model per target;
- the compatibility state introduced by commit `b00189b` only.

The compatibility state consists of FlowMO source commit `924a4a2ed87a0aaef713131d8f003f8658e7798e`, patched by `patches/flowmo-gpflow-compatibility.patch` (SHA-256 `89db03262b25b30f61470cafca22308437d90210bf4a051095a686d1c5fcddcd`), and the environment lock `requirements-flowmo.txt` (SHA-256 `fbd4b379f7374850183c3b1cd1afdf1135bc80fe50ac8400ca04bf906cf962fd`). The pilot must not alter that patch or vendor source.

### 5.2 Frozen real-data initialization

The repository's functioning reference is `scripts/flowmo_compat_smoke.py`. It initializes:

| Component | Observed value |
| --- | --- |
| Kernel class | `GP.kernels.SSK` |
| `gap_decay` | `0.46` |
| `match_decay` | `0.99` |
| `max_subsequence_length` | `5` |
| `batch_size` | `100` |
| Mean function | `gpflow.mean_functions.Constant(mean(y_train))` |
| Likelihood/noise variance | `0.01` in standardized-target units |
| Numeric dtype | float64 |
| Extra kernel amplitude | none |

`gap_decay`, `match_decay`, the likelihood variance, and the constant-mean initialization are compatibility-proven starting values, not tuned or claimed optimal values. Because standardized training labels have mean zero apart from floating-point roundoff, the constant mean is initialized from the actual mean of the standardized training vector, not hard-coded. The constant remains trainable, matching the smoke test.

Use `smiles_canonical` exactly as stored in the frozen dataset, without augmentation, randomization, canonicalization, or truncation. FlowMO SSK uses byte-character splitting (`tf.strings.bytes_split`), so derive its alphabet from the unique characters in all 3,239 stored canonical-SMILES strings, sorted in ascending character order. The frozen alphabet is `()+-1234CFHN[]cnos`. Freeze `maxlen=57`, the maximum canonical-SMILES length over all 3,239 rows. Every input must be no longer than 57 characters and use only this alphabet. `batch_size=100`.

The passing smoke test uses float64 targets, float64 SSK tensors, and GPflow's float64 default. The pilot must explicitly set and validate float64 for target arrays, model parameters, kernel outputs, losses, and predictions; a different configured dtype is a hard failure.

### 5.3 Trainable and fixed quantities

The actual trainable parameters exposed by the smoke-test model are:

- `.kernel.gap_decay_param`, constrained to the kernel's implemented `(0, 1)` transform;
- `.kernel.match_decay_param`, constrained to the kernel's implemented `(0, 1)` transform;
- `.likelihood.variance`, positive and expressed in standardized-target squared units;
- `.mean_function.c`, the scalar constant mean in standardized-target units.

The FlowMO SSK class exposes no trainable amplitude/variance parameter. `active_dims`, `max_subsequence_length`, `alphabet`, `maxlen`, `batch_size`, and `order_coefs` are not trainable in the inspected implementation. No `gpflow.kernels.Constant` multiplier is part of the working smoke configuration and none may be added.

The pilot must use normal GPflow marginal-likelihood training through `model.training_loss`. It must not add active learning, random forests, other molecular representations, Tanimoto kernels, kernel comparisons, grid search, random search, Bayesian optimization, manual tuning, or broad hyperparameter tuning.

## 6. Optimization contract

For each target, the implementation must:

1. Construct the model once from the frozen initialization.
2. Evaluate and record `float(model.training_loss())` as `initial_loss` before optimization; non-finite loss is a hard failure.
3. Call `gpflow.optimizers.Scipy().minimize(model.training_loss, model.trainable_variables, options={"maxiter": 100}, compile=False)`.
4. Accept GPflow 2.9.2's default method, `L-BFGS-B`; do not supply a different method.
5. Perform no restart, randomized initialization, early model selection, or retry with changed parameters.
6. Evaluate and record `float(model.training_loss())` as `final_loss` after optimization.

The trainable variables are exactly the four quantities in Section 5.3. Record wall-clock optimization runtime separately for HOMO and LUMO using a monotonic clock. Also record the returned SciPy `OptimizeResult.success`, `status`, `message`, `nit`, `nfev`, and `fun`, preserving unavailable fields as JSON `null` rather than fabricating them.

The smoke test freezes `maxiter=100` but supplies no other stopping options, so all other convergence tolerances remain the SciPy/GPflow 2.9.2 defaults. Reaching `maxiter` or another optimizer warning is not by itself a pipeline failure if the final loss, parameters, predictions, and uncertainties remain valid. A status that prevents valid prediction is a hard failure. Every non-success status must be prominent in `run.log` and both the metrics and model summary.

The observed GPflow default jitter is `1e-6`. Record the effective value. Do not silently alter jitter or other numerical settings; if the default mechanism cannot produce a valid Cholesky factor/covariance, the run fails and the error is recorded.

## 7. Uncertainty semantics

For each test SMILES, save both kinds of GP uncertainty with `full_cov=False` and `full_output_cov=False`:

- `model.predict_f(X_test)` returns the posterior mean and variance of the latent function. This excludes observation noise and is potentially relevant to a later uncertainty-guided active-learning stage.
- `model.predict_y(X_test)` returns the observation predictive mean and variance. For this Gaussian GPR it includes the likelihood/noise variance and is the distribution used for primary interval coverage in this pilot.

GPflow 2.9.2 exposes both methods directly on `GPR`; there is no ambiguity in wrapper support. Although the two means should agree for a Gaussian likelihood, the implementation must call both APIs and verify their eV-space means agree within numerical precision. Save `predict_y` mean as `y_pred_ev` and the latent and observation standard deviations separately.

After applying the inverse transformations in Section 4, compute:

\[
\text{latent\_std}_{eV}=\sqrt{\text{latent\_variance}_{eV}}
\]

\[
\text{predictive\_std}_{eV}=\sqrt{\text{predictive\_variance}_{eV}}
\]

\[
\text{lower}_{95}=\text{mean}_{y,eV}-1.96\,\text{predictive\_std}_{eV}
\]

\[
\text{upper}_{95}=\text{mean}_{y,eV}+1.96\,\text{predictive\_std}_{eV}.
\]

Primary 95% coverage is:

\[
\frac{1}{648}\sum_i \mathbf{1}(\text{lower}_{95,i}\le y_{true,i}\le\text{upper}_{95,i}).
\]

Endpoints are inclusive. All saved means, interval endpoints, standard deviations, and variances used for reported ranges must be in eV or eV squared as indicated.

## 8. Metrics

For HOMO and LUMO separately, using all 648 frozen test labels and the observation predictive mean in eV, compute:

\[
\operatorname{RMSE}=\sqrt{\operatorname{mean}((y_{pred}-y_{true})^2)}
\]

\[
\operatorname{MAE}=\operatorname{mean}(|y_{pred}-y_{true}|).
\]

Record for each target:

- RMSE in eV;
- MAE in eV;
- inclusive 95% `predict_y` interval coverage as a fraction in `[0, 1]` and the covered/test counts;
- optimization/training runtime in seconds;
- prediction runtime in seconds, covering both `predict_f` and `predict_y` calls and required tensor-to-array transfer;
- initial and final loss;
- optimizer result fields listed in Section 6;
- initial and learned `gap_decay`, `match_decay`, likelihood/noise variance, and constant mean;
- minimum and maximum latent variance in eV squared;
- minimum and maximum observation predictive variance in eV squared;
- NaN and positive/negative infinity counts for inputs, targets, losses, kernel matrices, parameters, predictive means, predictive variances, standard deviations, intervals, and metrics where meaningful;
- all numerical warnings and issues.

Losses are dimensionless GP objectives on standardized targets. Coverage is a fraction. Hyperparameters are reported in their model units, with likelihood variance additionally converted to eV squared as `likelihood_variance_ev2 = std_train^2 * likelihood_variance_z`. Do not introduce an arbitrary RMSE or MAE pass/fail threshold.

## 9. Numerical validity checks

### 9.1 Required pre-fit checks

The implementation must fail before fitting if any of the following occurs:

- a required artifact is absent or its recorded SHA-256 does not match;
- dataset, pool, test, or canonical-pilot counts differ from 3,239, 2,591, 648, or 256;
- required columns `identifier`, `smiles_canonical`, `HOMO`, or `LUMO` are absent;
- required SMILES are missing or blank;
- a required target is missing, non-numeric, NaN, or infinite;
- an identifier is missing, blank, invalid for the artifact contract, duplicated where uniqueness is required, unmatched, or multiply matched;
- pool/test membership is not complete and disjoint as specified by split v1;
- a pilot-training ID is not in the frozen pool or overlaps the frozen test set;
- HOMO and LUMO membership/order differs;
- target standard deviation is zero or non-finite;
- an input string contains a character outside the approved SSK alphabet or exceeds the approved `maxlen`;
- the full 256-by-256 training kernel matrix contains NaN or infinity, is not symmetric within normal float64 numerical precision, or has a diagonal inconsistent with the normalized SSK's unit diagonal;
- initial loss is non-finite.

### 9.2 Fit and prediction hard failures

The run must fail if any of the following occurs:

- final loss or any learned parameter is non-finite;
- optimization failure prevents construction of valid predictions;
- Cholesky or covariance evaluation fails using the already-configured GPflow default jitter and cannot complete without changing the frozen configuration;
- a `predict_f` or `predict_y` mean or variance is NaN or infinite;
- any predictive variance is materially negative;
- the two predictive APIs return incompatible shapes, wrong row counts, or observation/latent means that do not agree within normal float64 numerical precision;
- any required metric or output field cannot be generated;
- either target model does not complete.

For this protocol, a variance below `-1e-10 eV^2` is materially negative and is a hard failure. A value in `[-1e-10, 0)` is treated as roundoff: record its original minimum and count, log a numerical warning, and clamp it to zero only for square-root and interval calculation. Do not overwrite the diagnostic raw minimum. Observation variance should not be smaller than latent variance beyond the same tolerance.

### 9.3 Logged non-fatal information

The following must be logged and summarized but need not fail an otherwise valid run:

- optimizer warnings, a non-success result that still yields finite valid outputs, or exhaustion of `maxiter`;
- GPflow/TensorFlow deprecation, placement, oneDNN, or device warnings;
- the configured/effective jitter (`1e-6` at the inspected baseline);
- roundoff-scale negative variances handled exactly as above;
- float64 symmetry/mean-agreement residuals;
- CPU/GPU device discovery and determinism-related environment settings;
- elapsed-time measurements and any performance warning.

Warnings may not be suppressed from `run.log`. Any deviation from the frozen contract is a failure, not a warning.

## 10. Provenance requirements

Each run must record enough information to reproduce exactly what was attempted:

- repository Git commit and whether the worktree was clean;
- UTC ISO-8601 timestamp and deterministic run ID;
- operating system, platform string, machine architecture, and processor where available;
- Python, TensorFlow, TensorFlow Probability, GPflow, SciPy, NumPy, and RDKit versions;
- visible compute devices and GPflow default float and jitter;
- FlowMO source commit, compatibility patch path/hash, and requirements lock path/hash;
- dataset, pool split, test split, and canonical 256-subset repository-relative paths and SHA-256 hashes;
- dataset, pool, pilot-training, and test counts;
- molecule-ID, SMILES, HOMO, and LUMO column names;
- split version and split seed `20260907` as provenance only—the split must not be regenerated for the pilot;
- all model initialization and optimization settings, including float64;
- random seeds and deterministic-operation settings if applicable.

The committed pilot subset was selected with `np.random.default_rng(20260907)` as described in Section 2.3; record this as immutable subset provenance, not as a fresh run-time selection. The model-fitting protocol introduces no random draw. If no stochastic model API is used, record model seed fields as JSON `null` with `model_randomness_used: false`; do not invent a seed. If implementation unexpectedly requires model randomness, the run must fail rather than introduce it.

The run ID format is `<UTC timestamp compact>_<git-short-sha>`, where the timestamp is the run start formatted `YYYYMMDDTHHMMSSZ` and the SHA is the first 12 hexadecimal characters of the recorded repository commit. A repeated attempt with the same second and commit must stop rather than overwrite an existing directory; it must be launched at a later timestamp and receive a new run ID.

## 11. Output contract

Use the existing repository output convention:

```text
outputs/flowmo_pilot_256/<run_id>/
    config.json
    metrics.json
    predictions_homo.csv
    predictions_lumo.csv
    model_summary_homo.json
    model_summary_lumo.json
    run.log
```

Write into a temporary sibling directory and rename it to `<run_id>` only after all required files validate. Never overwrite a completed run. JSON must be UTF-8, strictly valid JSON (no NaN or Infinity literals), use sorted keys and two-space indentation, and end with a newline. CSV must be UTF-8 with a header and exactly 648 data rows in frozen test-file order. Numeric values must be emitted with enough precision to round-trip float64 values.

### 11.1 `config.json`

Required top-level schema:

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | Exactly `flowmo-pilot-256-config-v1` |
| `protocol_path` | string | `docs/flowmo_pilot_256_protocol.md` |
| `run_id` | string | Format from Section 10 |
| `run_started_at_utc` | string | ISO-8601 UTC timestamp |
| `git` | object | `commit`, `short_commit`, `worktree_clean` |
| `environment` | object | OS/platform/architecture/processor, Python and package versions, devices, default float, default jitter, determinism settings |
| `flowmo` | object | source commit and compatibility patch/lock paths plus SHA-256 hashes |
| `data` | object | artifact entries for dataset, pool, test, and pilot subset; each entry has `path`, `sha256`, and `row_count`; also column mapping, split version/seed, and immutable pilot-subset selection provenance |
| `tasks` | array | Exactly `HOMO`, `LUMO` |
| `preprocessing` | object | float dtype, `ddof: 0`, train-only rule, and inverse-transform formulas/version |
| `model` | object | class names plus all SSK, mean-function, likelihood, and prediction settings |
| `optimization` | object | optimizer class, method, `maxiter`, `compile`, stopping-policy statement, and no-restart policy |
| `randomness` | object | immutable `subset_selection` provenance; `model_randomness_used`; Python/NumPy/TensorFlow model seeds (integer or null); deterministic-operation settings |
| `output` | object | output directory and schema versions for all files |

The `data.columns` object must be exactly `{ "molecule_id": "identifier", "smiles": "smiles_canonical", "homo": "HOMO", "lumo": "LUMO" }`. Model settings must include initial `gap_decay`, `match_decay`, `max_subsequence_length`, `alphabet`, `maxlen`, `batch_size`, constant-mean rule, initial likelihood variance, and the four trainable parameter paths.

### 11.2 `metrics.json`

Required top-level schema:

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | Exactly `flowmo-pilot-256-metrics-v1` |
| `run_id` | string | Must match `config.json` |
| `pilot_status` | string | `pass` or `fail` |
| `failure_reasons` | array of strings | Empty on pass |
| `warnings` | array of strings | Consolidated non-fatal numerical/optimizer warnings |
| `targets` | object | Exactly keys `HOMO` and `LUMO`, each with the fields below |

Each target object must contain:

- `n_train`, `n_test`;
- `target_mean_train_ev`, `target_std_train_ev`;
- `rmse_ev`, `mae_ev`;
- `predict_y_coverage_95`, `predict_y_covered_count`, `predict_y_total_count`;
- `latent_variance_ev2_min`, `latent_variance_ev2_max`;
- `predictive_variance_ev2_min`, `predictive_variance_ev2_max`;
- `optimization_runtime_seconds`, `prediction_runtime_seconds`;
- `initial_loss`, `final_loss`;
- `optimizer_success`, `optimizer_status`, `optimizer_message`, `optimizer_nit`, `optimizer_nfev`, `optimizer_fun`;
- `learned_gap_decay`, `learned_match_decay`, `learned_likelihood_variance_z2`, `learned_likelihood_variance_ev2`, `learned_constant_mean_z`;
- `nan_inf_counts`, an object keyed by checked quantity with integer `nan`, `pos_inf`, and `neg_inf` counts;
- `negative_variance_counts`, with latent/predictive `roundoff_clamped` and `material` counts;
- `warnings`, an array of target-specific strings.

Use JSON `null` for a metric that cannot be computed on a failed run and explain it in `failure_reasons`; never encode invalid floating-point tokens.

### 11.3 Prediction CSVs

Both `predictions_homo.csv` and `predictions_lumo.csv` must have this exact column order:

```text
molecule_id,smiles,y_true_ev,y_pred_ev,latent_variance_ev2,latent_std_ev,predictive_variance_ev2,predictive_std_ev,lower_95_ev,upper_95_ev,covered_95
```

`molecule_id` is the exact `identifier` string. `smiles` is the exact `smiles_canonical` value from the frozen dataset. `y_pred_ev` is the `predict_y` mean. `covered_95` is lowercase `true` or `false` using inclusive endpoints. Variance columns contain the nonnegative values used for square roots; any roundoff clamp must be disclosed in the corresponding model summary and log. CSVs may not include training rows or indexes.

### 11.4 `model_summary_homo.json` and `model_summary_lumo.json`

Each summary must contain:

| Field | Type | Meaning |
| --- | --- | --- |
| `schema_version` | string | Exactly `flowmo-pilot-256-model-summary-v1` |
| `run_id`, `target` | strings | Run linkage and `HOMO` or `LUMO` |
| `data` | object | Ordered train/test ID hashes and counts; preprocessing mean/std |
| `model_classes` | object | Fully qualified kernel, model, mean, and likelihood classes |
| `fixed_parameters` | object | Alphabet, max length, batch size, maximum subsequence length, dtype, jitter, prediction flags |
| `initial_parameters` | object | Four constrained parameter values |
| `learned_parameters` | object | Four constrained parameter values, plus likelihood variance converted to eV squared |
| `trainable_parameters` | array | Parameter path, constrained name, shape, dtype, transform, initial value, final value |
| `optimization` | object | Losses, all optimizer result fields, options, and runtime |
| `prediction_diagnostics` | object | Shapes, runtimes, variance ranges, mean-agreement residual, NaN/Inf and negative-variance counts |
| `numerical_diagnostics` | object | Kernel checks, jitter, warnings, exceptions, and clamp details |
| `status` | string | `pass` or `fail` for this target |

The ordered ID hash is the SHA-256 of the exact UTF-8 sequence of IDs joined by a single LF and terminated by one LF. This provides a compact membership-and-order check in addition to artifact hashes.

### 11.5 `run.log`

`run.log` is the complete chronological UTF-8 text log. Every line must begin with an ISO-8601 UTC timestamp, severity, target (`RUN`, `HOMO`, or `LUMO`), and event message. It must include:

- start/end and final pass/fail state;
- all artifact paths, hashes, counts, and validation outcomes;
- environment and device provenance;
- exact frozen configuration;
- preprocessing statistics;
- kernel, loss, and covariance checks;
- optimizer start/end, returned status/message, losses, iterations/evaluations, and runtime;
- prediction start/end, shapes, ranges, and runtime;
- every Python warning and relevant TensorFlow/GPflow/SciPy message;
- exceptions with traceback;
- every roundoff clamp or numerical issue;
- artifact write and post-write validation outcomes.

The log must not contain full kernel matrices, all training labels, or other unnecessarily large dumps. It may contain molecule IDs only when identifying a failed validation record.

## 12. Pilot pass/fail definition

This pilot evaluates pipeline validity, not scientific superiority. It passes only when:

- all frozen artifact hashes, membership rules, and counts are respected;
- exactly the approved canonical 256 training molecules are used, with no target leakage or test overlap;
- HOMO and LUMO models both complete under the same molecule-ID contract;
- losses, learned parameters, predictions, uncertainties, intervals, and metrics are valid and finite;
- all required artifacts are produced and validate against Section 11;
- numerical and optimizer status is fully recorded;
- no hard failure in Section 9 occurs.

Poor predictive accuracy or imperfect interval coverage alone is not a software or pipeline failure. There is deliberately no RMSE, MAE, or coverage threshold for passing.

If either target fails, the overall pilot status is `fail`. Preserve diagnostic artifacts in the temporary/failed-run location without presenting them as a completed result; never omit the failed target or silently report a partial pass.

## 13. Out of scope

The following are explicitly outside this pilot:

- active learning or any acquisition step;
- acquisition-function comparison;
- uncertainty-guided versus random-sampling comparison;
- labelled-budget or learning curves;
- random-forest baseline;
- any other machine-learning baseline;
- hyperparameter grids, random search, Bayesian optimization, restarts, or broad tuning;
- alternative molecular representations;
- Tanimoto GP or kernel comparison;
- multitask prediction;
- HOMO-LUMO gap modelling as a third target;
- model-selection or scientific-superiority conclusions;
- changes to the frozen dataset, v1 split, FlowMO source, compatibility patch, or environment lock.

## 14. Implementation acceptance checklist

- [ ] Implementation begins only after every Section 15 item is approved and frozen.
- [ ] Dataset, pool, test, and 256-subset paths, hashes, schemas, counts, uniqueness, and membership validate.
- [ ] Exactly 256 canonical pool IDs train both targets; exactly 648 frozen test IDs evaluate both targets; overlap is zero.
- [ ] HOMO and LUMO are independent GPR fits using identical molecule IDs/order.
- [ ] Train-only, per-target `ddof=0` standardization and correct mean/variance inverse transformations are used.
- [ ] Patched FlowMO SSK and GPflow GPR initialization matches the frozen contract; exactly four parameters train.
- [ ] One L-BFGS-B optimization per target uses `maxiter=100`, `compile=False`, and no restart or tuning.
- [ ] Both `predict_f` and `predict_y` are called; `predict_y` drives primary predictions and 95% coverage.
- [ ] All required finite-value, kernel, loss, variance, shape, overlap, and leakage checks run.
- [ ] RMSE, MAE, coverage, runtimes, loss, optimizer state, learned parameters, uncertainty ranges, and warnings are recorded per target.
- [ ] `config.json`, `metrics.json`, two prediction CSVs, two model summaries, and `run.log` conform exactly to Section 11.
- [ ] Output is deterministic, does not overwrite an earlier run, and records full provenance.
- [ ] Overall pass/fail follows Section 12 and does not depend on predictive-accuracy thresholds.
- [ ] No active learning, baseline, comparison, tuning, or frozen-artifact/compatibility change is introduced.

## 15. Unresolved items requiring approval before implementation

There are no remaining unresolved experimental decisions. The protocol is ready to freeze.
