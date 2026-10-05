# Active Learning Protocol v1 — CPU Pipeline Validation

## 1. Purpose

This protocol defines the first active-learning (AL) experiment for the URIS molecular energy-level prediction project.

The purpose of **AL-v1** is to validate the complete uncertainty-guided active-learning pipeline on the existing CPU environment and obtain a preliminary, descriptive comparison against random sampling.

AL-v1 is **not** intended to establish statistically robust superiority of active learning. Replicated experiments will be deferred to a later HPC/supercomputer stage.

### Research question

Can uncertainty-guided Gaussian Process Regression (GPR) reach a given HOMO/LUMO prediction accuracy using fewer labelled molecules than random sampling?

---

## 2. Frozen data and model scope

- Full dataset: **3,239 organic molecules** with HOMO and LUMO labels.
- Existing frozen split:
  - candidate/training pool: **2,591 molecules**
  - fixed test set: **648 molecules**
- Molecular representation: **SMILES**
- Model: **FlowMO SSK + GPflow GPR**
- HOMO and LUMO are modeled using **two separate GPR models**.
- Existing frozen data, splits, FlowMO patch, preprocessing rules, and scientific model settings must remain unchanged unless a protocol amendment is explicitly recorded.

The fixed test set must never be used for:
- training,
- target standardization,
- acquisition,
- hyperparameter selection,
- initial-set selection.

---

## 3. Experimental design

### 3.1 Repetitions

- **1 repetition only**
- AL-v1 is a proof-of-pipeline experiment constrained by CPU runtime.

### 3.2 Label budgets

Use the following labelled-set sizes:

- **64**
- **128**
- **192**
- **256**

Thus:

- initial labelled set size: \(n_0 = 64\)
- acquisition batch size: \(B = 64\)
- final budget: \(N_{\max}=256\)

The final budget matches the previously completed 256-molecule FlowMO pilot scale.

### 3.3 Initial labelled set

- Select **64 molecules uniformly at random without replacement** from the frozen 2,591-molecule candidate pool.
- Use one frozen RNG seed.
- The **same initial labelled set** must be used for both:
  - uncertainty-guided AL,
  - random-sampling baseline.

Recommended seed:

```text
initial_set_seed = 2026092801
```

Start with IDs in frozen pool-file order and generate the selection as follows; store selected IDs back in frozen pool order:

```python
rng = numpy.random.Generator(numpy.random.PCG64(2026092801))
selected_indices = rng.choice(len(pool_ids), size=64, replace=False)
```

After the manifest is generated and committed, it is canonical: every rerun must load it and must not regenerate the initial set.

---

## 4. Compared strategies

### 4.1 Uncertainty-guided active learning

At each acquisition round:

1. Train one HOMO GPR and one LUMO GPR on the current labelled set.
2. Predict latent GP uncertainty for every molecule remaining in the candidate pool.
3. Convert HOMO and LUMO predictive standard deviations back to physical units of eV.
4. Compute the joint acquisition score

\[
a(x)=
\sqrt{
\sigma_H^2(x)+
\sigma_L^2(x)
}.
\]

Here:

- \(\sigma_H(x)\): latent GP predictive standard deviation from `predict_f`, converted to eV,
- \(\sigma_L(x)\): latent GP predictive standard deviation from `predict_f`, converted to eV.

5. Rank all currently unlabelled molecules by decreasing \(a(x)\).
6. Select the **top 64 molecules simultaneously**.
7. Reveal their frozen labels and add them to the labelled set.

No within-batch retraining, diversity penalty, clustering, or secondary acquisition rule is used in AL-v1.

Tie-breaking rule:

```text
If acquisition scores are exactly equal, select the smaller frozen molecule/pool ID first.
```

### 4.2 Random-sampling baseline

The random baseline must be identical to AL except for the acquisition rule.

- Generate one frozen random permutation of all molecules remaining after the shared initial set.
- At each round, select the next 64 molecules from this permutation.
- Sampling is without replacement.

Recommended seed:

```text
random_baseline_seed = 2026092802
```

Remove the shared initial 64 IDs from the frozen candidate pool, preserving the remaining frozen pool order, then generate one permutation:

```python
rng = numpy.random.Generator(numpy.random.PCG64(2026092802))
random_order = rng.permutation(remaining_pool_ids)
```

Save the ordered IDs as the random-permutation manifest. Once generated and committed, this manifest is canonical: every rerun must load it and must not regenerate the permutation.

The random trajectory must use:
- the same initial labelled set,
- the same label budgets,
- the same model code,
- the same optimizer settings,
- the same preprocessing,
- the same evaluation code.

---

## 5. Target standardization

HOMO and LUMO are standardized separately.

At every training round, compute the target mean and standard deviation **using the current labelled training set only**:

\[
y^{\mathrm{std}}
=
\frac{y-\mu_y}{s_y}.
\]

This transformation is recomputed independently for HOMO and LUMO at every round.

Predictions and predictive standard deviations must be transformed back to eV before:
- test-set metric calculation,
- uncertainty acquisition scoring.

Acquisition uses the latent GP variance from `predict_f`, converted to eV squared (and its square root for the acquisition score). Reported 95% predictive-interval coverage uses the observation predictive variance from `predict_y`, converted to eV squared, matching the existing FlowMO pilot. These variance sources are distinct and must not be interchanged.

For uncertainty:

\[
\sigma_{\mathrm{eV}}
=
s_y\,\sigma_{\mathrm{std}}.
\]

No information from the test set may enter this transformation.

---

## 6. GPR retraining procedure

### Implementation amendment (2026-10-05)

GPflow's Gaussian likelihood imposes an exclusive variance lower bound
(`model.likelihood.variance_lower_bound`, 1e-6 in the frozen environment),
and very small offsets above that bound can underflow in the positive
transform's inverse. If the prescribed standard-deviation rescaling produces
a variance below `max(variance_lower_bound + 1e-12,
nextafter(variance_lower_bound, +inf))`, initialize at that inverse-safe
floor. Record both the rescaled value and the applied initialization as a
model warning in the run provenance. This changes only the constrained warm-
start initialization; the optimizer and all other protocol settings remain
unchanged.

At each labelled-set size and for each strategy:

1. Build the current labelled training subset.
2. Recompute HOMO/LUMO target standardization from that subset.
3. Train separate HOMO and LUMO FlowMO SSK-GPR models.
4. Re-optimize model hyperparameters.
5. For rounds after \(n=64\), warm-start kernel parameters directly from the previous round. For each target independently, rescale the standardized likelihood variance when target standardization changes:

\[
\mathrm{var}_{\mathrm{new}}=\mathrm{var}_{\mathrm{old}}\left(\frac{s_{\mathrm{old}}}{s_{\mathrm{new}}}\right)^2.
\]

Here, \(s_{\mathrm{old}}\) and \(s_{\mathrm{new}}\) are the previous and current training-set standard deviations, and the variances are in standardized-target units. The current model uses a trainable constant mean initialized from the current standardized training labels; recompute that initialization each round and do not transfer the previous learned mean. A fixed zero-mean configuration would require no mean-function transfer.
6. Evaluate the trained models on the fixed 648-molecule test set.
7. For AL only, compute acquisition uncertainty on the remaining candidate pool.

The first round at \(n=64\) uses the existing frozen model initialization/settings defined by the validated FlowMO pipeline.

Optimizer failures, numerical warnings, NaN/Inf values, invalid variances, or failed convergence checks must be recorded and must not be silently ignored.

---

## 7. Evaluation metrics

Evaluate HOMO and LUMO separately at every budget.

Primary metrics:

- RMSE (eV)
- MAE (eV)

Uncertainty metric:

- empirical **95% predictive interval coverage**

Also record:

- labelled-set size,
- fit runtime,
- prediction/acquisition runtime,
- total round runtime,
- optimizer status,
- numerical warnings,
- minimum/maximum predictive variance,
- selected molecule IDs,
- acquisition scores for selected molecules.

Recommended main result table:

| Strategy | Labels | HOMO RMSE | HOMO MAE | LUMO RMSE | LUMO MAE | HOMO 95% Cov. | LUMO 95% Cov. | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

---

## 8. Learning curves

Generate at minimum:

1. HOMO RMSE vs labelled molecules
2. LUMO RMSE vs labelled molecules
3. HOMO/LUMO MAE vs labelled molecules
4. HOMO/LUMO 95% coverage vs labelled molecules

The x-axis checkpoints are fixed at:

\[
64,\ 128,\ 192,\ 256.
\]

Because AL-v1 has one repetition, do not add standard-deviation bands or statistical-significance claims.

---

## 9. Labels-to-threshold analysis

The implementation may support a later labels-to-threshold calculation:

\[
N_s(r^*)
=
\min\{n:\mathrm{RMSE}_s(n)\le r^*\},
\]

where \(s\) is AL or random sampling.

Potential label saving is

\[
\Delta N
=
N_{\mathrm{random}}(r^*)
-
N_{\mathrm{AL}}(r^*).
\]

However, **no primary RMSE threshold will be selected after inspecting the AL-v1 curves**.

Therefore, threshold-based label efficiency is not a primary inferential result of AL-v1.

---

## 10. Interpretation rule

AL-v1 results are **descriptive and pipeline-validating**.

Allowed interpretation:

> Under this frozen single trajectory, uncertainty-guided sampling produced lower/higher prediction error than the paired random trajectory at the evaluated label budgets.

Not supported by AL-v1 alone:

> Uncertainty-guided active learning consistently outperforms random sampling.

A statistically stronger conclusion requires future repeated runs with multiple frozen seeds on HPC/supercomputer resources.

---

## 11. Required frozen artifacts

Before running AL-v1, freeze and commit:

- protocol document,
- seed ledger,
- fixed test-set reference/hash,
- candidate-pool reference/hash,
- canonical initial-set and random-permutation manifests,
- scientific configuration,
- acquisition configuration,
- runtime/environment metadata, including the NumPy version used for the RNG.

After the run, preserve:

- selected IDs at every round,
- random permutation,
- per-round metrics,
- per-round runtime,
- optimizer diagnostics,
- predictive uncertainty summaries,
- learning-curve data,
- provenance metadata,
- final figures.

All long-running scripts must display progress indicators.

AL-v1 is expected to be an hours-long CPU run; runtime estimates are planning-only. Record actual per-round and total runtime.

---

## 12. AL-v1 success criteria

AL-v1 is considered successful if:

1. both HOMO and LUMO GPR models train successfully at all four budgets;
2. AL and random trajectories use exactly the same initial labelled set;
3. no test-set information leaks into training or acquisition;
4. uncertainty-guided acquisition deterministically selects the expected molecules;
5. all predictions and variances are finite and valid;
6. all required metrics and provenance artifacts are produced;
7. the run is reproducible from the frozen seeds and manifests;
8. the complete AL-vs-random learning curves can be generated.

The main scientific output of AL-v1 is therefore a **validated end-to-end active-learning workflow with a preliminary paired learning-curve comparison under one frozen CPU-feasible trajectory**.
