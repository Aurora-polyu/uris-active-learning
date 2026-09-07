# FlowMO Windows compatibility audit

Status: **blocked before modelling**. The two minimal SSK compatibility fixes produce finite raw-SMILES kernel, GPR, and prediction values on the selected modern CPU stack. No URIS pipeline, molecular dataset, HOMO/LUMO model, or active-learning code was read or changed.

## Machine inspected

| Item | Result |
| --- | --- |
| OS | `Microsoft Windows 10.0.26200` |
| CPU architecture | AMD64 / Intel64 (64-bit) |
| System Python | Not installed or discoverable: `python` and `py` were unavailable; no standard Python install locations or registry entries were found. |
| `uv`, `pip`, Conda/Mamba | Not available on PATH. |
| Git | `2.55.0.windows.4` |
| TensorFlow, GPflow, RDKit | Not available in a system interpreter (there was no system interpreter to inspect). |

An isolated workspace-contained test runtime was created at `.flowmo-test/python311` from CPython 3.11.9's embeddable distribution. It did not change the user/system Python or PATH. The production recommendation below is an ordinary Python 3.11 `venv`, not this portable test runtime.

## Official FlowMO assumptions

The repository was checked out at `924a4a2ed87a0aaef713131d8f003f8658e7798e` from [Ryan-Rhys/FlowMO](https://github.com/Ryan-Rhys/FlowMO), alongside the paper [Gaussian Process Molecular Property Prediction with FlowMO](https://arxiv.org/abs/2010.01118). Apply [`flowmo-gpflow-compatibility.patch`](../patches/flowmo-gpflow-compatibility.patch) to that checkout before running the smoke test.

Its README specifies Python 3.7, conda-forge RDKit, miscellaneous scientific packages, `pip install git+https://github.com/GPflow/GPflow.git@develop#egg=gpflow`, and a local installation of its vendored `Theano-master`. It supplies no lockfile, package metadata, or installable top-level `FlowMO` package. The relevant SMILES SSK is `GP.kernels.SSK`; importing it requires placing the source checkout on `sys.path`.

The notebooks show TF2/GPflow-2 APIs (`gpflow.models.GPR`, `gpflow.optimizers.Scipy`, and `model.predict_f`). Thus FlowMO is newer than GPflow 1/TF1, but it was written against a moving 2020 GPflow `develop` dependency, rather than a reproducible release.

## Isolated environment tested

| Package | Version |
| --- | --- |
| CPython | 3.11.9 (64-bit) |
| TensorFlow (CPU) | 2.16.1 (`tensorflow-intel` on this Windows host) |
| TensorFlow Probability | 0.24.0 |
| `tf-keras` | 2.16.0 |
| GPflow | 2.9.2 |
| RDKit | 2024.3.6 |
| NumPy | 1.26.4 |
| setuptools | 70.3.0 |

The full exact lock is [requirements-flowmo.txt](../requirements-flowmo.txt). `setuptools` is deliberately pinned below 81: GPflow 2.9.2 imports `pkg_resources`, which recent setuptools no longer installs. This is an environment compatibility pin, not a FlowMO source modification.

GPflow 2.9.0 added Python 3.11 support and GPflow 2.9.2 added/testing support for TensorFlow 2.16. [GPflow's release notes](https://github.com/GPflow/GPflow/releases) also require Keras 2 semantics for this TF generation, hence the explicit `tf-keras` pin. [TensorFlow's installation guide](https://www.tensorflow.org/install/pip) supports native-Windows CPU installs and documents that native-Windows GPU support ends at TF 2.10; this test intentionally found no GPU devices and does not configure CUDA.

For a normal reproducible setup on either OS:

```powershell
py -3.11 -m venv .venv-flowmo
.\.venv-flowmo\Scripts\Activate.ps1
python -m pip install --upgrade pip==26.2.1
python -m pip install -r requirements-flowmo.txt
git clone https://github.com/Ryan-Rhys/FlowMO.git vendor/FlowMO
git -C vendor/FlowMO checkout 924a4a2ed87a0aaef713131d8f003f8658e7798e
git -C vendor/FlowMO apply ../../patches/flowmo-gpflow-compatibility.patch
```

On macOS use `python3.11 -m venv .venv-flowmo` and its equivalent activation command. TensorFlow's current documentation supports Python 3.11 on macOS and CPU-only use. The same lock is the appropriate starting point for both Intel and Apple Silicon Macs, subject to a one-time native wheel install/smoke test on the target Mac; the Windows `tensorflow-intel` transitive package is intentionally not listed.

## Test results, in order

| Check | Result |
| --- | --- |
| `import tensorflow` | Pass (`2.16.1`) |
| `import gpflow` | Pass (`2.9.2`) after the setuptools pin |
| `import rdkit`; parse `CCO` | Pass (`2024.03.6`) |
| Import original FlowMO kernel module | Pass: `from GP.kernels import SSK` |
| Instantiate patched `SSK` | Pass |
| Raw-SMILES kernel matrix | Pass; all entries finite |
| Tiny GPR / `predict_f` mean and variance | Pass; all values finite |
| Scipy optimizer (`maxiter=100`) | Pass; converges with finite objective and finite post-fit predictions |

The reproducible check is [flowmo_compat_smoke.py](../scripts/flowmo_compat_smoke.py). Its input is only three toy SMILES (`CCO`, `CCN`, `CO`); it does not load the 3,239-molecule dataset.

## Incompatibilities found

1. **Resolved SSK constructor blocker.** `GP/kernels.py:72` called `tfp.bijectors.AffineScalar`, which TensorFlow Probability 0.24.0 removed. It was replaced with the requested `tfb.Identity()`; this is the only FlowMO functional change made.

   ```text
   AttributeError: module 'tensorflow_probability.python.bijectors' has no attribute 'AffineScalar'
   ```

2. **Resolved raw-SMILES tokenizer blocker.** `GP/kernels.py:119` and `:130` previously called `tf.strings.split` with its default whitespace separator. Both calls now use `tf.strings.bytes_split`, the character-tokenizing alternative identified by the nearby source comment. The raw `CCO`/`CCN`/`CO` smoke test now produces a finite kernel.

3. **Confirmed GPflow packaging issue.** GPflow 2.9.2 imports `pkg_resources`; setuptools 84.0.0 omits it. Pinning `setuptools==70.3.0` restores GPflow import. GPflow 2.10.1 contains a later setuptools fix, but this test intentionally used 2.9.2 because it is the explicitly TF-2.16-tested release.

4. **Custom-gradient compatibility test.** FlowMO's custom gradient code maps gradients by string variable names such as `gap_decay:0`. On the toy test, Scipy converged in the 100-iteration budget (`CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL`), reducing loss from `3.136291` to `2.721837`. The trained constrained decays were finite and valid: gap `0.999999999997`, match `0.999999085082`.

## Recommendation

Before modelling, repeat the same smoke test on the intended macOS architecture. Do not use the legacy Python-3.7/GPflow-`develop` instructions: they are neither reproducible nor a clean Windows/macOS baseline.
