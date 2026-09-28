#!/usr/bin/env python3
"""Run the frozen FlowMO SSK-GPR HOMO/LUMO 256-molecule pilot.

The command-line target selects execution order only. Both independent models
are always attempted and successful runs always contain the paired protocol
artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import logging
import math
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "FlowMO"))

PROTOCOL = "docs/flowmo_pilot_256_protocol.md"
ARTIFACTS = {
    "dataset": ("data/processed/uris_molecules_v1.csv", "1c33cc7aba922e69a44eb1677a800c32fd740d6660d7eb4f50af67657e26bcbb", 3239),
    "pool": ("data/splits/pool_ids_v1.csv", "f8789138cc84111ffefcb580235d8eb582edb550f5454f706cc02bd4b1a5ee54", 2591),
    "test": ("data/splits/test_ids_v1.csv", "8b545e243601acabd5f255fa01a1fc0c1d064291f1ab93057bc5a4fd8e0288f7", 648),
    "pilot": ("data/splits/pilot256_ids_v1.csv", "2d8f56daec6d564285d3525182c0e636820bb19cd503e0ffe4e173042c04f981", 256),
}
PATCH_PATH = "patches/flowmo-gpflow-compatibility.patch"
PATCH_SHA256 = "89db03262b25b30f61470cafca22308437d90210bf4a051095a686d1c5fcddcd"
LOCK_PATH = "requirements-flowmo.txt"
LOCK_SHA256 = "fbd4b379f7374850183c3b1cd1afdf1135bc80fe50ac8400ca04bf906cf962fd"
FLOWMO_COMMIT = "924a4a2ed87a0aaef713131d8f003f8658e7798e"
ALPHABET = "()+-1234CFHN[]cnos"
MAXLEN = 57
TRAIN_COUNT = 256
TEST_COUNT = 648
CSV_FIELDS = [
    "molecule_id", "smiles", "y_true_ev", "y_pred_ev", "latent_variance_ev2",
    "latent_std_ev", "predictive_variance_ev2", "predictive_std_ev",
    "lower_95_ev", "upper_95_ev", "covered_95",
]
TARGETS = ("HOMO", "LUMO")


class PilotError(RuntimeError):
    """Raised when a frozen-protocol invariant is violated."""


class TerminalProgress:
    """Small stderr-only stage indicator; never writes to run artifacts."""

    def __init__(self, total_stages: int) -> None:
        self.enabled = sys.stderr.isatty()
        self.total_stages = total_stages
        self.started = time.monotonic()
        self.completed = 0
        self.label = "starting"
        self.stage_started = self.started
        self.previous_stage_seconds: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _render(self) -> None:
        if not self.enabled:
            return
        elapsed = time.monotonic() - self.started
        stage_elapsed = time.monotonic() - self.stage_started
        eta = "ETA n/a"
        if self.previous_stage_seconds is not None:
            remaining = max(0, self.total_stages - self.completed - 1) * self.previous_stage_seconds
            eta = f"ETA {remaining:.0f}s"
        filled = min(self.total_stages, self.completed)
        bar = "=" * filled + ">" + " " * max(0, self.total_stages - filled - 1)
        print(
            f"\rFlowMO [{bar}] {self.completed}/{self.total_stages} {self.label} "
            f"stage {stage_elapsed:.0f}s elapsed {elapsed:.0f}s {eta}",
            end="", file=sys.stderr, flush=True,
        )

    def start(self, label: str) -> None:
        if self._thread is not None:
            self.finish_stage()
        self.label = label
        self.stage_started = time.monotonic()
        self._stop = threading.Event()
        self._render()
        if not self.enabled:
            return

        def ticker() -> None:
            while not self._stop.wait(1.0):
                self._render()

        self._thread = threading.Thread(target=ticker, name="flowmo-progress", daemon=True)
        self._thread.start()

    def finish_stage(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=1.2)
            self._thread = None
        duration = time.monotonic() - self.stage_started
        self.previous_stage_seconds = duration
        self.completed += 1
        self._render()

    def close(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=1.2)
            self._thread = None
        if self.enabled:
            print(file=sys.stderr, flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ordered_ids_sha256(ids: Iterable[str]) -> str:
    return hashlib.sha256(("\n".join(ids) + "\n").encode("utf-8")).hexdigest()


def json_safe(value: Any) -> Any:
    """Convert NumPy/SciPy values to strict JSON primitives."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def write_json(path: Path, document: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(json_safe(document), ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def standardize_target(y_train: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Fit train-only float64 population statistics and return standardized labels."""
    values = np.asarray(y_train, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise PilotError("Training labels must be a finite one-dimensional float64 array")
    mean = float(np.mean(values, dtype=np.float64))
    std = float(np.std(values, ddof=0, dtype=np.float64))
    if not math.isfinite(std) or std <= 0:
        raise PilotError("Training target standard deviation must be finite and positive")
    return mean, std, (values - mean) / std


def inverse_mean_variance(
    mean_z: np.ndarray, variance_z: np.ndarray, mean_train: float, std_train: float
) -> tuple[np.ndarray, np.ndarray]:
    mean_ev = mean_train + std_train * np.asarray(mean_z, dtype=np.float64)
    variance_ev2 = (std_train**2) * np.asarray(variance_z, dtype=np.float64)
    return mean_ev, variance_ev2


def target_execution_order(first_target: str) -> tuple[str, str]:
    if first_target not in TARGETS:
        raise ValueError("target must be HOMO or LUMO")
    return (first_target, "LUMO" if first_target == "HOMO" else "HOMO")


def _csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise PilotError(f"Missing CSV header: {path}")
        return list(reader.fieldnames), list(reader)


def read_id_file(path: Path) -> list[str]:
    fields, rows = _csv_rows(path)
    if fields != ["identifier"]:
        raise PilotError(f"{path} must have exactly one column named identifier")
    ids = [row.get("identifier", "") for row in rows]
    _validate_ids(ids, path.as_posix())
    return ids


def _validate_ids(ids: list[str], label: str) -> None:
    if any(not item or not item.strip() or item != item.strip() for item in ids):
        raise PilotError(f"{label} contains a missing, blank, or whitespace-padded identifier")
    if len(set(ids)) != len(ids):
        raise PilotError(f"{label} contains duplicate identifiers")


def validate_artifact_hashes() -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for name, (relative, expected_hash, expected_count) in ARTIFACTS.items():
        path = ROOT / relative
        if not path.is_file():
            raise PilotError(f"Required artifact is absent: {relative}")
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise PilotError(f"SHA-256 mismatch for {relative}: expected {expected_hash}, got {actual_hash}")
        if name == "dataset":
            _, rows = _csv_rows(path)
            count = len(rows)
        else:
            count = len(read_id_file(path))
        if count != expected_count:
            raise PilotError(f"{relative} has {count} rows; expected {expected_count}")
        records[name] = {"path": relative, "sha256": actual_hash, "row_count": count}
    for relative, expected_hash in ((PATCH_PATH, PATCH_SHA256), (LOCK_PATH, LOCK_SHA256)):
        path = ROOT / relative
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise PilotError(f"Missing or modified frozen compatibility artifact: {relative}")
    flowmo = ROOT / "vendor" / "FlowMO"
    actual_flowmo_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=flowmo, text=True
    ).strip()
    if actual_flowmo_commit != FLOWMO_COMMIT:
        raise PilotError(f"FlowMO source commit mismatch: expected {FLOWMO_COMMIT}, got {actual_flowmo_commit}")
    return records


def load_and_validate_data(*, verify_hashes: bool = True) -> dict[str, Any]:
    if verify_hashes:
        records = validate_artifact_hashes()
    else:
        records = {
            name: {"path": relative, "sha256": sha256_file(ROOT / relative), "row_count": expected_count}
            for name, (relative, _, expected_count) in ARTIFACTS.items()
        }
    dataset_path = ROOT / ARTIFACTS["dataset"][0]
    fields, rows = _csv_rows(dataset_path)
    required = {"identifier", "smiles_canonical", "HOMO", "LUMO"}
    if not required.issubset(fields):
        raise PilotError(f"Dataset lacks required columns: {sorted(required - set(fields))}")
    ids = [row["identifier"] for row in rows]
    _validate_ids(ids, ARTIFACTS["dataset"][0])
    by_id: dict[str, dict[str, str]] = {}
    for row in rows:
        key = row["identifier"]
        if key in by_id:
            raise PilotError(f"Multiply matched identifier: {key}")
        if not row["smiles_canonical"].strip():
            raise PilotError(f"Missing canonical SMILES for identifier {key}")
        for target in TARGETS:
            try:
                value = float(row[target])
            except (TypeError, ValueError) as exc:
                raise PilotError(f"Non-numeric {target} label for identifier {key}") from exc
            if not math.isfinite(value):
                raise PilotError(f"Non-finite {target} label for identifier {key}")
        by_id[key] = row

    pool_ids = read_id_file(ROOT / ARTIFACTS["pool"][0])
    test_ids = read_id_file(ROOT / ARTIFACTS["test"][0])
    train_ids = read_id_file(ROOT / ARTIFACTS["pilot"][0])
    dataset_ids = set(by_id)
    pool_set, test_set = set(pool_ids), set(test_ids)
    if len(pool_ids) != 2591 or len(test_ids) != TEST_COUNT or len(train_ids) != TRAIN_COUNT:
        raise PilotError("Frozen split or pilot subset count mismatch")
    if pool_set & test_set or pool_set | test_set != dataset_ids:
        raise PilotError("Frozen pool/test split is not a complete disjoint partition of the dataset")
    if not set(train_ids).issubset(pool_set) or set(train_ids) & test_set:
        raise PilotError("Canonical pilot IDs are not a subset of the frozen pool disjoint from test")
    if any(key not in by_id for key in train_ids + test_ids):
        raise PilotError("A frozen split identifier did not match exactly one dataset row")
    train_rows = [by_id[key] for key in train_ids]
    test_rows = [by_id[key] for key in test_ids]
    all_smiles = [row["smiles_canonical"] for row in rows]
    observed_alphabet = "".join(sorted({char for smiles in all_smiles for char in smiles}))
    if observed_alphabet != ALPHABET or max(map(len, all_smiles)) != MAXLEN:
        raise PilotError("Frozen dataset SSK alphabet or maxlen differs from the protocol")
    if any(len(row["smiles_canonical"]) > MAXLEN or set(row["smiles_canonical"]) - set(ALPHABET) for row in rows):
        raise PilotError("A frozen canonical SMILES violates the approved alphabet or maxlen")
    return {
        "artifact_records": records,
        "rows_by_id": by_id,
        "train_ids": train_ids,
        "test_ids": test_ids,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "all_smiles": all_smiles,
    }


def nan_inf_counts(values: Any) -> dict[str, int]:
    array = np.asarray(values)
    if array.dtype.kind not in "fiu":
        return {"nan": 0, "pos_inf": 0, "neg_inf": 0}
    floating = array.astype(np.float64, copy=False)
    return {
        "nan": int(np.isnan(floating).sum()),
        "pos_inf": int(np.isposinf(floating).sum()),
        "neg_inf": int(np.isneginf(floating).sum()),
    }


def _assert_float64(value: Any, label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.float64:
        raise PilotError(f"{label} dtype is {array.dtype}; protocol requires float64")
    if not np.isfinite(array).all():
        raise PilotError(f"{label} contains NaN or infinity")
    return array


def _finite_float(value: Any, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise PilotError(f"{label} is not finite")
    return result


def _git_provenance() -> dict[str, Any]:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain=v1", "--untracked-files=normal"], cwd=ROOT, text=True)
    return {"commit": commit, "short_commit": commit[:12], "worktree_clean": not bool(dirty.strip())}


def _version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


class RunLogger:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = path.open("a", encoding="utf-8", newline="\n")

    def log(self, severity: str, target: str, message: str) -> None:
        stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        safe_message = str(message).replace("\r", "\\r").replace("\n", "\\n")
        self._stream.write(f"{stamp} {severity.upper()} {target} {safe_message}\n")
        self._stream.flush()

    def close(self) -> None:
        self._stream.close()


class _PythonLogBridge(logging.Handler):
    """Copy TensorFlow/GPflow/SciPy Python logger messages into run.log."""

    def __init__(self, run_logger: RunLogger):
        super().__init__(level=logging.WARNING)
        self.run_logger = run_logger

    def emit(self, record: logging.LogRecord) -> None:
        try:
            severity = "ERROR" if record.levelno >= logging.ERROR else "WARNING"
            self.run_logger.log(severity, "RUN", f"{record.name}: {self.format(record)}")
        except Exception:
            self.handleError(record)


def _environment(gpflow: Any, tf: Any, tfp: Any, scipy: Any) -> dict[str, Any]:
    devices = [f"{device.device_type}:{device.name}" for device in tf.config.list_physical_devices()]
    determinism = {
        "TF_DETERMINISTIC_OPS": os.environ.get("TF_DETERMINISTIC_OPS"),
        "TF_CUDNN_DETERMINISTIC": os.environ.get("TF_CUDNN_DETERMINISTIC"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
    }
    return {
        "os": platform.system(), "platform": platform.platform(), "architecture": platform.machine(),
        "processor": platform.processor(), "python": platform.python_version(),
        "packages": {
            "tensorflow": tf.__version__, "tensorflow_probability": tfp.__version__,
            "gpflow": gpflow.__version__, "scipy": scipy.__version__, "numpy": np.__version__,
            "rdkit": _version("rdkit"),
        },
        "visible_devices": devices,
        "gpflow_default_float": np.dtype(gpflow.config.default_float()).name,
        "gpflow_default_jitter": float(gpflow.config.default_jitter()),
        "determinism_settings": determinism,
    }


def _config(run_id: str, started: datetime, git: dict[str, Any], env: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    artifacts = data["artifact_records"]
    return {
        "schema_version": "flowmo-pilot-256-config-v1",
        "protocol_path": PROTOCOL,
        "run_id": run_id,
        "run_started_at_utc": started.isoformat(timespec="seconds").replace("+00:00", "Z"),
        "git": git,
        "environment": env,
        "flowmo": {
            "source_commit": FLOWMO_COMMIT,
            "compatibility_patch": {"path": PATCH_PATH, "sha256": PATCH_SHA256},
            "requirements_lock": {"path": LOCK_PATH, "sha256": LOCK_SHA256},
        },
        "data": {
            "artifacts": artifacts,
            "columns": {"molecule_id": "identifier", "smiles": "smiles_canonical", "homo": "HOMO", "lumo": "LUMO"},
            "split_version": "v1", "split_seed": 20260907,
            "pilot_subset_selection": {"method": "np.random.default_rng(20260907).choice", "size": 256,
                                       "replace": False, "order": "retained frozen pool-file order", "runtime_resampling": False},
        },
        "tasks": ["HOMO", "LUMO"],
        "preprocessing": {
            "dtype": "float64", "ddof": 0, "training_labels_only": True,
            "inverse_transform_version": "flowmo-pilot-256-inverse-v1",
            "mean_ev_formula": "mean_train_ev + std_train_ev * mean_z",
            "variance_ev2_formula": "std_train_ev^2 * variance_z",
        },
        "model": {
            "kernel_class": "GP.kernels.SSK", "model_class": "gpflow.models.GPR",
            "gap_decay": 0.46, "match_decay": 0.99, "max_subsequence_length": 5,
            "alphabet": ALPHABET, "maxlen": MAXLEN, "batch_size": 100,
            "constant_mean_rule": "gpflow.mean_functions.Constant(mean(y_train_standardized))",
            "initial_likelihood_variance_z2": 0.01,
            "prediction": {"full_cov": False, "full_output_cov": False},
            "trainable_parameter_paths": ["kernel.gap_decay_param", "kernel.match_decay_param", "likelihood.variance", "mean_function.c"],
        },
        "optimization": {
            "optimizer_class": "gpflow.optimizers.Scipy", "method": "L-BFGS-B (GPflow/SciPy default)",
            "maxiter": 100, "compile": False, "stopping_policy": "all other GPflow/SciPy defaults",
            "restart_policy": "one initialization and one optimization per target; no restart or tuning",
        },
        "randomness": {
            "subset_selection": "immutable committed artifact; selected once with default_rng(20260907)",
            "model_randomness_used": False, "python_model_seed": None, "numpy_model_seed": None,
            "tensorflow_model_seed": None, "deterministic_operations": env["determinism_settings"],
        },
        "output": {
            "directory": "outputs/flowmo_pilot_256/<run_id>",
            "schemas": {"config": "flowmo-pilot-256-config-v1", "metrics": "flowmo-pilot-256-metrics-v1",
                        "model_summary": "flowmo-pilot-256-model-summary-v1", "predictions": "flowmo-pilot-256-predictions-v1"},
        },
    }


def _param_value(parameter: Any) -> float:
    dtype = parameter.dtype
    actual_dtype = np.dtype(dtype.as_numpy_dtype if hasattr(dtype, "as_numpy_dtype") else dtype)
    if actual_dtype != np.dtype(np.float64):
        raise PilotError(f"Model parameter dtype is {actual_dtype}; protocol requires float64")
    return _finite_float(parameter.numpy(), "model parameter")


def _parameter_records(model: Any, initial: dict[str, float]) -> tuple[dict[str, float], list[dict[str, Any]]]:
    paths = (
        ("kernel.gap_decay_param", model.kernel.gap_decay_param, "gap_decay", "(0, 1) logistic"),
        ("kernel.match_decay_param", model.kernel.match_decay_param, "match_decay", "(0, 1) logistic"),
        ("likelihood.variance", model.likelihood.variance, "likelihood_variance_z2", "positive"),
        ("mean_function.c", model.mean_function.c, "constant_mean_z", "identity"),
    )
    final: dict[str, float] = {}
    records: list[dict[str, Any]] = []
    for path, parameter, name, transform in paths:
        value = _param_value(parameter)
        final[name] = value
        records.append({
            "path": path, "constrained_name": name, "shape": list(parameter.shape),
            "dtype": str(parameter.dtype), "transform": transform,
            "initial_value": initial[name], "final_value": value,
        })
    return final, records


def _target_fit(target: str, data: dict[str, Any], run_id: str, logger: RunLogger, env: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    import gpflow
    import scipy
    import tensorflow as tf
    import tensorflow_probability as tfp
    from GP.kernels import SSK

    logger.log("INFO", target, "target_start")
    train_rows, test_rows = data["train_rows"], data["test_rows"]
    train_smiles = [row["smiles_canonical"] for row in train_rows]
    test_smiles = [row["smiles_canonical"] for row in test_rows]
    x_train = tf.constant(np.asarray(train_smiles, dtype=str).reshape(-1, 1))
    x_test = tf.constant(np.asarray(test_smiles, dtype=str).reshape(-1, 1))
    y_train_raw = np.asarray([float(row[target]) for row in train_rows], dtype=np.float64)
    y_test_ev = np.asarray([float(row[target]) for row in test_rows], dtype=np.float64)
    nan_counts = {
        "inputs": nan_inf_counts(np.asarray([], dtype=np.float64)),
        "training_targets": nan_inf_counts(y_train_raw), "test_targets": nan_inf_counts(y_test_ev),
        "losses": nan_inf_counts(np.asarray([], dtype=np.float64)), "kernel_matrices": nan_inf_counts(np.asarray([], dtype=np.float64)),
        "parameters": nan_inf_counts(np.asarray([], dtype=np.float64)), "predictive_means": nan_inf_counts(np.asarray([], dtype=np.float64)),
        "predictive_variances": nan_inf_counts(np.asarray([], dtype=np.float64)), "standard_deviations": nan_inf_counts(np.asarray([], dtype=np.float64)),
        "intervals": nan_inf_counts(np.asarray([], dtype=np.float64)), "metrics": nan_inf_counts(np.asarray([], dtype=np.float64)),
    }
    if not np.isfinite(y_test_ev).all():
        raise PilotError(f"{target} test labels contain non-finite values")
    mean_train, std_train, y_train_z = standardize_target(y_train_raw)
    y_train = y_train_z.reshape(-1, 1).astype(np.float64)
    if y_train.dtype != np.float64:
        raise PilotError("Standardized target dtype is not float64")
    logger.log("INFO", target, f"preprocessing mean_ev={mean_train:.17g} std_ev={std_train:.17g} ddof=0")

    gpflow.config.set_default_float(np.float64)
    if np.dtype(gpflow.config.default_float()) != np.dtype(np.float64):
        raise PilotError("GPflow default dtype is not float64")
    jitter = float(gpflow.config.default_jitter())
    if not math.isclose(jitter, 1e-6, rel_tol=0.0, abs_tol=0.0):
        raise PilotError(f"GPflow default jitter differs from frozen 1e-6: {jitter}")
    kernel = SSK(
        alphabet=list(ALPHABET), batch_size=100, gap_decay=0.46, match_decay=0.99,
        max_subsequence_length=5, maxlen=57,
    )
    train_kernel = kernel.K(x_train).numpy()
    nan_counts["kernel_matrices"] = nan_inf_counts(train_kernel)
    _assert_float64(train_kernel, "training kernel matrix")
    symmetry_residual = float(np.max(np.abs(train_kernel - train_kernel.T)))
    diagonal_residual = float(np.max(np.abs(np.diag(train_kernel) - 1.0)))
    if symmetry_residual > 1e-12 or diagonal_residual > 1e-12:
        raise PilotError(f"Training kernel validation failed (symmetry={symmetry_residual}, diagonal={diagonal_residual})")
    logger.log("INFO", target, f"kernel_check shape={train_kernel.shape} symmetry_residual={symmetry_residual:.3g} diagonal_residual={diagonal_residual:.3g}")

    mean_initial = float(np.mean(y_train, dtype=np.float64))
    model = gpflow.models.GPR(
        data=(x_train, y_train), kernel=kernel,
        mean_function=gpflow.mean_functions.Constant(mean_initial), noise_variance=0.01,
    )
    if len(model.trainable_variables) != 4:
        raise PilotError(f"Expected exactly four trainable model variables, got {len(model.trainable_variables)}")
    initial = {
        "gap_decay": _param_value(model.kernel.gap_decay_param),
        "match_decay": _param_value(model.kernel.match_decay_param),
        "likelihood_variance_z2": _param_value(model.likelihood.variance),
        "constant_mean_z": _param_value(model.mean_function.c),
    }
    initial_loss_tensor = model.training_loss()
    if initial_loss_tensor.dtype != tf.float64:
        raise PilotError(f"Initial loss dtype is {initial_loss_tensor.dtype}; protocol requires float64")
    initial_loss = _finite_float(initial_loss_tensor.numpy(), "initial loss")
    logger.log("INFO", target, f"optimization_start initial_loss={initial_loss:.17g} maxiter=100 compile=False")
    started_opt = time.monotonic()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = gpflow.optimizers.Scipy().minimize(
            model.training_loss, model.trainable_variables, options={"maxiter": 100}, compile=False,
        )
    optimization_runtime = time.monotonic() - started_opt
    target_warnings = [f"Python warning: {item.category.__name__}: {item.message}" for item in caught]
    for warning in target_warnings:
        logger.log("WARNING", target, warning)
    final_loss_tensor = model.training_loss()
    if final_loss_tensor.dtype != tf.float64:
        raise PilotError(f"Final loss dtype is {final_loss_tensor.dtype}; protocol requires float64")
    final_loss = _finite_float(final_loss_tensor.numpy(), "final loss")
    final_params, param_records = _parameter_records(model, initial)
    nan_counts["losses"] = nan_inf_counts(np.asarray([initial_loss, final_loss], dtype=np.float64))
    nan_counts["parameters"] = nan_inf_counts(np.asarray(list(final_params.values()), dtype=np.float64))
    if not bool(result.success):
        warning = f"Optimizer non-success status={getattr(result, 'status', None)} message={getattr(result, 'message', None)}"
        target_warnings.append(warning)
        logger.log("WARNING", target, warning)
    logger.log("INFO", target, f"optimization_end final_loss={final_loss:.17g} runtime_seconds={optimization_runtime:.6f} success={bool(result.success)} status={getattr(result, 'status', None)} message={getattr(result, 'message', None)} nit={getattr(result, 'nit', None)} nfev={getattr(result, 'nfev', None)}")

    prediction_start = time.monotonic()
    mean_f, variance_f = model.predict_f(x_test, full_cov=False, full_output_cov=False)
    mean_y, variance_y = model.predict_y(x_test, full_cov=False, full_output_cov=False)
    mean_f_np, variance_f_np = mean_f.numpy(), variance_f.numpy()
    mean_y_np, variance_y_np = mean_y.numpy(), variance_y.numpy()
    prediction_runtime = time.monotonic() - prediction_start
    for label, values in (("latent mean", mean_f_np), ("latent variance", variance_f_np), ("observation mean", mean_y_np), ("observation variance", variance_y_np)):
        _assert_float64(values, label)
        if values.shape != (TEST_COUNT, 1):
            raise PilotError(f"{label} has invalid shape {values.shape}")
    mean_f_ev, latent_var_ev2 = inverse_mean_variance(mean_f_np[:, 0], variance_f_np[:, 0], mean_train, std_train)
    mean_y_ev, predictive_var_ev2 = inverse_mean_variance(mean_y_np[:, 0], variance_y_np[:, 0], mean_train, std_train)
    nan_counts["predictive_means"] = nan_inf_counts(np.concatenate([mean_f_ev, mean_y_ev]))
    nan_counts["predictive_variances"] = nan_inf_counts(np.concatenate([latent_var_ev2, predictive_var_ev2]))
    mean_agreement = float(np.max(np.abs(mean_f_ev - mean_y_ev)))
    agreement_tol = 1e-10 * max(1.0, float(np.max(np.abs(mean_y_ev))))
    if mean_agreement > agreement_tol:
        raise PilotError(f"predict_f and predict_y means disagree: {mean_agreement} > {agreement_tol}")
    negative_info: dict[str, dict[str, int]] = {}
    for name, variance in (("latent", latent_var_ev2), ("predictive", predictive_var_ev2)):
        material = int(np.count_nonzero(variance < -1e-10))
        clamped = int(np.count_nonzero((variance < 0) & (variance >= -1e-10)))
        negative_info[name] = {"roundoff_clamped": clamped, "material": material}
        if material:
            raise PilotError(f"{name} variance contains materially negative values")
        if clamped:
            target_warnings.append(f"{name} variance had {clamped} roundoff-scale negative value(s), clamped for sqrt/interval")
            logger.log("WARNING", target, target_warnings[-1])
    if np.any(predictive_var_ev2 + 1e-10 < latent_var_ev2):
        raise PilotError("Observation predictive variance is smaller than latent variance beyond tolerance")
    latent_var_used = np.maximum(latent_var_ev2, 0.0)
    predictive_var_used = np.maximum(predictive_var_ev2, 0.0)
    latent_std = np.sqrt(latent_var_used)
    predictive_std = np.sqrt(predictive_var_used)
    lower = mean_y_ev - 1.96 * predictive_std
    upper = mean_y_ev + 1.96 * predictive_std
    nan_counts["standard_deviations"] = nan_inf_counts(np.concatenate([latent_std, predictive_std]))
    nan_counts["intervals"] = nan_inf_counts(np.concatenate([lower, upper]))
    covered = (lower <= y_test_ev) & (y_test_ev <= upper)
    rmse = float(np.sqrt(np.mean(np.square(mean_y_ev - y_test_ev), dtype=np.float64)))
    mae = float(np.mean(np.abs(mean_y_ev - y_test_ev), dtype=np.float64))
    coverage = float(np.mean(covered))
    if not all(np.isfinite(values).all() for values in (mean_y_ev, latent_var_used, predictive_var_used, latent_std, predictive_std, lower, upper)):
        raise PilotError("Prediction or interval output contains NaN or infinity")

    predictions = []
    for i, row in enumerate(test_rows):
        predictions.append({
            "molecule_id": row["identifier"], "smiles": row["smiles_canonical"],
            "y_true_ev": y_test_ev[i], "y_pred_ev": mean_y_ev[i],
            "latent_variance_ev2": latent_var_used[i], "latent_std_ev": latent_std[i],
            "predictive_variance_ev2": predictive_var_used[i], "predictive_std_ev": predictive_std[i],
            "lower_95_ev": lower[i], "upper_95_ev": upper[i], "covered_95": bool(covered[i]),
        })
    optimizer_fields = {
        "success": getattr(result, "success", None), "status": getattr(result, "status", None),
        "message": str(getattr(result, "message", "")), "nit": getattr(result, "nit", None),
        "nfev": getattr(result, "nfev", None), "fun": getattr(result, "fun", None),
    }
    learned = dict(final_params)
    learned["likelihood_variance_ev2"] = std_train**2 * final_params["likelihood_variance_z2"]
    target_metrics = {
        "n_train": TRAIN_COUNT, "n_test": TEST_COUNT,
        "target_mean_train_ev": mean_train, "target_std_train_ev": std_train,
        "rmse_ev": rmse, "mae_ev": mae,
        "predict_y_coverage_95": coverage, "predict_y_covered_count": int(covered.sum()), "predict_y_total_count": TEST_COUNT,
        "latent_variance_ev2_min": float(np.min(latent_var_ev2)), "latent_variance_ev2_max": float(np.max(latent_var_ev2)),
        "predictive_variance_ev2_min": float(np.min(predictive_var_ev2)), "predictive_variance_ev2_max": float(np.max(predictive_var_ev2)),
        "optimization_runtime_seconds": optimization_runtime, "prediction_runtime_seconds": prediction_runtime,
        "initial_loss": initial_loss, "final_loss": final_loss,
        "optimizer_success": optimizer_fields["success"], "optimizer_status": optimizer_fields["status"],
        "optimizer_message": optimizer_fields["message"], "optimizer_nit": optimizer_fields["nit"],
        "optimizer_nfev": optimizer_fields["nfev"], "optimizer_fun": optimizer_fields["fun"],
        "initial_gap_decay": initial["gap_decay"], "initial_match_decay": initial["match_decay"],
        "initial_likelihood_variance_z2": initial["likelihood_variance_z2"], "initial_constant_mean_z": initial["constant_mean_z"],
        "learned_gap_decay": final_params["gap_decay"], "learned_match_decay": final_params["match_decay"],
        "learned_likelihood_variance_z2": final_params["likelihood_variance_z2"],
        "learned_likelihood_variance_ev2": learned["likelihood_variance_ev2"],
        "learned_constant_mean_z": final_params["constant_mean_z"],
        "nan_inf_counts": nan_counts, "negative_variance_counts": negative_info, "warnings": target_warnings,
    }
    metrics_arrays = np.asarray([rmse, mae, coverage], dtype=np.float64)
    target_metrics["nan_inf_counts"]["metrics"] = nan_inf_counts(metrics_arrays)

    summary = {
        "schema_version": "flowmo-pilot-256-model-summary-v1", "run_id": run_id, "target": target,
        "data": {"n_train": TRAIN_COUNT, "n_test": TEST_COUNT,
                 "train_ids_sha256_ordered": ordered_ids_sha256(data["train_ids"]),
                 "test_ids_sha256_ordered": ordered_ids_sha256(data["test_ids"]),
                 "target_mean_train_ev": mean_train, "target_std_train_ev": std_train},
        "model_classes": {"kernel": f"{kernel.__class__.__module__}.{kernel.__class__.__name__}",
                          "model": f"{model.__class__.__module__}.{model.__class__.__name__}",
                          "mean_function": f"{model.mean_function.__class__.__module__}.{model.mean_function.__class__.__name__}",
                          "likelihood": f"{model.likelihood.__class__.__module__}.{model.likelihood.__class__.__name__}"},
        "fixed_parameters": {"alphabet": ALPHABET, "maxlen": MAXLEN, "batch_size": 100,
                             "max_subsequence_length": 5, "dtype": "float64", "jitter": jitter,
                             "full_cov": False, "full_output_cov": False},
        "initial_parameters": initial, "learned_parameters": learned, "trainable_parameters": param_records,
        "optimization": {"initial_loss": initial_loss, "final_loss": final_loss, **{f"optimizer_{k}": v for k, v in optimizer_fields.items()},
                         "options": {"maxiter": 100, "compile": False, "method": "L-BFGS-B default"},
                         "runtime_seconds": optimization_runtime},
        "prediction_diagnostics": {
            "latent_mean_shape": list(mean_f_np.shape), "latent_variance_shape": list(variance_f_np.shape),
            "observation_mean_shape": list(mean_y_np.shape), "observation_variance_shape": list(variance_y_np.shape),
            "runtime_seconds": prediction_runtime, "latent_variance_ev2_min_raw": float(np.min(latent_var_ev2)),
            "latent_variance_ev2_max": float(np.max(latent_var_ev2)), "predictive_variance_ev2_min_raw": float(np.min(predictive_var_ev2)),
            "predictive_variance_ev2_max": float(np.max(predictive_var_ev2)), "mean_agreement_max_abs_ev": mean_agreement,
            "nan_inf_counts": nan_counts, "negative_variance_counts": negative_info,
        },
        "numerical_diagnostics": {"kernel_matrix_shape": list(train_kernel.shape), "kernel_symmetry_max_abs": symmetry_residual,
                                  "kernel_unit_diagonal_max_abs": diagonal_residual, "jitter": jitter,
                                  "warnings": target_warnings, "exceptions": [],
                                  "variance_clamps": negative_info},
        "status": "pass",
    }
    logger.log("INFO", target, f"prediction_covariance_check latent_variance_ev2_range=[{np.min(latent_var_ev2):.17g},{np.max(latent_var_ev2):.17g}] predictive_variance_ev2_range=[{np.min(predictive_var_ev2):.17g},{np.max(predictive_var_ev2):.17g}] mean_agreement_max_abs_ev={mean_agreement:.17g}")
    logger.log("INFO", target, f"learned_parameters={json.dumps(json_safe(learned), sort_keys=True)}")
    logger.log("INFO", target, f"prediction_end rows={len(predictions)} predicted_mean_ev_range=[{np.min(mean_y_ev):.17g},{np.max(mean_y_ev):.17g}] rmse_ev={rmse:.17g} mae_ev={mae:.17g} coverage={coverage:.17g} runtime_seconds={prediction_runtime:.6f}")
    logger.log("INFO", target, "target_pass")
    return target_metrics, {"summary": summary, "predictions": predictions}


def _write_predictions(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            formatted = {}
            for key in CSV_FIELDS:
                value = row[key]
                if key == "covered_95":
                    formatted[key] = "true" if value else "false"
                elif key in ("molecule_id", "smiles"):
                    formatted[key] = value
                else:
                    formatted[key] = format(float(value), ".17g")
            writer.writerow(formatted)


def validate_prediction_file(path: Path, expected_ids: list[str]) -> None:
    fields, rows = _csv_rows(path)
    if fields != CSV_FIELDS or len(rows) != TEST_COUNT:
        raise PilotError(f"Prediction CSV schema/row-count validation failed: {path.name}")
    ids = [row["molecule_id"] for row in rows]
    if ids != expected_ids:
        raise PilotError(f"Prediction CSV IDs/order differ from frozen test file: {path.name}")
    for row in rows:
        if row["covered_95"] not in ("true", "false"):
            raise PilotError(f"Invalid covered_95 value in {path.name}")
        for field in CSV_FIELDS[2:-1]:
            value = float(row[field])
            if not math.isfinite(value):
                raise PilotError(f"Non-finite {field} in {path.name}")
    for row in rows:
        if float(row["latent_variance_ev2"]) < 0 or float(row["predictive_variance_ev2"]) < 0:
            raise PilotError(f"Negative emitted variance in {path.name}")


def _failed_target_metrics() -> dict[str, Any]:
    fields = (
        "target_mean_train_ev", "target_std_train_ev", "rmse_ev", "mae_ev", "predict_y_coverage_95",
        "latent_variance_ev2_min", "latent_variance_ev2_max", "predictive_variance_ev2_min", "predictive_variance_ev2_max",
        "optimization_runtime_seconds", "prediction_runtime_seconds", "initial_loss", "final_loss", "optimizer_success",
        "optimizer_status", "optimizer_message", "optimizer_nit", "optimizer_nfev", "optimizer_fun", "initial_gap_decay",
        "initial_match_decay", "initial_likelihood_variance_z2", "initial_constant_mean_z", "learned_gap_decay",
        "learned_match_decay", "learned_likelihood_variance_z2", "learned_likelihood_variance_ev2", "learned_constant_mean_z",
    )
    result = {field: None for field in fields}
    result.update({"n_train": TRAIN_COUNT, "n_test": TEST_COUNT, "predict_y_covered_count": None,
                   "predict_y_total_count": TEST_COUNT, "optimizer_success": None,
                   "nan_inf_counts": {}, "negative_variance_counts": {}, "warnings": []})
    return result


def run_pilot(first_target: str) -> int:
    started = datetime.now(timezone.utc)
    git = _git_provenance()
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "_" + git["short_commit"]
    out_root = ROOT / "outputs" / "flowmo_pilot_256"
    final_dir = out_root / run_id
    if final_dir.exists():
        raise PilotError(f"Run directory already exists; refusing to overwrite: {final_dir}")
    out_root.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{run_id}.tmp-", dir=out_root))
    logger = RunLogger(temp_dir / "run.log")
    logger.log("INFO", "RUN", f"run_start run_id={run_id} requested_first_target={first_target} git_commit={git['commit']} worktree_clean={git['worktree_clean']}")
    all_warnings: list[str] = []
    failure_reasons: list[str] = []
    target_metrics: dict[str, Any] = {}
    completed: dict[str, Any] = {}
    progress = TerminalProgress(total_stages=5)
    try:
        progress.start("preflight: hashes and frozen data")
        data = load_and_validate_data()
        for name, record in data["artifact_records"].items():
            logger.log("INFO", "RUN", f"artifact_valid name={name} path={record['path']} sha256={record['sha256']} row_count={record['row_count']}")
        import gpflow
        import scipy
        import tensorflow as tf
        import tensorflow_probability as tfp
        progress.start("environment and run configuration")
        tf.get_logger().addHandler(_PythonLogBridge(logger))
        env = _environment(gpflow, tf, tfp, scipy)
        if env["gpflow_default_float"] != "float64":
            gpflow.config.set_default_float(np.float64)
            env = _environment(gpflow, tf, tfp, scipy)
        config = _config(run_id, started, git, env, data)
        write_json(temp_dir / "config.json", config)
        logger.log("INFO", "RUN", "artifact_write config.json")
        logger.log("INFO", "RUN", f"environment={json.dumps(json_safe(env), sort_keys=True)}")
        logger.log("INFO", "RUN", "frozen_configuration=" + json.dumps(config["model"], sort_keys=True))
        for fit_number, target in enumerate(target_execution_order(first_target), start=1):
            progress.start(f"fit {target} ({fit_number}/2)")
            try:
                with warnings.catch_warnings(record=True) as python_warnings:
                    warnings.simplefilter("always")
                    metrics, output = _target_fit(target, data, run_id, logger, env)
                for item in python_warnings:
                    logger.log("WARNING", target, f"Python warning: {item.category.__name__}: {item.message}")
                target_metrics[target] = metrics
                completed[target] = output
            except Exception as exc:
                reason = f"{target}: {type(exc).__name__}: {exc}"
                failure_reasons.append(reason)
                logger.log("ERROR", target, f"target_failure {reason} traceback={traceback.format_exc()}")
                if target not in target_metrics:
                    target_metrics[target] = _failed_target_metrics()
                target_metrics[target]["warnings"] = list(target_metrics[target].get("warnings", []))
        progress.start("write and validate pilot artifacts")
        for target in TARGETS:
            if target not in target_metrics:
                target_metrics[target] = _failed_target_metrics()
        for target in TARGETS:
            if target in completed:
                suffix = target.lower()
                _write_predictions(temp_dir / f"predictions_{suffix}.csv", completed[target]["predictions"])
                write_json(temp_dir / f"model_summary_{suffix}.json", completed[target]["summary"])
                validate_prediction_file(temp_dir / f"predictions_{suffix}.csv", data["test_ids"])
                logger.log("INFO", target, f"artifact_write_valid predictions_{suffix}.csv rows={TEST_COUNT}")
        all_warnings = [warning for target in TARGETS for warning in target_metrics[target].get("warnings", [])]
        metrics_doc = {
            "schema_version": "flowmo-pilot-256-metrics-v1", "run_id": run_id,
            "pilot_status": "pass" if not failure_reasons and len(completed) == 2 else "fail",
            "failure_reasons": failure_reasons, "warnings": all_warnings,
            "targets": {target: target_metrics[target] for target in TARGETS},
        }
        write_json(temp_dir / "metrics.json", metrics_doc)
        logger.log("INFO", "RUN", "artifact_write metrics.json")
        # Validate strict JSON and target order before publishing.
        for filename in ("config.json", "metrics.json"):
            parsed = json.loads((temp_dir / filename).read_text(encoding="utf-8"), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            if filename == "config.json" and parsed["tasks"] != ["HOMO", "LUMO"]:
                raise PilotError("config.json tasks order differs from protocol")
            logger.log("INFO", "RUN", f"artifact_post_write_validation file={filename} status=pass")
        expected_files = {"config.json", "metrics.json", "run.log", "predictions_homo.csv", "predictions_lumo.csv", "model_summary_homo.json", "model_summary_lumo.json"}
        if metrics_doc["pilot_status"] == "pass" and {path.name for path in temp_dir.iterdir()} != expected_files:
            raise PilotError("Completed output directory does not contain exactly the required files")
        progress.finish_stage()
        if metrics_doc["pilot_status"] == "pass":
            logger.log("INFO", "RUN", f"run_end status=pass output={final_dir.relative_to(ROOT).as_posix()}")
            logger.close()
            # Same-volume rename publishes the fully validated directory atomically.
            temp_dir.rename(final_dir)
            return 0
        logger.log("ERROR", "RUN", f"run_end status=fail diagnostic_output={temp_dir.relative_to(ROOT).as_posix()}")
        return 1
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        failure_reasons.append(reason)
        logger.log("ERROR", "RUN", f"run_failure {reason} traceback={traceback.format_exc()}")
        # Preserve a strict-schema failure report and any diagnostics gathered so far.
        failure_metrics = {
            "schema_version": "flowmo-pilot-256-metrics-v1", "run_id": run_id, "pilot_status": "fail",
            "failure_reasons": failure_reasons, "warnings": all_warnings,
            "targets": {target: target_metrics.get(target, _failed_target_metrics()) for target in TARGETS},
        }
        try:
            write_json(temp_dir / "metrics.json", failure_metrics)
        except Exception:
            pass
        logger.log("ERROR", "RUN", f"run_end status=fail diagnostic_output={temp_dir.relative_to(ROOT).as_posix()}")
        return 1
    finally:
        progress.close()
        if not logger._stream.closed:
            logger.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS, required=True, help="Target fit to execute first; both targets always run")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return run_pilot(parse_args(argv).target)


if __name__ == "__main__":
    raise SystemExit(main())
