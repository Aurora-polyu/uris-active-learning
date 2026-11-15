"""Shared FlowMO SSK-GPR fitting and prediction primitives.

Both the original 256-molecule pilot and AL-v1 use this module so the model
initialization, optimizer call, prediction APIs, and warm-start semantics stay
in one place.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

ALPHABET = "()+-1234CFHN[]cnos"
MAXLEN = 57
EXPECTED_JITTER = 1e-6


class GPRFitError(RuntimeError):
    """Raised when the shared FlowMO model contract is violated."""


def standardize_target(y_train: np.ndarray) -> tuple[float, float, np.ndarray]:
    values = np.asarray(y_train, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise GPRFitError("Training labels must be a finite one-dimensional float64 array")
    mean = float(np.mean(values, dtype=np.float64))
    std = float(np.std(values, ddof=0, dtype=np.float64))
    if not math.isfinite(std) or std <= 0:
        raise GPRFitError("Training target standard deviation must be finite and positive")
    return mean, std, (values - mean) / std


def inverse_mean_variance(
    mean_z: np.ndarray, variance_z: np.ndarray, mean_train: float, std_train: float
) -> tuple[np.ndarray, np.ndarray]:
    mean_ev = mean_train + std_train * np.asarray(mean_z, dtype=np.float64)
    variance_ev2 = (std_train**2) * np.asarray(variance_z, dtype=np.float64)
    return mean_ev, variance_ev2


def rescale_likelihood_variance(
    old_variance_z2: float, old_std_ev: float, new_std_ev: float
) -> float:
    if not all(math.isfinite(value) and value > 0 for value in (old_variance_z2, old_std_ev, new_std_ev)):
        raise GPRFitError("Warm-start variance and target standard deviations must be finite and positive")
    result = old_variance_z2 * (old_std_ev / new_std_ev) ** 2
    if not math.isfinite(result) or result <= 0:
        raise GPRFitError("Rescaled likelihood variance must be finite and positive")
    return result


def _finite_float(value: Any, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise GPRFitError(f"{label} is not finite")
    return result


def _parameter_value(parameter: Any, label: str) -> float:
    dtype = parameter.dtype
    actual_dtype = np.dtype(dtype.as_numpy_dtype if hasattr(dtype, "as_numpy_dtype") else dtype)
    if actual_dtype != np.dtype(np.float64):
        raise GPRFitError(f"{label} dtype is {actual_dtype}; protocol requires float64")
    return _finite_float(parameter.numpy(), label)


def _parameter_state(model: Any) -> dict[str, float]:
    return {
        "gap_decay": _parameter_value(model.kernel.gap_decay_param, "gap_decay"),
        "match_decay": _parameter_value(model.kernel.match_decay_param, "match_decay"),
        "likelihood_variance_z2": _parameter_value(model.likelihood.variance, "likelihood variance"),
        "constant_mean_z": _parameter_value(model.mean_function.c, "constant mean"),
    }


def _parameter_records(model: Any, initial: dict[str, float], final: dict[str, float]) -> list[dict[str, Any]]:
    paths = (
        ("kernel.gap_decay_param", model.kernel.gap_decay_param, "gap_decay", "(0, 1) logistic"),
        ("kernel.match_decay_param", model.kernel.match_decay_param, "match_decay", "(0, 1) logistic"),
        ("likelihood.variance", model.likelihood.variance, "likelihood_variance_z2", "positive"),
        ("mean_function.c", model.mean_function.c, "constant_mean_z", "identity"),
    )
    return [
        {
            "path": path,
            "constrained_name": name,
            "shape": list(parameter.shape),
            "dtype": str(parameter.dtype),
            "transform": transform,
            "initial_value": initial[name],
            "final_value": final[name],
        }
        for path, parameter, name, transform in paths
    ]


@dataclass
class GPRFit:
    model: Any
    kernel_matrix: np.ndarray
    target_mean_ev: float
    target_std_ev: float
    y_train_standardized: np.ndarray
    jitter: float
    initial_parameters: dict[str, float]
    learned_parameters: dict[str, float]
    trainable_parameters: list[dict[str, Any]]
    initial_loss: float
    final_loss: float
    optimizer_result: Any
    optimization_runtime_seconds: float
    warnings: list[str]


def fit_target_gpr(
    train_smiles: list[str],
    y_train_raw: np.ndarray,
    *,
    warm_start: dict[str, float] | None = None,
    previous_target_std_ev: float | None = None,
    on_optimization_start: Callable[[float], None] | None = None,
    assign_match_decay: Callable[[Any, float], None] | None = None,
) -> GPRFit:
    """Standardize labels, build the frozen SSK-GPR, and optimize once.

    `warm_start` contains the previous round's learned constrained parameters.
    Kernel values carry directly; likelihood variance is rescaled for the new
    target standard deviation; the current standardized mean is always reset.
    """
    import gpflow
    import tensorflow as tf
    from GP.kernels import SSK

    if len(train_smiles) != len(y_train_raw) or not train_smiles:
        raise GPRFitError("Training SMILES and target lengths must match and be non-empty")
    if any(not isinstance(smiles, str) or not smiles for smiles in train_smiles):
        raise GPRFitError("Training SMILES must be non-empty strings")

    target_mean, target_std, y_z = standardize_target(y_train_raw)
    y_train = y_z.reshape(-1, 1).astype(np.float64)
    gpflow.config.set_default_float(np.float64)
    if np.dtype(gpflow.config.default_float()) != np.dtype(np.float64):
        raise GPRFitError("GPflow default dtype is not float64")
    jitter = float(gpflow.config.default_jitter())
    if not math.isclose(jitter, EXPECTED_JITTER, rel_tol=0.0, abs_tol=0.0):
        raise GPRFitError(f"GPflow default jitter differs from frozen 1e-6: {jitter}")

    x_train = tf.constant(np.asarray(train_smiles, dtype=str).reshape(-1, 1))
    kernel = SSK(
        alphabet=list(ALPHABET), batch_size=100, gap_decay=0.46, match_decay=0.99,
        max_subsequence_length=5, maxlen=MAXLEN,
    )
    kernel_matrix = np.asarray(kernel.K(x_train).numpy())
    if kernel_matrix.dtype != np.float64 or not np.isfinite(kernel_matrix).all():
        raise GPRFitError("Training kernel matrix must be finite float64")
    if kernel_matrix.shape != (len(train_smiles), len(train_smiles)):
        raise GPRFitError(f"Training kernel matrix has invalid shape {kernel_matrix.shape}")
    symmetry = float(np.max(np.abs(kernel_matrix - kernel_matrix.T)))
    diagonal = float(np.max(np.abs(np.diag(kernel_matrix) - 1.0)))
    if symmetry > 1e-12 or diagonal > 1e-12:
        raise GPRFitError(f"Training kernel validation failed (symmetry={symmetry}, diagonal={diagonal})")

    mean_initial = float(np.mean(y_train, dtype=np.float64))
    model = gpflow.models.GPR(
        data=(x_train, y_train), kernel=kernel,
        mean_function=gpflow.mean_functions.Constant(mean_initial), noise_variance=0.01,
    )
    if len(model.trainable_variables) != 4:
        raise GPRFitError(f"Expected exactly four trainable model variables, got {len(model.trainable_variables)}")

    warm_start_warnings: list[str] = []
    if warm_start is not None:
        if previous_target_std_ev is None:
            raise GPRFitError("Warm start requires the previous target standard deviation")
        required = {"gap_decay", "match_decay", "likelihood_variance_z2"}
        if not required.issubset(warm_start):
            raise GPRFitError(f"Warm-start parameters lack {sorted(required - set(warm_start))}")
        model.kernel.gap_decay_param.assign(float(warm_start["gap_decay"]))
        match_decay = float(warm_start["match_decay"])
        if assign_match_decay is None:
            model.kernel.match_decay_param.assign(match_decay)
        else:
            assign_match_decay(model.kernel.match_decay_param, match_decay)
        requested_variance = rescale_likelihood_variance(
            float(warm_start["likelihood_variance_z2"]),
            float(previous_target_std_ev), target_std,
        )
        variance_lower_bound = float(model.likelihood.variance_lower_bound)
        inverse_safe_floor = max(
            variance_lower_bound + 1e-12,
            math.nextafter(variance_lower_bound, math.inf),
        )
        if requested_variance < inverse_safe_floor:
            # Very small values can underflow in GPflow/TFP's positive-transform
            # inverse even when they are mathematically above its lower bound.
            # Preserve the requested value in diagnostics and use a stable floor.
            assigned_variance = inverse_safe_floor
            warm_start_warnings.append(
                "Protocol amendment: rescaled likelihood variance "
                f"{requested_variance:.17g} is below the GPflow Gaussian likelihood's "
                f"inverse-safe floor ({inverse_safe_floor:.17g}; exclusive lower bound "
                f"{variance_lower_bound:.17g}); initialized at the floor."
            )
        else:
            assigned_variance = requested_variance
        model.likelihood.variance.assign(assigned_variance)
        # The model was constructed with the mean of the current standardized labels.
        # Never transfer the previous round's learned constant mean.

    initial = _parameter_state(model)
    initial_loss_tensor = model.training_loss()
    if initial_loss_tensor.dtype != tf.float64:
        raise GPRFitError(f"Initial loss dtype is {initial_loss_tensor.dtype}; protocol requires float64")
    initial_loss = _finite_float(initial_loss_tensor.numpy(), "initial loss")
    if on_optimization_start is not None:
        on_optimization_start(initial_loss)

    started = time.monotonic()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = gpflow.optimizers.Scipy().minimize(
            model.training_loss, model.trainable_variables,
            options={"maxiter": 100}, compile=False,
        )
    optimization_runtime = time.monotonic() - started
    target_warnings = warm_start_warnings + [
        f"Python warning: {item.category.__name__}: {item.message}" for item in caught
    ]

    final_loss_tensor = model.training_loss()
    if final_loss_tensor.dtype != tf.float64:
        raise GPRFitError(f"Final loss dtype is {final_loss_tensor.dtype}; protocol requires float64")
    final_loss = _finite_float(final_loss_tensor.numpy(), "final loss")
    learned = _parameter_state(model)
    if not bool(getattr(result, "success", False)):
        target_warnings.append(
            f"Optimizer non-success status={getattr(result, 'status', None)} "
            f"message={getattr(result, 'message', None)}"
        )

    return GPRFit(
        model=model,
        kernel_matrix=kernel_matrix,
        target_mean_ev=target_mean,
        target_std_ev=target_std,
        y_train_standardized=y_train,
        jitter=jitter,
        initial_parameters=initial,
        learned_parameters=learned,
        trainable_parameters=_parameter_records(model, initial, learned),
        initial_loss=initial_loss,
        final_loss=final_loss,
        optimizer_result=result,
        optimization_runtime_seconds=optimization_runtime,
        warnings=target_warnings,
    )


@dataclass
class GPRPrediction:
    latent_mean_z: np.ndarray
    latent_variance_z2: np.ndarray
    observation_mean_z: np.ndarray | None
    observation_variance_z2: np.ndarray | None
    runtime_seconds: float


def predict_gpr(model: Any, smiles: list[str], *, include_observation: bool = True) -> GPRPrediction:
    """Predict latent uncertainty and optionally observation uncertainty."""
    import tensorflow as tf

    if any(not isinstance(value, str) or not value for value in smiles):
        raise GPRFitError("Prediction SMILES must be non-empty strings")
    x = tf.constant(np.asarray(smiles, dtype=str).reshape(-1, 1))
    started = time.monotonic()
    mean_f, variance_f = model.predict_f(x, full_cov=False, full_output_cov=False)
    mean_f_np, variance_f_np = np.asarray(mean_f.numpy()), np.asarray(variance_f.numpy())
    if include_observation:
        mean_y, variance_y = model.predict_y(x, full_cov=False, full_output_cov=False)
        mean_y_np, variance_y_np = np.asarray(mean_y.numpy()), np.asarray(variance_y.numpy())
    else:
        mean_y_np = variance_y_np = None
    runtime = time.monotonic() - started

    expected_shape = (len(smiles), 1)
    arrays = [("latent mean", mean_f_np), ("latent variance", variance_f_np)]
    if include_observation:
        arrays.extend((("observation mean", mean_y_np), ("observation variance", variance_y_np)))
    for label, values in arrays:
        if values is None or values.dtype != np.float64 or values.shape != expected_shape or not np.isfinite(values).all():
            raise GPRFitError(f"{label} must be finite float64 with shape {expected_shape}")
    return GPRPrediction(
        latent_mean_z=mean_f_np,
        latent_variance_z2=variance_f_np,
        observation_mean_z=mean_y_np,
        observation_variance_z2=variance_y_np,
        runtime_seconds=runtime,
    )
