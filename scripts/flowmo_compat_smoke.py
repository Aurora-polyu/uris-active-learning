"""CPU-only compatibility check for the patched FlowMO SSK source."""

from __future__ import annotations

import sys
from pathlib import Path

import gpflow
import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from rdkit import Chem

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "vendor" / "FlowMO"))
from GP.kernels import SSK  # noqa: E402


def main() -> None:
    print(f"TensorFlow: {tf.__version__}")
    print(f"TensorFlow Probability: {tfp.__version__}")
    print(f"GPflow: {gpflow.__version__}")
    print(f"GPU devices: {tf.config.list_physical_devices('GPU')}")
    assert Chem.MolFromSmiles("CCO") is not None

    x_train = tf.constant([["CCO"], ["CCN"], ["CO"]])
    y_train = np.array([[0.0], [1.0], [0.4]], dtype=np.float64)
    kernel = SSK(
        alphabet=list("CON"),
        batch_size=100,
        gap_decay=0.46,
        match_decay=0.99,
        max_subsequence_length=2,
        maxlen=3,
    )
    kernel_matrix = kernel.K(x_train).numpy()
    print(f"kernel_matrix: {kernel_matrix.tolist()}")
    model = gpflow.models.GPR(
        data=(x_train, y_train),
        kernel=kernel,
        mean_function=gpflow.mean_functions.Constant(np.mean(y_train)),
        noise_variance=0.01,
    )
    initial_loss = float(model.training_loss())
    print(f"training_loss_before: {initial_loss:.6f}")
    result = gpflow.optimizers.Scipy().minimize(
        model.training_loss,
        model.trainable_variables,
        options={"maxiter": 100},
        compile=False,
    )
    print(f"optimizer_success: {result.success}")
    print(f"optimizer_message: {result.message}")
    print(f"training_loss_after: {float(model.training_loss()):.6f}")
    print(f"gap_decay: {float(kernel.gap_decay_param.numpy()):.12g}")
    print(f"match_decay: {float(kernel.match_decay_param.numpy()):.12g}")
    mean, variance = model.predict_f(tf.constant([["CN"]]))
    print(f"predictive_mean: {mean.numpy().ravel().tolist()}")
    print(f"predictive_variance: {variance.numpy().ravel().tolist()}")


if __name__ == "__main__":
    main()
