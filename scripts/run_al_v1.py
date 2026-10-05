#!/usr/bin/env python3
"""Run AL-v1 paired uncertainty-guided and frozen-random trajectories."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import sys
import tempfile
import time
import traceback
import warnings
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor" / "FlowMO"))

from scripts import al_v1_common as al
from scripts import flowmo_gpr as gpr
from scripts import run_flowmo_pilot_256 as pilot

TARGETS = ("HOMO", "LUMO")
STRATEGIES = ("AL", "random")
METRIC_FIELDS = [
    "strategy", "labels", "homo_rmse_ev", "homo_mae_ev", "lumo_rmse_ev", "lumo_mae_ev",
    "homo_coverage_95", "lumo_coverage_95", "fit_runtime_seconds",
    "test_prediction_runtime_seconds", "acquisition_prediction_runtime_seconds",
    "round_runtime_seconds", "cumulative_runtime_seconds",
]
PREDICTION_FIELDS = [
    "strategy", "labels", "target", "molecule_id", "smiles", "y_true_ev", "y_pred_ev",
    "latent_variance_ev2", "latent_std_ev", "predictive_variance_ev2",
    "predictive_std_ev", "lower_95_ev", "upper_95_ev", "covered_95",
]
SELECTION_FIELDS = [
    "strategy", "labels_before", "labels_after", "selection_rank", "molecule_id", "acquisition_score_ev",
]


def _parse_json(content: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(content.decode("utf-8"), parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise al.ALV1Error(f"Invalid JSON in {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise al.ALV1Error(f"{label} must contain a JSON object")
    return value


def _expected_seed_references() -> dict[str, dict[str, Any]]:
    return {
        "dataset": {"path": pilot.ARTIFACTS["dataset"][0], "row_count": 3239, "sha256": pilot.ARTIFACTS["dataset"][1]},
        "pool": {"path": pilot.ARTIFACTS["pool"][0], "row_count": 2591, "sha256": pilot.ARTIFACTS["pool"][1]},
        "test": {"path": pilot.ARTIFACTS["test"][0], "row_count": 648, "sha256": pilot.ARTIFACTS["test"][1]},
        "al_protocol": {"path": al.AL_PROTOCOL_PATH, "sha256": al.REFERENCE_HASHES[al.AL_PROTOCOL_PATH]},
        "flowmo_pilot_protocol": {"path": pilot.PROTOCOL, "sha256": al.REFERENCE_HASHES[pilot.PROTOCOL]},
        "flowmo_patch": {"path": pilot.PATCH_PATH, "sha256": pilot.PATCH_SHA256},
        "requirements_lock": {"path": pilot.LOCK_PATH, "sha256": pilot.LOCK_SHA256},
        "flowmo_source": {"commit": pilot.FLOWMO_COMMIT},
    }


def _load_frozen_artifacts(commit: str, warnings_out: list[str]) -> tuple[dict[str, bytes], dict[str, Any]]:
    contents = {
        path: al.load_committed_artifact(path, warnings_out, commit)
        for path in al.MANIFEST_CONFIG_PATHS
    }
    ledger = _parse_json(contents[al.SEED_LEDGER_PATH], al.SEED_LEDGER_PATH)
    initial_ids = al.parse_id_csv(contents[al.INITIAL_MANIFEST_PATH], al.INITIAL_MANIFEST_PATH)
    random_ids = al.parse_id_csv(contents[al.RANDOM_MANIFEST_PATH], al.RANDOM_MANIFEST_PATH)
    scientific = _parse_json(contents[al.SCIENTIFIC_CONFIG_PATH], al.SCIENTIFIC_CONFIG_PATH)
    acquisition = _parse_json(contents[al.ACQUISITION_CONFIG_PATH], al.ACQUISITION_CONFIG_PATH)
    environment = _parse_json(contents[al.ENVIRONMENT_PATH], al.ENVIRONMENT_PATH)
    return contents, {
        "seed_ledger": ledger,
        "initial_ids": initial_ids,
        "random_ids": random_ids,
        "scientific_config": scientific,
        "acquisition_config": acquisition,
        "environment": environment,
    }


def preflight(mode: str = "development", reference_commit: str | None = None) -> dict[str, Any]:
    if mode not in al.MODE_CHOICES:
        raise al.ALV1Error(f"Unsupported mode: {mode}")
    warnings_out: list[str] = []
    policy_commit = al.check_execution_files(mode, reference_commit, warnings_out)
    manifest_commit = policy_commit if mode == "frozen-final" else "HEAD"
    contents, frozen = _load_frozen_artifacts(manifest_commit, warnings_out)

    # The pilot loader supplies the established dataset, SMILES, label, and
    # complete/disjoint split checks. AL-v1 leaves fixed-reference SHA checks
    # to the explicit mode policy below.
    try:
        data = pilot.load_and_validate_data(verify_hashes=False)
    except pilot.PilotError as exc:
        raise al.ALV1Error(str(exc)) from exc
    al.validate_manifest_content(
        pool_ids=data["pool_ids"],
        test_ids=data["test_ids"],
        seed_ledger=frozen["seed_ledger"],
        initial_ids=frozen["initial_ids"],
        random_ids=frozen["random_ids"],
    )
    al.validate_config_semantics(frozen["scientific_config"], frozen["acquisition_config"])
    expected_inputs = _expected_seed_references()
    recorded_inputs = frozen["seed_ledger"].get("inputs")
    if not isinstance(recorded_inputs, dict) or set(recorded_inputs) != set(expected_inputs):
        raise al.ALV1Error("Seed ledger input reference entries differ from the AL-v1 protocol contract")
    for name, expected in expected_inputs.items():
        recorded = recorded_inputs.get(name)
        if not isinstance(recorded, dict):
            raise al.ALV1Error(f"Seed ledger input reference {name} is malformed")
        if name == "flowmo_source":
            if recorded.get("commit") != expected["commit"]:
                raise al.ALV1Error("Seed ledger FlowMO source commit differs from the AL-v1 model contract")
        else:
            if recorded.get("path") != expected["path"]:
                raise al.ALV1Error(f"Seed ledger input path for {name} differs from the AL-v1 protocol contract")
            if "row_count" in expected and recorded.get("row_count") != expected["row_count"]:
                raise al.ALV1Error(f"Seed ledger row count for {name} differs from the AL-v1 protocol contract")
            recorded_hash = recorded.get("sha256")
            if not isinstance(recorded_hash, str) or len(recorded_hash) != 64:
                raise al.ALV1Error(f"Seed ledger reference hash for {name} is malformed")
            if recorded_hash != expected.get("sha256"):
                warnings_out.append(
                    f"Seed ledger reference hash for {name} differs from the AL-v1 reference; "
                    "the recorded value is retained in provenance."
                )
    if frozen["environment"].get("schema_version") != "al-v1-environment-v1":
        raise al.ALV1Error("Environment artifact schema differs from AL-v1")

    actual_environment = al.environment_snapshot()
    actual_environment["schema_version"] = "al-v1-environment-v1"
    if actual_environment != frozen["environment"]:
        message = "Runtime environment differs from the committed AL-v1 environment metadata"
        if mode == "frozen-final":
            raise al.ALV1Error(message)
        warnings_out.append(message)

    hash_contents = dict(contents)
    hash_contents[al.AL_PROTOCOL_PATH] = (ROOT / al.AL_PROTOCOL_PATH).read_bytes()
    hash_contents[pilot.PROTOCOL] = (ROOT / pilot.PROTOCOL).read_bytes()
    hash_records = al.inspect_reference_hashes(
        mode=mode, warnings_out=warnings_out, committed_contents=hash_contents,
    )
    flowmo_revision = al.run_git(["-C", "vendor/FlowMO", "rev-parse", "HEAD"]).stdout.strip()
    if flowmo_revision != pilot.FLOWMO_COMMIT:
        raise al.ALV1Error(
            f"FlowMO source revision differs from the validated model source: {flowmo_revision}"
        )
    flowmo_git_status = al.run_git([
        "-C", "vendor/FlowMO", "status", "--porcelain=v1", "--untracked-files=all",
    ]).stdout
    flowmo_changed_paths = al.check_flowmo_worktree_status(
        mode=mode, status_porcelain=flowmo_git_status, warnings_out=warnings_out,
    )
    patch_bytes = (ROOT / pilot.PATCH_PATH).read_bytes()
    applied_patch = al.run_git(
        ["-C", "vendor/FlowMO", "diff", "--binary", "HEAD", "--", "GP/kernels.py"]
    ).stdout.encode("utf-8")
    patch_applied_matches = al.check_applied_flowmo_patch(
        mode=mode, tracked_patch=patch_bytes, applied_patch=applied_patch, warnings_out=warnings_out,
    )
    git_state = al.current_git_state()
    for message in warnings_out:
        al.warn_prominently(message)
    return {
        "mode": mode,
        "reference_commit": policy_commit,
        "git": git_state,
        "warnings": warnings_out,
        "hashes": hash_records,
        "flowmo_source": {
            "expected_commit": pilot.FLOWMO_COMMIT,
            "actual_commit": flowmo_revision,
            "git_status_porcelain": flowmo_git_status,
            "changed_paths": flowmo_changed_paths,
            "tracked_patch_sha256": al.sha256_bytes(patch_bytes),
            "applied_patch_sha256": al.sha256_bytes(applied_patch),
            "applied_patch_matches_file": patch_applied_matches,
        },
        "environment": actual_environment,
        "data": data,
        "initial_ids": frozen["initial_ids"],
        "random_ids": frozen["random_ids"],
        "seed_ledger": frozen["seed_ledger"],
        "scientific_config": frozen["scientific_config"],
        "acquisition_config": frozen["acquisition_config"],
    }


def _variance_diagnostics(latent_var_ev2: np.ndarray, predictive_var_ev2: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    counts: dict[str, Any] = {}
    for name, variance in (("latent", latent_var_ev2), ("predictive", predictive_var_ev2)):
        material = int(np.count_nonzero(variance < -1e-10))
        roundoff = int(np.count_nonzero((variance < 0) & (variance >= -1e-10)))
        counts[name] = {"material_negative": material, "roundoff_negative": roundoff}
        if material:
            raise al.ALV1Error(f"{name} variance has materially negative values")
    if np.any(predictive_var_ev2 + 1e-10 < latent_var_ev2):
        raise al.ALV1Error("Observation predictive variance is smaller than latent variance beyond tolerance")
    return np.maximum(latent_var_ev2, 0.0), np.maximum(predictive_var_ev2, 0.0), counts


def _optimizer_fields(result: Any) -> dict[str, Any]:
    return {
        "success": getattr(result, "success", None),
        "status": getattr(result, "status", None),
        "message": str(getattr(result, "message", "")),
        "nit": getattr(result, "nit", None),
        "nfev": getattr(result, "nfev", None),
        "fun": getattr(result, "fun", None),
    }


def _evaluate_test(target: str, fit: gpr.GPRFit, test_rows: list[dict[str, str]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    test_smiles = [row["smiles_canonical"] for row in test_rows]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        predicted = gpr.predict_gpr(fit.model, test_smiles, include_observation=True)
    fit.warnings.extend(
        f"Python warning: {item.category.__name__}: {item.message}"
        for item in caught
    )
    mean_f_ev, latent_var_ev2 = gpr.inverse_mean_variance(
        predicted.latent_mean_z[:, 0], predicted.latent_variance_z2[:, 0],
        fit.target_mean_ev, fit.target_std_ev,
    )
    mean_y_ev, predictive_var_ev2 = gpr.inverse_mean_variance(
        predicted.observation_mean_z[:, 0], predicted.observation_variance_z2[:, 0],
        fit.target_mean_ev, fit.target_std_ev,
    )
    agreement = float(np.max(np.abs(mean_f_ev - mean_y_ev)))
    tolerance = 1e-10 * max(1.0, float(np.max(np.abs(mean_y_ev))))
    if agreement > tolerance:
        raise al.ALV1Error(f"{target} predict_f and predict_y means disagree: {agreement} > {tolerance}")
    latent_used, predictive_used, variance_counts = _variance_diagnostics(latent_var_ev2, predictive_var_ev2)
    latent_std = np.sqrt(latent_used)
    predictive_std = np.sqrt(predictive_used)
    lower = mean_y_ev - 1.96 * predictive_std
    upper = mean_y_ev + 1.96 * predictive_std
    y_true = np.asarray([float(row[target]) for row in test_rows], dtype=np.float64)
    if not np.isfinite(y_true).all():
        raise al.ALV1Error(f"{target} test labels contain non-finite values")
    covered = (lower <= y_true) & (y_true <= upper)
    rmse = float(np.sqrt(np.mean(np.square(mean_y_ev - y_true), dtype=np.float64)))
    mae = float(np.mean(np.abs(mean_y_ev - y_true), dtype=np.float64))
    coverage = float(np.mean(covered))
    if not all(np.isfinite(values).all() for values in (
        mean_y_ev, latent_used, predictive_used, latent_std, predictive_std, lower, upper,
    )):
        raise al.ALV1Error(f"{target} test predictions or intervals contain NaN/Inf")
    prediction_rows = [
        {
            "target": target,
            "molecule_id": row["identifier"],
            "smiles": row["smiles_canonical"],
            "y_true_ev": y_true[index],
            "y_pred_ev": mean_y_ev[index],
            "latent_variance_ev2": latent_used[index],
            "latent_std_ev": latent_std[index],
            "predictive_variance_ev2": predictive_used[index],
            "predictive_std_ev": predictive_std[index],
            "lower_95_ev": lower[index],
            "upper_95_ev": upper[index],
            "covered_95": bool(covered[index]),
        }
        for index, row in enumerate(test_rows)
    ]
    metrics = {
        "rmse_ev": rmse,
        "mae_ev": mae,
        "coverage_95": coverage,
        "covered_count": int(covered.sum()),
        "test_count": len(test_rows),
        "test_prediction_runtime_seconds": predicted.runtime_seconds,
        "latent_variance_ev2_min": float(np.min(latent_var_ev2)),
        "latent_variance_ev2_max": float(np.max(latent_var_ev2)),
        "predictive_variance_ev2_min": float(np.min(predictive_var_ev2)),
        "predictive_variance_ev2_max": float(np.max(predictive_var_ev2)),
    }
    diagnostic = {
        "target": target,
        "n_train": len(fit.y_train_standardized),
        "target_mean_train_ev": fit.target_mean_ev,
        "target_std_train_ev": fit.target_std_ev,
        "initial_parameters": fit.initial_parameters,
        "learned_parameters": {
            **fit.learned_parameters,
            "likelihood_variance_ev2": fit.target_std_ev**2 * fit.learned_parameters["likelihood_variance_z2"],
        },
        "optimizer": {
            "initial_loss": fit.initial_loss,
            "final_loss": fit.final_loss,
            "runtime_seconds": fit.optimization_runtime_seconds,
            **_optimizer_fields(fit.optimizer_result),
        },
        "prediction": {
            "runtime_seconds": predicted.runtime_seconds,
            "latent_mean_shape": list(predicted.latent_mean_z.shape),
            "latent_variance_shape": list(predicted.latent_variance_z2.shape),
            "observation_mean_shape": list(predicted.observation_mean_z.shape),
            "observation_variance_shape": list(predicted.observation_variance_z2.shape),
            "mean_agreement_max_abs_ev": agreement,
            "variance_counts": variance_counts,
            "latent_variance_ev2_min_raw": float(np.min(latent_var_ev2)),
            "latent_variance_ev2_max": float(np.max(latent_var_ev2)),
            "predictive_variance_ev2_min_raw": float(np.min(predictive_var_ev2)),
            "predictive_variance_ev2_max": float(np.max(predictive_var_ev2)),
        },
        "kernel": {
            "shape": list(fit.kernel_matrix.shape),
            "symmetry_max_abs": float(np.max(np.abs(fit.kernel_matrix - fit.kernel_matrix.T))),
            "unit_diagonal_max_abs": float(np.max(np.abs(np.diag(fit.kernel_matrix) - 1.0))),
        },
        "jitter": fit.jitter,
        "trainable_parameters": fit.trainable_parameters,
        "warnings": fit.warnings,
    }
    return {**metrics, "diagnostic": diagnostic}, prediction_rows


def acquisition_order(
    ids: list[str], homo_variance_ev2: np.ndarray, lumo_variance_ev2: np.ndarray, batch_size: int = al.BATCH_SIZE
) -> tuple[list[str], dict[str, float]]:
    if len(ids) != len(homo_variance_ev2) or len(ids) != len(lumo_variance_ev2):
        raise al.ALV1Error("Acquisition ID and variance lengths differ")
    score = np.sqrt(np.asarray(homo_variance_ev2) + np.asarray(lumo_variance_ev2))
    if not np.isfinite(score).all() or np.any(score < 0):
        raise al.ALV1Error("Acquisition scores must be finite and non-negative")
    ordered_indices = sorted(range(len(ids)), key=lambda index: (-float(score[index]), int(ids[index])))
    selected = [ids[index] for index in ordered_indices[:batch_size]]
    return selected, {molecule_id: float(score[index]) for index, molecule_id in enumerate(ids)}


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            output = {}
            for key in fields:
                value = row.get(key)
                if isinstance(value, (float, np.floating)):
                    output[key] = format(float(value), ".17g")
                elif isinstance(value, (bool, np.bool_)):
                    output[key] = "true" if value else "false"
                elif value is None:
                    output[key] = ""
                else:
                    output[key] = value
            writer.writerow(output)


def _validate_serialized_outputs(out_dir: Path) -> None:
    contracts = {
        "metrics.csv": (METRIC_FIELDS, len(STRATEGIES) * len(al.BUDGETS)),
        "learning_curves.csv": (METRIC_FIELDS, len(STRATEGIES) * len(al.BUDGETS)),
        "predictions.csv": (PREDICTION_FIELDS, len(STRATEGIES) * len(al.BUDGETS) * len(TARGETS) * 648),
        "selections.csv": (SELECTION_FIELDS, len(STRATEGIES) * 3 * al.BATCH_SIZE),
    }
    for name, (fields, expected_count) in contracts.items():
        with (out_dir / name).open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != fields:
                raise al.ALV1Error(f"Serialized {name} columns differ from the output contract")
            rows = list(reader)
        if len(rows) != expected_count or any(
            None in row or any(row.get(field) is None for field in fields)
            for row in rows
        ):
            raise al.ALV1Error(f"Serialized {name} row count or field count is invalid")
        if name in ("metrics.csv", "learning_curves.csv"):
            numeric_fields = fields[2:]
        elif name == "predictions.csv":
            numeric_fields = fields[5:13]
        else:
            numeric_fields = ("labels_before", "labels_after", "selection_rank")
        for row in rows:
            for field in numeric_fields:
                try:
                    value = float(row[field])
                except (TypeError, ValueError) as exc:
                    raise al.ALV1Error(f"Serialized {name} has a non-numeric {field}") from exc
                if not math.isfinite(value):
                    raise al.ALV1Error(f"Serialized {name} has a non-finite {field}")
            if name == "predictions.csv" and row["covered_95"] not in ("true", "false"):
                raise al.ALV1Error("Serialized prediction coverage flag is invalid")
            if name == "selections.csv" and row["strategy"] == "AL":
                try:
                    score = float(row["acquisition_score_ev"])
                except (TypeError, ValueError) as exc:
                    raise al.ALV1Error("Serialized AL selection score is missing or invalid") from exc
                if not math.isfinite(score) or score < 0:
                    raise al.ALV1Error("Serialized AL selection score is invalid")
            elif name == "selections.csv" and row["acquisition_score_ev"] != "":
                raise al.ALV1Error("Serialized random selection must not have an acquisition score")
    try:
        run_config = _parse_json((out_dir / "config.json").read_bytes(), "run config output")
        diagnostics = _parse_json((out_dir / "model_diagnostics.json").read_bytes(), "model diagnostics output")
    except OSError as exc:
        raise al.ALV1Error(f"Serialized AL-v1 JSON output is missing: {exc}") from exc
    if run_config.get("schema_version") != "al-v1-run-config-v1":
        raise al.ALV1Error("Serialized AL-v1 run config schema is invalid")
    models = diagnostics.get("models")
    if (
        diagnostics.get("schema_version") != "al-v1-model-diagnostics-v1"
        or not isinstance(models, list)
        or len(models) != len(STRATEGIES) * len(al.BUDGETS) * len(TARGETS)
    ):
        raise al.ALV1Error("Serialized AL-v1 model diagnostics are incomplete or invalid")


def _svg_chart(path: Path, title: str, ylabel: str, series: list[tuple[str, list[float]]], *, fixed_y_max: float | None = None) -> None:
    width, height = 760, 460
    left, right, top, bottom = 78, 28, 56, 110
    plot_w, plot_h = width - left - right, height - top - bottom
    values = [value for _, data in series for value in data]
    ymax = fixed_y_max if fixed_y_max is not None else max(values + [0.01]) * 1.12
    ymin = 0.0
    if ymax <= ymin:
        ymax = 1.0
    colors = ("#2563eb", "#dc2626", "#059669", "#9333ea")
    xvals = list(al.BUDGETS)
    x = lambda index: left + index * plot_w / max(1, len(xvals) - 1)
    y = lambda value: top + (ymax - value) / (ymax - ymin) * plot_h
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-family="sans-serif" font-size="18">{html.escape(title)}</text>',
    ]
    for tick in range(6):
        value = ymax * tick / 5
        yy = y(value)
        lines.append(f'<line x1="{left}" y1="{yy:.2f}" x2="{width-right}" y2="{yy:.2f}" stroke="#e5e7eb"/>')
        lines.append(f'<text x="{left-10}" y="{yy+4:.2f}" text-anchor="end" font-family="sans-serif" font-size="11">{value:.3g}</text>')
    lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}" stroke="#374151"/>')
    lines.append(f'<line x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}" stroke="#374151"/>')
    for index, budget in enumerate(xvals):
        xx = x(index)
        lines.append(f'<line x1="{xx:.2f}" y1="{height-bottom}" x2="{xx:.2f}" y2="{height-bottom+5}" stroke="#374151"/>')
        lines.append(f'<text x="{xx:.2f}" y="{height-bottom+22}" text-anchor="middle" font-family="sans-serif" font-size="12">{budget}</text>')
    lines.append(f'<text x="{left+plot_w/2:.2f}" y="{height-18}" text-anchor="middle" font-family="sans-serif" font-size="13">Labelled molecules</text>')
    lines.append(f'<text transform="translate(20 {top+plot_h/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="13">{html.escape(ylabel)}</text>')
    for sidx, (label, values_for_series) in enumerate(series):
        points = " ".join(f"{x(index):.2f},{y(value):.2f}" for index, value in enumerate(values_for_series))
        color = colors[sidx % len(colors)]
        lines.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for index, value in enumerate(values_for_series):
            lines.append(f'<circle cx="{x(index):.2f}" cy="{y(value):.2f}" r="4" fill="{color}"/>')
        legend_x = left + (sidx % 2) * 255
        legend_y = top + plot_h + 24 + (sidx // 2) * 17
        lines.append(f'<line x1="{legend_x}" y1="{legend_y-4}" x2="{legend_x+22}" y2="{legend_y-4}" stroke="{color}" stroke-width="2.5"/>')
        lines.append(f'<text x="{legend_x+28}" y="{legend_y}" font-family="sans-serif" font-size="11">{html.escape(label)}</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    ET.parse(path)


def _make_plots(out_dir: Path, metrics: list[dict[str, Any]]) -> list[str]:
    keyed = {(row["strategy"], row["labels"]): row for row in metrics}
    plots = []
    for target in TARGETS:
        metric = f"{target.lower()}_rmse_ev"
        name = f"{target.lower()}_rmse.svg"
        _svg_chart(out_dir / name, f"{target} RMSE vs labelled molecules", "RMSE (eV)", [
            (strategy, [float(keyed[(strategy, n)][metric]) for n in al.BUDGETS])
            for strategy in STRATEGIES
        ])
        plots.append(name)
    for suffix, title, metric, ylabel, fixed in (
        ("mae", "HOMO/LUMO MAE vs labelled molecules", "mae_ev", "MAE (eV)", None),
        ("coverage_95", "HOMO/LUMO 95% predictive coverage", "coverage_95", "Coverage", 1.0),
    ):
        series = []
        for target in TARGETS:
            for strategy in STRATEGIES:
                key = f"{target.lower()}_{metric}"
                series.append((f"{target} {strategy}", [float(keyed[(strategy, n)][key]) for n in al.BUDGETS]))
        name = f"{suffix}.svg"
        _svg_chart(out_dir / name, title, ylabel, series, fixed_y_max=fixed)
        plots.append(name)
    return plots


def _validate_run_outputs(
    out_dir: Path,
    metrics: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    selections: list[dict[str, Any]],
    model_diagnostics: list[dict[str, Any]],
    plot_names: list[str],
    expected_test_ids: list[str],
    expected_pool_ids: list[str],
    initial_ids: list[str],
    random_order_ids: list[str],
) -> None:
    if len(metrics) != 8 or len(predictions) != 2 * len(al.BUDGETS) * len(TARGETS) * 648:
        raise al.ALV1Error("AL-v1 result row counts do not match the protocol")
    if len(selections) != 2 * 3 * al.BATCH_SIZE or len(model_diagnostics) != 2 * len(al.BUDGETS) * len(TARGETS):
        raise al.ALV1Error("AL-v1 selection/diagnostic row counts do not match the protocol")
    for row in predictions:
        for key in PREDICTION_FIELDS:
            if row.get(key) is None:
                raise al.ALV1Error(f"Missing prediction output field {key}")
        for key in PREDICTION_FIELDS[5:13]:
            if not math.isfinite(float(row[key])):
                raise al.ALV1Error(f"Non-finite prediction output field {key}")
        if float(row["latent_variance_ev2"]) < 0 or float(row["predictive_variance_ev2"]) < 0:
            raise al.ALV1Error("Emitted prediction variance is negative")
        if float(row["latent_std_ev"]) < 0 or float(row["predictive_std_ev"]) < 0:
            raise al.ALV1Error("Emitted prediction standard deviation is negative")
        if float(row["lower_95_ev"]) > float(row["upper_95_ev"]):
            raise al.ALV1Error("Emitted prediction interval bounds are reversed")
    metric_keys = [(row["strategy"], row["labels"]) for row in metrics]
    expected_metric_keys = [(strategy, budget) for strategy in STRATEGIES for budget in al.BUDGETS]
    if sorted(metric_keys) != sorted(expected_metric_keys) or len(set(metric_keys)) != len(metric_keys):
        raise al.ALV1Error("AL-v1 metrics do not cover each strategy/budget exactly once")
    for row in metrics:
        for key in METRIC_FIELDS[2:]:
            if not math.isfinite(float(row[key])):
                raise al.ALV1Error(f"Non-finite metric output field {key}")
        if any(float(row[key]) < 0 for key in (
            "homo_rmse_ev", "homo_mae_ev", "lumo_rmse_ev", "lumo_mae_ev",
            "fit_runtime_seconds", "test_prediction_runtime_seconds",
            "acquisition_prediction_runtime_seconds", "round_runtime_seconds",
            "cumulative_runtime_seconds",
        )):
            raise al.ALV1Error("AL-v1 error metrics and runtimes must be non-negative")
        for key in ("homo_coverage_95", "lumo_coverage_95"):
            if not 0.0 <= float(row[key]) <= 1.0:
                raise al.ALV1Error(f"Metric coverage {key} is outside [0, 1]")
    for strategy in STRATEGIES:
        for budget in al.BUDGETS:
            for target in TARGETS:
                chunk = [
                    row for row in predictions
                    if row["strategy"] == strategy and row["labels"] == budget and row["target"] == target
                ]
                if len(chunk) != len(expected_test_ids):
                    raise al.ALV1Error(f"{strategy}/{target}/n={budget} has an incomplete test prediction set")
                if [row["molecule_id"] for row in chunk] != expected_test_ids:
                    raise al.ALV1Error(f"{strategy}/{target}/n={budget} test IDs/order differ from the frozen test manifest")
    for strategy in STRATEGIES:
        seen: set[str] = set()
        for budget in al.BUDGETS[:-1]:
            batch = [
                row for row in selections
                if row["strategy"] == strategy and row["labels_before"] == budget
            ]
            ids = [row["molecule_id"] for row in batch]
            if len(ids) != al.BATCH_SIZE or len(set(ids)) != al.BATCH_SIZE or set(ids) & seen:
                raise al.ALV1Error(f"{strategy} selections at n={budget} are incomplete or duplicated")
            if any(row["labels_after"] != budget + al.BATCH_SIZE for row in batch):
                raise al.ALV1Error(f"{strategy} selection batch has an invalid after-budget")
            if strategy == "AL" and any(row["acquisition_score_ev"] is None for row in batch):
                raise al.ALV1Error("AL selected IDs must include acquisition scores")
            if strategy == "AL" and any(
                not math.isfinite(float(row["acquisition_score_ev"])) or float(row["acquisition_score_ev"]) < 0
                for row in batch
            ):
                raise al.ALV1Error("AL selected IDs must have finite non-negative acquisition scores")
            if strategy == "random" and any(row["acquisition_score_ev"] is not None for row in batch):
                raise al.ALV1Error("Random baseline selection rows must not contain acquisition scores")
            forbidden = set(initial_ids) | set(expected_test_ids)
            if any(molecule_id not in set(expected_pool_ids) or molecule_id in forbidden for molecule_id in ids):
                raise al.ALV1Error(f"{strategy} selection contains an ID outside the eligible pool")
            ordered_batch = sorted(batch, key=lambda row: int(row["selection_rank"]))
            if [int(row["selection_rank"]) for row in ordered_batch] != list(range(1, al.BATCH_SIZE + 1)):
                raise al.ALV1Error(f"{strategy} selection ranks are incomplete or duplicated")
            if strategy == "random":
                cursor = budget - al.INITIAL_COUNT
                expected_batch = random_order_ids[cursor:cursor + al.BATCH_SIZE]
                if [row["molecule_id"] for row in ordered_batch] != expected_batch:
                    raise al.ALV1Error("Random baseline outputs do not follow the committed random-order manifest")
            seen.update(ids)
    for name in plot_names:
        ET.parse(out_dir / name)


def _run_trajectory(
    *, strategy: str, preflight_result: dict[str, Any], logger: pilot.RunLogger,
    progress: pilot.TerminalProgress, prediction_rows: list[dict[str, Any]],
    selection_rows: list[dict[str, Any]], diagnostic_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    data = preflight_result["data"]
    pool_ids = data["pool_ids"]
    rows_by_id = data["rows_by_id"]
    test_rows = data["test_rows"]
    initial_ids = preflight_result["initial_ids"]
    random_ids = preflight_result["random_ids"]
    train_ids = list(initial_ids)
    random_cursor = 0
    warm_starts: dict[str, dict[str, float] | None] = {target: None for target in TARGETS}
    previous_stds: dict[str, float | None] = {target: None for target in TARGETS}
    cumulative = 0.0
    strategy_metrics: list[dict[str, Any]] = []

    for budget_index, budget in enumerate(al.BUDGETS):
        if strategy == "random":
            train_ids = list(initial_ids) + random_ids[:budget - al.INITIAL_COUNT]
            random_cursor = budget - al.INITIAL_COUNT
        if len(train_ids) != budget or len(set(train_ids)) != budget:
            raise al.ALV1Error(f"{strategy} labelled set at budget {budget} has invalid membership/count")
        if not set(train_ids).issubset(set(pool_ids)) or set(train_ids) & set(data["test_ids"]):
            raise al.ALV1Error(f"{strategy} labelled set overlaps test or leaves the candidate pool")

        round_started = time.monotonic()
        target_metrics: dict[str, dict[str, Any]] = {}
        fits_by_target: dict[str, gpr.GPRFit] = {}
        acquisition_variances: dict[str, np.ndarray] = {}
        acquisition_runtime = 0.0
        train_rows = [rows_by_id[molecule_id] for molecule_id in train_ids]
        for target_index, target in enumerate(TARGETS, start=1):
            progress.start(f"{strategy} labels={budget}: fit {target} ({target_index}/2)")
            logger.log("INFO", strategy, f"round_start labels={budget} target={target} n_train={len(train_rows)}")
            raw_labels = np.asarray([float(row[target]) for row in train_rows], dtype=np.float64)
            fit_started = time.monotonic()
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fit = gpr.fit_target_gpr(
                        [row["smiles_canonical"] for row in train_rows], raw_labels,
                        warm_start=warm_starts[target], previous_target_std_ev=previous_stds[target],
                    )
                fit.warnings.extend(
                    f"Python warning: {item.category.__name__}: {item.message}"
                    for item in caught
                )
            except gpr.GPRFitError as exc:
                raise al.ALV1Error(f"{strategy}/{target}/n={budget}: {exc}") from exc
            for message in fit.warnings:
                logger.log("WARNING", f"{strategy}/{target}", message)
                preflight_result["warnings"].append(f"{strategy}/{target}/n={budget}: {message}")
            fit_wall_seconds = time.monotonic() - fit_started
            evaluated, predictions = _evaluate_test(target, fit, test_rows)
            target_metrics[target] = evaluated
            evaluated["diagnostic"]["fit_wall_runtime_seconds"] = fit_wall_seconds
            test_roundoff = [
                item["roundoff_negative"]
                for item in evaluated["diagnostic"]["prediction"]["variance_counts"].values()
            ]
            if any(test_roundoff):
                message = f"Test predictive variance had {sum(test_roundoff)} roundoff-scale negative value(s), clamped to zero"
                fit.warnings.append(message)
                logger.log("WARNING", f"{strategy}/{target}", message)
            for row in predictions:
                row.update({"strategy": strategy, "labels": budget})
            prediction_rows.extend(predictions)
            diagnostic = evaluated["diagnostic"]
            diagnostic.update({
                "strategy": strategy,
                "labels": budget,
                "train_ids": list(train_ids),
                "optimizer_success": _optimizer_fields(fit.optimizer_result)["success"],
            })
            diagnostic_rows.append(diagnostic)
            fits_by_target[target] = fit
            warm_starts[target] = fit.learned_parameters
            previous_stds[target] = fit.target_std_ev
            logger.log("INFO", f"{strategy}/{target}", f"round_fit_end labels={budget} optimizer_success={_optimizer_fields(fit.optimizer_result)['success']} fit_seconds={fit.optimization_runtime_seconds:.6f} test_prediction_seconds={evaluated['test_prediction_runtime_seconds']:.6f}")

        if strategy == "AL" and budget < al.BUDGETS[-1]:
            progress.start(f"AL labels={budget}: predict pool uncertainty and select 64")
            remaining_ids = [molecule_id for molecule_id in pool_ids if molecule_id not in set(train_ids)]
            candidate_smiles = [rows_by_id[molecule_id]["smiles_canonical"] for molecule_id in remaining_ids]
            for target in TARGETS:
                fit = fits_by_target[target]
                acquisition_started = time.monotonic()
                try:
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        pool_prediction = gpr.predict_gpr(fit.model, candidate_smiles, include_observation=False)
                    fit.warnings.extend(
                        f"Python warning: {item.category.__name__}: {item.message}"
                        for item in caught
                    )
                    for item in caught:
                        message = f"{strategy}/{target}: Python warning during acquisition: {item.category.__name__}: {item.message}"
                        preflight_result["warnings"].append(message)
                        logger.log("WARNING", f"{strategy}/{target}", message)
                except gpr.GPRFitError as exc:
                    raise al.ALV1Error(f"{strategy}/{target}/n={budget} acquisition: {exc}") from exc
                acquisition_runtime += pool_prediction.runtime_seconds
                if pool_prediction.latent_variance_z2.shape != (len(remaining_ids), 1):
                    raise al.ALV1Error(f"{target} acquisition variance has an invalid shape")
                variance_ev2 = (fit.target_std_ev**2) * pool_prediction.latent_variance_z2[:, 0]
                if not np.isfinite(variance_ev2).all() or np.any(variance_ev2 < -1e-10):
                    raise al.ALV1Error(f"{target} acquisition variance contains invalid values")
                roundoff = int(np.count_nonzero((variance_ev2 < 0) & (variance_ev2 >= -1e-10)))
                if roundoff:
                    message = f"Acquisition latent variance had {roundoff} roundoff-scale negative value(s), clamped to zero"
                    fit.warnings.append(message)
                    logger.log("WARNING", f"{strategy}/{target}", message)
                acquisition_variances[target] = np.maximum(variance_ev2, 0.0)
                acquisition_runtime += max(0.0, time.monotonic() - acquisition_started - pool_prediction.runtime_seconds)
                target_metrics[target]["diagnostic"]["acquisition"] = {
                    "candidate_count": len(remaining_ids),
                    "predict_f_runtime_seconds": pool_prediction.runtime_seconds,
                    "latent_variance_ev2_min_raw": float(np.min(variance_ev2)),
                    "latent_variance_ev2_max": float(np.max(variance_ev2)),
                    "roundoff_negative_count": roundoff,
                }
            selected, scores = acquisition_order(
                remaining_ids,
                acquisition_variances["HOMO"],
                acquisition_variances["LUMO"],
            )
            selected_set = set(selected)
            for rank, molecule_id in enumerate(selected, start=1):
                selection_rows.append({
                    "strategy": "AL", "labels_before": budget, "labels_after": budget + al.BATCH_SIZE,
                    "selection_rank": rank, "molecule_id": molecule_id,
                    "acquisition_score_ev": scores[molecule_id],
                })
            train_ids.extend(selected)
            logger.log("INFO", "AL", f"acquisition_end labels_before={budget} labels_after={budget + al.BATCH_SIZE} candidate_count={len(remaining_ids)} selected_count={len(selected_set)} score_min={min(scores[item] for item in selected):.17g} score_max={max(scores[item] for item in selected):.17g} runtime_seconds={acquisition_runtime:.6f}")
        elif strategy == "random" and budget < al.BUDGETS[-1]:
            next_batch = random_ids[random_cursor:random_cursor + al.BATCH_SIZE]
            if len(next_batch) != al.BATCH_SIZE or set(next_batch) & set(train_ids):
                raise al.ALV1Error("Random baseline permutation does not supply a valid next batch")
            for rank, molecule_id in enumerate(next_batch, start=1):
                selection_rows.append({
                    "strategy": "random", "labels_before": budget, "labels_after": budget + al.BATCH_SIZE,
                    "selection_rank": rank, "molecule_id": molecule_id, "acquisition_score_ev": None,
                })

        round_runtime = time.monotonic() - round_started
        cumulative += round_runtime
        metric_row: dict[str, Any] = {
            "strategy": strategy,
            "labels": budget,
            "fit_runtime_seconds": sum(item["diagnostic"]["fit_wall_runtime_seconds"] for item in target_metrics.values()),
            "test_prediction_runtime_seconds": sum(item["test_prediction_runtime_seconds"] for item in target_metrics.values()),
            "acquisition_prediction_runtime_seconds": acquisition_runtime,
            "round_runtime_seconds": round_runtime,
            "cumulative_runtime_seconds": cumulative,
        }
        for target in TARGETS:
            metrics = target_metrics[target]
            prefix = target.lower()
            metric_row[f"{prefix}_rmse_ev"] = metrics["rmse_ev"]
            metric_row[f"{prefix}_mae_ev"] = metrics["mae_ev"]
            metric_row[f"{prefix}_coverage_95"] = metrics["coverage_95"]
        strategy_metrics.append(metric_row)
        logger.log("INFO", strategy, f"round_end labels={budget} total_seconds={round_runtime:.6f} cumulative_seconds={cumulative:.6f}")
    return strategy_metrics


def run_al_v1(*, mode: str = "development", reference_commit: str | None = None, preflight_only: bool = False) -> int:
    prepared = preflight(mode, reference_commit)
    if preflight_only:
        print(f"AL-v1 {mode} preflight passed at {prepared['reference_commit']}")
        return 0

    started_at = datetime.now(timezone.utc)
    run_id = started_at.strftime("%Y%m%dT%H%M%SZ") + "_" + prepared["git"]["short_commit"]
    output_root = ROOT / "outputs" / "al_v1"
    final_dir = output_root / run_id
    if final_dir.exists():
        raise al.ALV1Error(f"Run directory already exists; refusing to overwrite: {final_dir}")
    output_root.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=f".{run_id}.tmp-", dir=output_root))
    logger = pilot.RunLogger(temp_dir / "run.log")
    logger.log("INFO", "RUN", f"run_start run_id={run_id} mode={mode} reference_commit={prepared['reference_commit']} worktree_clean={prepared['git']['worktree_clean']}")
    for message in prepared["warnings"]:
        logger.log("WARNING", "REPRODUCIBILITY", message)

    try:
        import gpflow
        import scipy
        import tensorflow as tf
        import tensorflow_probability as tfp

        tf.get_logger().addHandler(pilot._PythonLogBridge(logger))
        runtime_environment = pilot._environment(gpflow, tf, tfp, scipy)
        if any(device.startswith("GPU:") for device in runtime_environment["visible_devices"]):
            raise al.ALV1Error("AL-v1 is frozen to CPU execution; a GPU is visible")
        runtime_packages = runtime_environment["packages"]
        recorded_packages = prepared["environment"]["packages"]
        package_name_map = {"tensorflow_probability": "tensorflow-probability"}
        env_differences = {
            name: {"recorded": recorded_packages.get(package_name_map.get(name, name)), "actual": value}
            for name, value in runtime_packages.items()
            if recorded_packages.get(package_name_map.get(name, name)) != value
        }
        if env_differences:
            message = "Runtime package versions differ from the committed environment: " + json.dumps(env_differences, sort_keys=True)
            if mode == "frozen-final":
                raise al.ALV1Error(message)
            prepared["warnings"].append(message)
            al.warn_prominently(message)
            logger.log("WARNING", "REPRODUCIBILITY", message)

        run_config = {
            "schema_version": "al-v1-run-config-v1",
            "run_id": run_id,
            "run_started_at_utc": started_at.isoformat(timespec="seconds").replace("+00:00", "Z"),
            "mode": mode,
            "reference_commit": prepared["reference_commit"],
            "git": prepared["git"],
            "environment": {"frozen": prepared["environment"], "runtime": runtime_environment},
            "inputs": prepared["hashes"],
            "flowmo_source": prepared["flowmo_source"],
            "warnings": prepared["warnings"],
            "seed_ledger": prepared["seed_ledger"],
            "scientific_config": prepared["scientific_config"],
            "acquisition_config": prepared["acquisition_config"],
            "manifests": {
                "initial_set_path": al.INITIAL_MANIFEST_PATH,
                "initial_ids": prepared["initial_ids"],
                "random_order_path": al.RANDOM_MANIFEST_PATH,
                "random_order_count": len(prepared["random_ids"]),
            },
        }
        pilot.write_json(temp_dir / "config.json", run_config)
        logger.log("INFO", "RUN", "frozen and runtime configuration recorded")

        prediction_rows: list[dict[str, Any]] = []
        selection_rows: list[dict[str, Any]] = []
        diagnostic_rows: list[dict[str, Any]] = []
        metric_rows: list[dict[str, Any]] = []
        progress = pilot.TerminalProgress(total_stages=20)
        try:
            for strategy in STRATEGIES:
                metric_rows.extend(_run_trajectory(
                    strategy=strategy,
                    preflight_result=prepared,
                    logger=logger,
                    progress=progress,
                    prediction_rows=prediction_rows,
                    selection_rows=selection_rows,
                    diagnostic_rows=diagnostic_rows,
                ))
            known_warnings = set(prepared["warnings"])
            for diagnostic in diagnostic_rows:
                context = f"{diagnostic['strategy']}/{diagnostic['target']}/n={diagnostic['labels']}"
                for warning in diagnostic.get("warnings", []):
                    if not any(item.endswith(": " + warning) for item in known_warnings):
                        message = f"{context}: {warning}"
                        prepared["warnings"].append(message)
                        known_warnings.add(message)
            progress.start("write, validate, and publish AL-v1 artifacts")
            _write_csv(temp_dir / "metrics.csv", METRIC_FIELDS, metric_rows)
            _write_csv(temp_dir / "learning_curves.csv", METRIC_FIELDS, metric_rows)
            _write_csv(temp_dir / "predictions.csv", PREDICTION_FIELDS, prediction_rows)
            _write_csv(temp_dir / "selections.csv", SELECTION_FIELDS, selection_rows)
            pilot.write_json(temp_dir / "model_diagnostics.json", {
                "schema_version": "al-v1-model-diagnostics-v1",
                "models": diagnostic_rows,
            })
            run_config["warnings"] = prepared["warnings"]
            pilot.write_json(temp_dir / "config.json", run_config)
            (temp_dir / "initial_set_ids.csv").write_bytes(al.id_csv_bytes(prepared["initial_ids"]))
            (temp_dir / "random_order_ids.csv").write_bytes(al.id_csv_bytes(prepared["random_ids"]))
            plot_names = _make_plots(temp_dir, metric_rows)
            _validate_run_outputs(
                temp_dir, metric_rows, prediction_rows, selection_rows, diagnostic_rows,
                plot_names, prepared["data"]["test_ids"], prepared["data"]["pool_ids"],
                prepared["initial_ids"], prepared["random_ids"],
            )
            _validate_serialized_outputs(temp_dir)
            expected_files = {
                "config.json", "metrics.csv", "learning_curves.csv", "predictions.csv", "selections.csv",
                "model_diagnostics.json", "initial_set_ids.csv", "random_order_ids.csv", "run.log", *plot_names,
            }
            if {path.name for path in temp_dir.iterdir()} != expected_files:
                raise al.ALV1Error("AL-v1 output directory has an unexpected file set")
            logger.log("INFO", "RUN", f"run_end status=pass output={final_dir.relative_to(ROOT).as_posix()}")
            progress.finish_stage()
            logger.close()
            temp_dir.rename(final_dir)
            return 0
        finally:
            progress.close()
    except Exception as exc:
        logger.log("ERROR", "RUN", f"run_failure {type(exc).__name__}: {exc} traceback={traceback.format_exc()}")
        failure = {
            "schema_version": "al-v1-failure-v1",
            "run_id": run_id,
            "mode": mode,
            "reference_commit": prepared["reference_commit"],
            "git": prepared["git"],
            "hashes": prepared["hashes"],
            "environment": prepared["environment"],
            "flowmo_source": prepared["flowmo_source"],
            "warnings": prepared["warnings"],
            "failure": f"{type(exc).__name__}: {exc}",
        }
        try:
            pilot.write_json(temp_dir / "failure.json", failure)
        except Exception:
            pass
        logger.log("ERROR", "RUN", f"run_end status=fail diagnostic_output={temp_dir.relative_to(ROOT).as_posix()}")
        return 1
    finally:
        if not logger._stream.closed:
            logger.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=al.MODE_CHOICES, default="development")
    parser.add_argument("--reference-commit", help="Required Git commit baseline in frozen-final mode")
    parser.add_argument("--preflight-only", action="store_true", help="Validate inputs and policy without fitting models")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return run_al_v1(mode=args.mode, reference_commit=args.reference_commit, preflight_only=args.preflight_only)
    except Exception as exc:
        print(f"AL-v1 preflight failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
