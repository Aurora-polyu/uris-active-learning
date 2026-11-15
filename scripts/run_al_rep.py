#!/usr/bin/env python3
"""Run one trajectory of the replicated AL experiment: one repetition, one strategy.

    python scripts/run_al_rep.py --rep 3 --strategy AL

Model, warm start, acquisition rule and test metrics are the AL-v1 code
(scripts/flowmo_gpr.py and the helpers imported from scripts/run_al_v1.py).
Only the seeds differ: each repetition has its own initial set and random order.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor" / "FlowMO"))

from scripts import flowmo_gpr as gpr
from scripts import run_al_v1 as v1

BUDGETS = (64, 128, 192, 256)
BATCH_SIZE = 64
TARGETS = ("HOMO", "LUMO")
INITIAL_SEED_BASE = 2026111400
RANDOM_SEED_BASE = 2026111450
SELECTION_FIELDS = [
    "strategy", "labels_before", "labels_after", "selection_rank", "molecule_id", "acquisition_score_ev",
]


def read_ids(path: Path) -> list[str]:
    with open(path, newline="") as handle:
        return [row["identifier"] for row in csv.DictReader(handle)]


def make_manifests(pool_ids: list[str], initial_seed: int, random_seed: int) -> tuple[list[str], list[str]]:
    """Same recipe as expected_manifest_lists in scripts/al_v1_common.py."""
    rng = np.random.Generator(np.random.PCG64(initial_seed))
    chosen = set(map(int, rng.choice(len(pool_ids), size=BUDGETS[0], replace=False)))
    initial_ids = [molecule_id for index, molecule_id in enumerate(pool_ids) if index in chosen]
    remaining = [molecule_id for molecule_id in pool_ids if molecule_id not in set(initial_ids)]
    rng = np.random.Generator(np.random.PCG64(random_seed))
    random_ids = rng.permutation(np.asarray(remaining, dtype=str)).tolist()
    return initial_ids, random_ids


def assign_match_decay_from_previous_fit(parameter, value, previous_raw, context, log):
    import tensorflow as tf

    try:
        parameter.assign(value)
    except tf.errors.InvalidArgumentError:
        inverse = float(parameter.transform.inverse(tf.constant(value, parameter.dtype)).numpy())
        if not math.isinf(inverse):
            raise
        log(f"match_decay assignment rejected {context} constrained={value!r} previous_raw={previous_raw!r}")
        if not math.isfinite(previous_raw):
            raise
        reproduced = parameter.transform.forward(tf.constant(previous_raw, parameter.dtype))
        if float(reproduced.numpy()) != value:
            raise
        parameter.unconstrained_variable.assign(previous_raw)
        log(f"match_decay recovered {context} constrained={value!r} previous_raw={previous_raw!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rep", type=int, required=True, choices=range(1, 11))
    parser.add_argument("--strategy", required=True, choices=("AL", "random"))
    parser.add_argument("--recover-match-decay", action="store_true",
                        help="Reuse the previous optimizer value if the match_decay inverse is infinite.")
    args = parser.parse_args()
    rep, strategy = args.rep, args.strategy

    with open(ROOT / "data/processed/uris_molecules_v1.csv", newline="") as handle:
        rows_by_id = {row["identifier"]: row for row in csv.DictReader(handle)}
    pool_ids = read_ids(ROOT / "data/splits/pool_ids_v1.csv")
    test_rows = [rows_by_id[i] for i in read_ids(ROOT / "data/splits/test_ids_v1.csv")]

    initial_seed = INITIAL_SEED_BASE + rep
    random_seed = RANDOM_SEED_BASE + rep
    initial_ids, random_ids = make_manifests(pool_ids, initial_seed, random_seed)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = ROOT / "outputs" / "al_rep" / f"{stamp}_rep{rep}_{strategy}"
    out_dir.mkdir(parents=True)

    settings = {
        "rep": rep,
        "strategy": strategy,
        "recover_match_decay": args.recover_match_decay,
        "initial_set_seed": initial_seed,
        "random_order_seed": random_seed,
        "budgets": list(BUDGETS),
        "batch_size": BATCH_SIZE,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "tf_num_intraop_threads": os.environ.get("TF_NUM_INTRAOP_THREADS"),
        "tf_num_interop_threads": os.environ.get("TF_NUM_INTEROP_THREADS"),
        "pbs_job_id": os.environ.get("PBS_JOBID"),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "started_at_utc": stamp,
    }
    (out_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

    log_file = open(out_dir / "run.log", "w")

    def log(message: str) -> None:
        line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    started = time.monotonic()
    total_stages = len(BUDGETS) * len(TARGETS) + (len(BUDGETS) - 1 if strategy == "AL" else 0)
    done_stages = 0

    def progress(stage: str) -> None:
        elapsed = time.monotonic() - started
        eta = f"{elapsed / done_stages * (total_stages - done_stages) / 60:.0f} min" if done_stages else "n/a"
        print(f"[{done_stages}/{total_stages}] {stage} | elapsed {elapsed / 60:.0f} min | ETA {eta}", flush=True)

    selections_file = open(out_dir / "selections.csv", "w", newline="")
    selections = csv.DictWriter(selections_file, fieldnames=SELECTION_FIELDS)
    selections.writeheader()
    metrics_file = open(out_dir / "metrics.csv", "w", newline="")
    metrics = csv.DictWriter(metrics_file, fieldnames=v1.METRIC_FIELDS)
    metrics.writeheader()
    predictions_file = open(out_dir / "predictions.csv", "w", newline="")
    predictions = csv.DictWriter(predictions_file, fieldnames=v1.PREDICTION_FIELDS)
    predictions.writeheader()

    def write_selection(labels_before: int, ids: list[str], scores: dict[str, float] | None) -> None:
        for rank, molecule_id in enumerate(ids, start=1):
            selections.writerow({
                "strategy": strategy, "labels_before": labels_before, "labels_after": labels_before + len(ids),
                "selection_rank": rank, "molecule_id": molecule_id,
                "acquisition_score_ev": repr(scores[molecule_id]) if scores else "",
            })
        selections_file.flush()

    log(f"run_start rep={rep} strategy={strategy} initial_seed={initial_seed} random_seed={random_seed}")
    write_selection(0, initial_ids, None)

    train_ids = list(initial_ids)
    warm_starts: dict[str, dict[str, float] | None] = {target: None for target in TARGETS}
    previous_stds: dict[str, float | None] = {target: None for target in TARGETS}
    previous_match_raw: dict[str, float] = {}
    cumulative = 0.0

    for budget in BUDGETS:
        assert len(train_ids) == budget == len(set(train_ids))
        round_started = time.monotonic()
        train_rows = [rows_by_id[molecule_id] for molecule_id in train_ids]
        train_smiles = [row["smiles_canonical"] for row in train_rows]
        fits = {}
        evaluated = {}
        fit_seconds = 0.0

        for target in TARGETS:
            progress(f"labels={budget}: fit {target}")
            y_train = np.asarray([float(row[target]) for row in train_rows], dtype=np.float64)
            fit_started = time.monotonic()
            assign_match_decay = None
            if args.recover_match_decay and target in previous_match_raw:
                assign_match_decay = partial(
                    assign_match_decay_from_previous_fit, previous_raw=previous_match_raw[target],
                    context=f"target={target} labels={budget}", log=log,
                )
            fit = gpr.fit_target_gpr(
                train_smiles, y_train,
                warm_start=warm_starts[target], previous_target_std_ev=previous_stds[target],
                assign_match_decay=assign_match_decay,
            )
            if args.recover_match_decay:
                raw = float(fit.model.kernel.match_decay_param.unconstrained_variable.numpy())
                previous_match_raw[target] = raw
                log(f"match_decay fit target={target} labels={budget} "
                    f"constrained={fit.learned_parameters['match_decay']!r} optimizer_value={raw!r}")
            target_fit_seconds = time.monotonic() - fit_started
            fit_seconds += target_fit_seconds
            evaluated[target], prediction_rows = v1._evaluate_test(target, fit, test_rows)
            for row in prediction_rows:
                predictions.writerow({"strategy": strategy, "labels": budget, **row})
            predictions_file.flush()
            for message in fit.warnings:
                log(f"WARNING {target} labels={budget}: {message}")
            log(
                f"fit_end labels={budget} target={target} optimizer_success={fit.optimizer_result.success} "
                f"fit_seconds={target_fit_seconds:.1f} rmse_ev={evaluated[target]['rmse_ev']:.4f}"
            )
            fits[target] = fit
            warm_starts[target] = fit.learned_parameters
            previous_stds[target] = fit.target_std_ev
            done_stages += 1

        acquisition_seconds = 0.0
        next_batch: list[str] = []
        if budget < BUDGETS[-1]:
            if strategy == "AL":
                progress(f"labels={budget}: predict pool uncertainty and select {BATCH_SIZE}")
                labelled = set(train_ids)
                remaining_ids = [molecule_id for molecule_id in pool_ids if molecule_id not in labelled]
                candidate_smiles = [rows_by_id[molecule_id]["smiles_canonical"] for molecule_id in remaining_ids]
                variances = {}
                for target in TARGETS:
                    prediction = gpr.predict_gpr(fits[target].model, candidate_smiles, include_observation=False)
                    acquisition_seconds += prediction.runtime_seconds
                    variance_ev2 = fits[target].target_std_ev ** 2 * prediction.latent_variance_z2[:, 0]
                    variances[target] = np.maximum(variance_ev2, 0.0)
                next_batch, scores = v1.acquisition_order(
                    remaining_ids, variances["HOMO"], variances["LUMO"], BATCH_SIZE
                )
                write_selection(budget, next_batch, scores)
                log(
                    f"acquisition_end labels_before={budget} candidates={len(remaining_ids)} "
                    f"score_min={scores[next_batch[-1]]:.6f} score_max={scores[next_batch[0]]:.6f}"
                )
                done_stages += 1
            else:
                position = budget - BUDGETS[0]
                next_batch = random_ids[position:position + BATCH_SIZE]
                write_selection(budget, next_batch, None)

        round_seconds = time.monotonic() - round_started
        cumulative += round_seconds
        metrics.writerow({
            "strategy": strategy,
            "labels": budget,
            **{
                f"{target.lower()}_{name}": repr(evaluated[target][name])
                for target in TARGETS for name in ("rmse_ev", "mae_ev", "coverage_95")
            },
            "fit_runtime_seconds": fit_seconds,
            "test_prediction_runtime_seconds": sum(
                evaluated[target]["test_prediction_runtime_seconds"] for target in TARGETS
            ),
            "acquisition_prediction_runtime_seconds": acquisition_seconds,
            "round_runtime_seconds": round_seconds,
            "cumulative_runtime_seconds": cumulative,
        })
        metrics_file.flush()
        log(f"round_end labels={budget} round_seconds={round_seconds:.1f} cumulative_seconds={cumulative:.1f}")
        train_ids = train_ids + next_batch

    progress("finished")
    log(f"run_end output={out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
