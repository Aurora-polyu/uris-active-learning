"""AL-v1 frozen artifacts, validation, and development/final-mode policy."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

try:
    from scripts import run_flowmo_pilot_256 as pilot
except ImportError:  # pragma: no cover - direct script invocation
    import run_flowmo_pilot_256 as pilot

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = "data/active_learning/v1"
AL_PROTOCOL_PATH = "docs/AL_v1_protocol.md"
INITIAL_SEED = 2026092801
RANDOM_SEED = 2026092802
INITIAL_COUNT = 64
BATCH_SIZE = 64
BUDGETS = (64, 128, 192, 256)
MODE_CHOICES = ("development", "frozen-final")

SEED_LEDGER_PATH = f"{ARTIFACT_DIR}/seed_ledger.json"
INITIAL_MANIFEST_PATH = f"{ARTIFACT_DIR}/initial_set_ids.csv"
RANDOM_MANIFEST_PATH = f"{ARTIFACT_DIR}/random_order_ids.csv"
SCIENTIFIC_CONFIG_PATH = f"{ARTIFACT_DIR}/scientific_config.json"
ACQUISITION_CONFIG_PATH = f"{ARTIFACT_DIR}/acquisition_config.json"
ENVIRONMENT_PATH = f"{ARTIFACT_DIR}/environment.json"

MANIFEST_CONFIG_PATHS = (
    SEED_LEDGER_PATH, INITIAL_MANIFEST_PATH, RANDOM_MANIFEST_PATH,
    SCIENTIFIC_CONFIG_PATH, ACQUISITION_CONFIG_PATH, ENVIRONMENT_PATH,
)
EXECUTION_PATHS = (
    "scripts/run_al_v1.py",
    "scripts/al_v1_common.py",
    "scripts/flowmo_gpr.py",
    "scripts/run_flowmo_pilot_256.py",
    AL_PROTOCOL_PATH,
    pilot.PROTOCOL,
    *MANIFEST_CONFIG_PATHS,
    pilot.PATCH_PATH,
    pilot.LOCK_PATH,
)
REQUIRED_TRACKED_PATHS = MANIFEST_CONFIG_PATHS

# Filled with the byte-level references after the one-time canonical artifacts
# are generated. Development mode records mismatches; frozen-final enforces them.
REFERENCE_HASHES: dict[str, str] = {
    **{path: spec[1] for path, spec in (
        (pilot.ARTIFACTS["dataset"][0], pilot.ARTIFACTS["dataset"]),
        (pilot.ARTIFACTS["pool"][0], pilot.ARTIFACTS["pool"]),
        (pilot.ARTIFACTS["test"][0], pilot.ARTIFACTS["test"]),
        (pilot.ARTIFACTS["pilot"][0], pilot.ARTIFACTS["pilot"]),
    )},
    AL_PROTOCOL_PATH: "97ef35c9beeec80aaa3181c842e9398d7c810791c47ac79085882a301b18af9c",
    pilot.PROTOCOL: "87ad0cf5c65516b1f4f449f8f9b6b9215c035c52695aae928913dcc1bc1a9ff4",
    pilot.PATCH_PATH: pilot.PATCH_SHA256,
    pilot.LOCK_PATH: pilot.LOCK_SHA256,
    SEED_LEDGER_PATH: "0c5f6f23b3402df40b78e7855c4868cb1d2a3fde30fb7b482cd7a9e7be96f770",
    INITIAL_MANIFEST_PATH: "43bab4b33155f9d9a6fb23e40dd60f81ab7ed1a346bf849d7b0794b337e779bb",
    RANDOM_MANIFEST_PATH: "f484d50a8188cefae86134953c52aa7ded709ecd795485142ec6e2aebb0cee3f",
    SCIENTIFIC_CONFIG_PATH: "a3c32bf9dbd12159da9845fd0b8d5ddcf148adce2fa540e41c91c45b04835d39",
    ACQUISITION_CONFIG_PATH: "f2d92f03b0df54ad96df2eea8da4164c81d1c66da582a17321d29faec009e9df",
    ENVIRONMENT_PATH: "08934306996a73f4c6f542fae02b7e9cb069d5def1d7e973f6102a839b88a2b7",
}

SCIENTIFIC_CONFIG = {
    "schema_version": "al-v1-scientific-config-v1",
    "protocol_path": AL_PROTOCOL_PATH,
    "data": {
        "dataset_path": pilot.ARTIFACTS["dataset"][0],
        "pool_path": pilot.ARTIFACTS["pool"][0],
        "test_path": pilot.ARTIFACTS["test"][0],
        "dataset_count": 3239,
        "pool_count": 2591,
        "test_count": 648,
        "molecule_id_column": "identifier",
        "smiles_column": "smiles_canonical",
        "targets": ["HOMO", "LUMO"],
    },
    "trajectory": {
        "repetitions": 1,
        "initial_count": INITIAL_COUNT,
        "batch_size": BATCH_SIZE,
        "budgets": list(BUDGETS),
        "test_set_fixed": True,
    },
    "preprocessing": {
        "dtype": "float64",
        "standard_deviation_ddof": 0,
        "standardize_from_current_training_labels_only": True,
        "mean_inverse_transform": "mean_train_ev + std_train_ev * mean_z",
        "variance_inverse_transform": "std_train_ev^2 * variance_z",
    },
    "model": {
        "flowmo_source_commit": pilot.FLOWMO_COMMIT,
        "kernel_class": "GP.kernels.SSK",
        "model_class": "gpflow.models.GPR",
        "targets_fit_separately": True,
        "gap_decay": 0.46,
        "match_decay": 0.99,
        "max_subsequence_length": 5,
        "alphabet": pilot.ALPHABET,
        "maxlen": pilot.MAXLEN,
        "batch_size": 100,
        "initial_likelihood_variance_z2": 0.01,
        "constant_mean": "trainable constant initialized from current standardized labels",
        "trainable_parameters": [
            "kernel.gap_decay_param", "kernel.match_decay_param",
            "likelihood.variance", "mean_function.c",
        ],
        "jitter": 1e-6,
        "prediction_full_cov": False,
        "prediction_full_output_cov": False,
    },
    "optimization": {
        "optimizer": "gpflow.optimizers.Scipy",
        "method": "L-BFGS-B default",
        "maxiter": 100,
        "compile": False,
        "restarts": 0,
    },
}

ACQUISITION_CONFIG = {
    "schema_version": "al-v1-acquisition-config-v1",
    "strategy": "joint HOMO/LUMO latent standard deviation in eV",
    "formula": "sqrt(homo_std_ev^2 + lumo_std_ev^2)",
    "uncertainty_api": "predict_f",
    "batch_size": BATCH_SIZE,
    "selection": "top score descending, simultaneous batch",
    "tie_break": "ascending numeric molecule identifier for exactly equal scores",
    "candidate_set": "frozen pool minus current labelled IDs",
    "random_baseline": {
        "permutation_manifest": RANDOM_MANIFEST_PATH,
        "sampling": "next batch of 64 in committed manifest order, without replacement",
    },
    "final_budget_has_no_following_acquisition": True,
}


class ALV1Error(RuntimeError):
    """Raised when an AL-v1 structural or scientific invariant fails."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_json_bytes(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def run_git(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, text=True, encoding="utf-8",
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if check and result.returncode:
        raise ALV1Error(f"Git command failed ({' '.join(args)}): {result.stderr.strip()}")
    return result


def tracked_status(path: str) -> bool:
    return run_git(["ls-files", "--error-unmatch", "--", path], check=False).returncode == 0


def committed_bytes(path: str, commit: str = "HEAD") -> bytes:
    if not tracked_status(path):
        raise ALV1Error(f"Required AL-v1 config/manifest is not Git-tracked: {path}")
    result = subprocess.run(
        ["git", "show", f"{commit}:{path}"], cwd=ROOT,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if result.returncode:
        error = result.stderr.decode("utf-8", errors="replace").strip()
        raise ALV1Error(
            f"Required AL-v1 artifact is not present in Git commit {commit}: {path} ({error})"
        )
    return result.stdout


def load_committed_artifact(path: str, warnings_out: list[str], commit: str = "HEAD") -> bytes:
    content = committed_bytes(path, commit)
    local = ROOT / path
    if not local.is_file():
        warnings_out.append(
            f"Working-tree copy of canonical artifact {path} is missing; using {commit}:{path}."
        )
    elif local.read_bytes() != content:
        warnings_out.append(
            f"Working-tree copy differs from committed canonical artifact {path}; using {commit}:{path}."
        )
    return content


def expected_manifest_lists(pool_ids: list[str]) -> tuple[list[str], list[str]]:
    """Generate expected manifests for freezing/tests only, never from the runner."""
    initial_rng = np.random.Generator(np.random.PCG64(INITIAL_SEED))
    chosen = set(map(int, initial_rng.choice(len(pool_ids), size=INITIAL_COUNT, replace=False)))
    initial_ids = [molecule_id for index, molecule_id in enumerate(pool_ids) if index in chosen]
    initial_set = set(initial_ids)
    remaining = [molecule_id for molecule_id in pool_ids if molecule_id not in initial_set]
    random_rng = np.random.Generator(np.random.PCG64(RANDOM_SEED))
    random_ids = random_rng.permutation(np.asarray(remaining, dtype=str)).tolist()
    return initial_ids, random_ids


def id_csv_bytes(ids: list[str]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["identifier"])
    writer.writerows([[value] for value in ids])
    return stream.getvalue().encode("utf-8")


def parse_id_csv(content: bytes, label: str) -> list[str]:
    try:
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
        if reader.fieldnames != ["identifier"]:
            raise ALV1Error(f"{label} must have exactly one column named identifier")
        ids = [row.get("identifier", "") for row in reader]
    except UnicodeDecodeError as exc:
        raise ALV1Error(f"{label} is not UTF-8 CSV") from exc
    pilot._validate_ids(ids, label)
    return ids


def validate_manifest_content(
    *, pool_ids: list[str], test_ids: list[str], seed_ledger: dict[str, Any],
    initial_ids: list[str], random_ids: list[str],
) -> None:
    if seed_ledger.get("schema_version") != "al-v1-seed-ledger-v1":
        raise ALV1Error("Seed ledger schema differs from AL-v1")
    if seed_ledger.get("seeds") != {
        "initial_set_seed": INITIAL_SEED,
        "random_baseline_seed": RANDOM_SEED,
    }:
        raise ALV1Error("Seed ledger values differ from AL-v1 protocol seeds")
    rng = seed_ledger.get("rng", {})
    numpy_version = rng.get("numpy_version")
    if (
        rng.get("bit_generator") != "PCG64"
        or not isinstance(numpy_version, str)
        or not numpy_version
        or not numpy_version[0].isdigit()
        or not any(character.isdigit() for character in numpy_version)
    ):
        raise ALV1Error("Seed ledger must record PCG64 and the NumPy version used to freeze manifests")
    manifest_metadata = seed_ledger.get("manifests", {})
    if manifest_metadata != {
        "initial_count": INITIAL_COUNT,
        "initial_set": INITIAL_MANIFEST_PATH,
        "random_order": RANDOM_MANIFEST_PATH,
        "random_order_count": 2591 - INITIAL_COUNT,
    }:
        raise ALV1Error("Seed ledger manifest paths/counts differ from the AL-v1 protocol")
    if len(pool_ids) != 2591 or len(test_ids) != 648:
        raise ALV1Error("Pool/test counts differ from AL-v1 protocol")
    try:
        for molecule_id in pool_ids + test_ids:
            int(molecule_id)
    except ValueError as exc:
        raise ALV1Error("Frozen molecule IDs must be numeric for acquisition tie-breaking") from exc
    if set(pool_ids) & set(test_ids):
        raise ALV1Error("Candidate pool and test set overlap")
    pool_set = set(pool_ids)
    if len(initial_ids) != INITIAL_COUNT or len(set(initial_ids)) != INITIAL_COUNT:
        raise ALV1Error("Initial manifest must contain 64 unique IDs")
    if not set(initial_ids).issubset(pool_set):
        raise ALV1Error("Initial manifest contains an ID outside the candidate pool")
    pool_positions = {molecule_id: index for index, molecule_id in enumerate(pool_ids)}
    if initial_ids != sorted(initial_ids, key=pool_positions.__getitem__):
        raise ALV1Error("Initial manifest must retain frozen pool-file order")
    remaining = pool_set - set(initial_ids)
    if len(random_ids) != len(pool_ids) - INITIAL_COUNT or len(set(random_ids)) != len(random_ids):
        raise ALV1Error("Random-order manifest must contain every remaining pool ID exactly once")
    if set(random_ids) != remaining:
        raise ALV1Error("Random-order manifest membership differs from pool minus initial IDs")
    if set(random_ids) & set(test_ids) or set(initial_ids) & set(test_ids):
        raise ALV1Error("AL manifests overlap the fixed test set")


def validate_config_semantics(scientific: dict[str, Any], acquisition: dict[str, Any]) -> None:
    def contains_contract(actual: Any, expected: Any) -> bool:
        if isinstance(expected, dict):
            return isinstance(actual, dict) and all(
                key in actual and contains_contract(actual[key], value)
                for key, value in expected.items()
            )
        return actual == expected

    if not contains_contract(scientific, SCIENTIFIC_CONFIG):
        raise ALV1Error("Scientific config settings differ from the AL-v1 protocol contract")
    if not contains_contract(acquisition, ACQUISITION_CONFIG):
        raise ALV1Error("Acquisition config settings differ from the AL-v1 protocol contract")


def current_git_state() -> dict[str, Any]:
    commit = run_git(["rev-parse", "HEAD"]).stdout.strip()
    status = run_git(["status", "--porcelain=v1", "--untracked-files=normal"]).stdout
    return {"commit": commit, "short_commit": commit[:12], "worktree_clean": not bool(status.strip()), "status_porcelain": status}


def _changed_paths(reference_commit: str, paths: tuple[str, ...]) -> list[str]:
    result = run_git(["diff", "--name-only", reference_commit, "--", *paths])
    staged = run_git(["diff", "--cached", "--name-only", reference_commit, "--", *paths])
    return sorted(set(result.stdout.splitlines()) | set(staged.stdout.splitlines()))


def validate_reference_commit(reference_commit: str) -> str:
    result = run_git(["rev-parse", "--verify", f"{reference_commit}^{{commit}}"], check=False)
    if result.returncode:
        raise ALV1Error(f"Invalid --reference-commit: {reference_commit}")
    return result.stdout.strip()


def check_execution_files(mode: str, reference_commit: str | None, warnings_out: list[str]) -> str:
    git_state = current_git_state()
    if mode == "frozen-final":
        if not reference_commit:
            raise ALV1Error("--reference-commit is required in frozen-final mode")
        reference_commit = validate_reference_commit(reference_commit)
        for path in EXECUTION_PATHS:
            if not tracked_status(path):
                raise ALV1Error(f"Frozen-final execution file is not Git-tracked: {path}")
            committed_bytes(path, reference_commit)
        changed = _changed_paths(reference_commit, EXECUTION_PATHS)
        if changed:
            raise ALV1Error(
                "Frozen-final scientific execution files differ from --reference-commit: "
                + ", ".join(changed)
            )
        return reference_commit

    for path in REQUIRED_TRACKED_PATHS:
        if not tracked_status(path):
            raise ALV1Error(f"Required AL-v1 config/manifest is not Git-tracked: {path}")
        committed_bytes(path, "HEAD")
    changed = _changed_paths(git_state["commit"], EXECUTION_PATHS)
    if changed:
        warnings_out.append(
            "Scientific execution files differ from current HEAD: " + ", ".join(changed)
        )
    return git_state["commit"]


def inspect_reference_hashes(
    *, mode: str, warnings_out: list[str], committed_contents: dict[str, bytes] | None = None
) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for relative, expected in REFERENCE_HASHES.items():
        if not expected:
            continue
        path = ROOT / relative
        committed_content = committed_contents is not None and relative in committed_contents
        if committed_content:
            actual = sha256_bytes(committed_contents[relative])
        else:
            if not path.is_file():
                actual = None
            else:
                actual = pilot.sha256_file(path)
        working_tree_hash = pilot.sha256_file(path) if path.is_file() else None
        record = {
            "path": relative,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "actual_source": "committed artifact" if committed_content else "working-tree input",
            "working_tree_sha256": working_tree_hash,
            "working_tree_matches_actual": working_tree_hash == actual,
            "matches": actual == expected,
        }
        records[relative] = record
        if actual != expected:
            message = f"Reference SHA-256 mismatch for {relative}: expected {expected}, got {actual or 'missing'}"
            if mode == "frozen-final":
                raise ALV1Error(message)
            warnings_out.append(message)
    return records


def check_applied_flowmo_patch(
    *, mode: str, tracked_patch: bytes, applied_patch: bytes, warnings_out: list[str]
) -> bool:
    """Enforce patch identity in frozen runs and record deviations in development."""
    matches = applied_patch == tracked_patch
    if not matches:
        message = "The FlowMO worktree patch differs from the tracked compatibility patch"
        if mode == "frozen-final":
            raise ALV1Error(message)
        warnings_out.append(message)
    return matches


def check_flowmo_worktree_status(
    *, mode: str, status_porcelain: str, warnings_out: list[str]
) -> list[str]:
    """Allow only the deliberate kernel patch inside the pinned FlowMO checkout."""
    changed_paths = []
    for line in status_porcelain.splitlines():
        if len(line) < 4:
            continue
        path = line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        changed_paths.append(path)
    unexpected = sorted(path for path in changed_paths if path != "GP/kernels.py")
    if unexpected:
        message = "Pinned FlowMO checkout has additional changed files: " + ", ".join(unexpected)
        if mode == "frozen-final":
            raise ALV1Error(message)
        warnings_out.append(message)
    return changed_paths


def environment_snapshot() -> dict[str, Any]:
    import importlib.metadata

    package_names = ("numpy", "gpflow", "tensorflow", "tensorflow-probability", "scipy", "rdkit")
    packages: dict[str, str | None] = {}
    for name in package_names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "os": platform.system(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "packages": packages,
        "numpy_rng_version": np.__version__,
        "device_policy": "CPU only",
    }


def warn_prominently(message: str) -> None:
    print(f"WARNING: AL-v1 reproducibility: {message}", file=sys.stderr, flush=True)
