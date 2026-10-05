#!/usr/bin/env python3
"""Create the canonical AL-v1 seed manifests and tracked configuration files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor" / "FlowMO"))

from scripts import al_v1_common as al


def _environment_document() -> dict[str, Any]:
    snapshot = al.environment_snapshot()
    snapshot["schema_version"] = "al-v1-environment-v1"
    return snapshot


def documents(pool_ids: list[str]) -> dict[str, bytes]:
    initial_ids, random_ids = al.expected_manifest_lists(pool_ids)
    refs = {
        name: {"path": relative, "sha256": expected, "row_count": count}
        for name, (relative, expected, count) in al.pilot.ARTIFACTS.items()
        if name in ("dataset", "pool", "test")
    }
    refs.update({
        "al_protocol": {
            "path": al.AL_PROTOCOL_PATH,
            "sha256": al.pilot.sha256_file(ROOT / al.AL_PROTOCOL_PATH),
        },
        "flowmo_pilot_protocol": {
            "path": al.pilot.PROTOCOL,
            "sha256": al.pilot.sha256_file(ROOT / al.pilot.PROTOCOL),
        },
        "flowmo_patch": {"path": al.pilot.PATCH_PATH, "sha256": al.pilot.PATCH_SHA256},
        "requirements_lock": {"path": al.pilot.LOCK_PATH, "sha256": al.pilot.LOCK_SHA256},
        "flowmo_source": {"commit": al.pilot.FLOWMO_COMMIT},
    })
    seed_ledger = {
        "schema_version": "al-v1-seed-ledger-v1",
        "seeds": {
            "initial_set_seed": al.INITIAL_SEED,
            "random_baseline_seed": al.RANDOM_SEED,
        },
        "rng": {"bit_generator": "PCG64", "numpy_version": np.__version__},
        "inputs": refs,
        "manifests": {
            "initial_set": al.INITIAL_MANIFEST_PATH,
            "random_order": al.RANDOM_MANIFEST_PATH,
            "initial_count": al.INITIAL_COUNT,
            "random_order_count": len(random_ids),
        },
    }
    return {
        al.INITIAL_MANIFEST_PATH: al.id_csv_bytes(initial_ids),
        al.RANDOM_MANIFEST_PATH: al.id_csv_bytes(random_ids),
        al.SEED_LEDGER_PATH: al.stable_json_bytes(seed_ledger),
        al.SCIENTIFIC_CONFIG_PATH: al.stable_json_bytes(al.SCIENTIFIC_CONFIG),
        al.ACQUISITION_CONFIG_PATH: al.stable_json_bytes(al.ACQUISITION_CONFIG),
        al.ENVIRONMENT_PATH: al.stable_json_bytes(_environment_document()),
    }


def load_pool_ids() -> list[str]:
    return al.pilot.read_id_file(ROOT / al.pilot.ARTIFACTS["pool"][0])


def write_once() -> list[str]:
    contents = documents(load_pool_ids())
    existing = [relative for relative in contents if (ROOT / relative).exists()]
    if existing:
        raise al.ALV1Error(
            "Refusing to replace existing canonical AL-v1 artifacts: " + ", ".join(existing)
        )
    for relative, content in contents.items():
        destination = ROOT / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    return list(contents)


def verify_replay() -> None:
    """Check exact RNG replay in the recorded NumPy environment (test utility)."""
    ledger = json.loads((ROOT / al.SEED_LEDGER_PATH).read_text(encoding="utf-8"))
    if ledger["rng"]["numpy_version"] != np.__version__:
        raise al.ALV1Error(
            f"Exact manifest replay requires NumPy {ledger['rng']['numpy_version']}; current is {np.__version__}"
        )
    initial, random_order = al.expected_manifest_lists(load_pool_ids())
    if al.pilot.read_id_file(ROOT / al.INITIAL_MANIFEST_PATH) != initial:
        raise al.ALV1Error("Initial-set manifest does not match exact recorded-seed replay")
    if al.pilot.read_id_file(ROOT / al.RANDOM_MANIFEST_PATH) != random_order:
        raise al.ALV1Error("Random-order manifest does not match exact recorded-seed replay")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--write-once", action="store_true", help="Create missing canonical AL-v1 artifacts; never overwrite")
    choice.add_argument("--verify-replay", action="store_true", help="Replay manifests under the recorded NumPy version")
    args = parser.parse_args(argv)
    try:
        if args.write_once:
            for relative in write_once():
                print(f"created {relative}")
        else:
            verify_replay()
            print(f"AL-v1 seed replay matches NumPy {np.__version__}")
    except Exception as exc:
        print(f"AL-v1 manifest operation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
