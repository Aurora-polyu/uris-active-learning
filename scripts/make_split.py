#!/usr/bin/env python3
"""Create and validate the fixed version-1 URIS pool/test split.

The split contains identifiers only.  It deliberately has no dependency on any
model, representation, label budget, or acquisition strategy.
"""

from __future__ import annotations

import argparse
import csv
import random
import tempfile
from pathlib import Path


EXPECTED_MOLECULES = 3_239
TEST_FRACTION = 0.20
# This is the sole random seed for experimental split protocol v1.
SPLIT_SEED = 20260907
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data/processed/uris_molecules_v1.csv"
DEFAULT_POOL_OUTPUT = ROOT / "data/splits/pool_ids_v1.csv"
DEFAULT_TEST_OUTPUT = ROOT / "data/splits/test_ids_v1.csv"


def read_population_ids(path: Path) -> list[str]:
    """Read and validate the identifier column from the processed dataset."""
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or "identifier" not in reader.fieldnames:
            raise ValueError(f"{path} must contain an 'identifier' column")
        ids = [row["identifier"] for row in reader]

    if len(ids) != EXPECTED_MOLECULES:
        raise ValueError(f"Expected {EXPECTED_MOLECULES} molecules, found {len(ids)}")
    if any(not identifier.strip() for identifier in ids):
        raise ValueError("Processed dataset contains a blank identifier")
    if len(set(ids)) != len(ids):
        raise ValueError("Processed dataset contains duplicate identifiers")
    return ids


def split_ids(population_ids: list[str], seed: int = SPLIT_SEED) -> tuple[list[str], list[str]]:
    """Return deterministic pool and test identifiers for one explicit seed."""
    shuffled_ids = sorted(population_ids, key=lambda identifier: int(identifier))
    random.Random(seed).shuffle(shuffled_ids)
    test_count = round(len(shuffled_ids) * TEST_FRACTION)
    return shuffled_ids[test_count:], shuffled_ids[:test_count]


def read_split_ids(path: Path) -> list[str]:
    """Read an identifier-only split file."""
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["identifier"]:
            raise ValueError(f"{path} must have exactly one column: 'identifier'")
        return [row["identifier"] for row in reader]


def validate_split(
    population_ids: list[str], pool_ids: list[str], test_ids: list[str], seed: int = SPLIT_SEED
) -> None:
    """Fail unless the split is complete, valid, disjoint, and reproducible."""
    population = set(population_ids)
    pool = set(pool_ids)
    test = set(test_ids)

    if len(pool_ids) != len(pool):
        raise ValueError("Pool split contains duplicate identifiers")
    if len(test_ids) != len(test):
        raise ValueError("Test split contains duplicate identifiers")
    if pool & test:
        raise ValueError("Pool and test identifiers are not disjoint")
    if (unknown := (pool | test) - population):
        raise ValueError(f"Split contains unknown identifiers: {sorted(unknown)!r}")
    if pool | test != population:
        missing = population - (pool | test)
        raise ValueError(f"Split does not contain every source identifier; missing: {sorted(missing)!r}")

    expected_pool, expected_test = split_ids(population_ids, seed)
    if pool_ids != expected_pool or test_ids != expected_test:
        raise ValueError(f"Split does not reproduce the deterministic seed {seed}")


def write_ids(path: Path, identifiers: list[str]) -> None:
    """Atomically write a one-column identifier CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        writer = csv.writer(temporary)
        writer.writerow(["identifier"])
        writer.writerows([[identifier] for identifier in identifiers])
        temporary_path = Path(temporary.name)
    temporary_path.replace(path)


def make_split(input_path: Path, pool_output: Path, test_output: Path, seed: int = SPLIT_SEED) -> tuple[int, int]:
    """Write and then validate the fixed split; return pool and test sizes."""
    population_ids = read_population_ids(input_path)
    pool_ids, test_ids = split_ids(population_ids, seed)
    write_ids(pool_output, pool_ids)
    write_ids(test_output, test_ids)
    validate_split(population_ids, read_split_ids(pool_output), read_split_ids(test_output), seed)
    return len(pool_ids), len(test_ids)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--pool-output", type=Path, default=DEFAULT_POOL_OUTPUT)
    parser.add_argument("--test-output", type=Path, default=DEFAULT_TEST_OUTPUT)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pool_size, test_size = make_split(args.input, args.pool_output, args.test_output, args.seed)
    print(f"Fixed split v1 validated: pool={pool_size}, test={test_size}, seed={args.seed}")


if __name__ == "__main__":
    main()
