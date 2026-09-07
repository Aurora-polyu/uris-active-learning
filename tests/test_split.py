"""Tests for the version-1 fixed experimental split."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.make_split import (
    DEFAULT_INPUT,
    EXPECTED_MOLECULES,
    SPLIT_SEED,
    make_split,
    read_population_ids,
    read_split_ids,
    split_ids,
    validate_split,
)


class FixedSplitTests(unittest.TestCase):
    def test_committed_split_is_complete_disjoint_and_reproducible(self) -> None:
        population_ids = read_population_ids(DEFAULT_INPUT)
        root = DEFAULT_INPUT.parents[2]
        pool_ids = read_split_ids(root / "data/splits/pool_ids_v1.csv")
        test_ids = read_split_ids(root / "data/splits/test_ids_v1.csv")

        validate_split(population_ids, pool_ids, test_ids, SPLIT_SEED)
        self.assertEqual(len(population_ids), EXPECTED_MOLECULES)
        self.assertEqual(len(pool_ids), 2_591)
        self.assertEqual(len(test_ids), 648)

    def test_rerunning_with_same_seed_writes_identical_ids(self) -> None:
        population_ids = read_population_ids(DEFAULT_INPUT)
        expected_pool, expected_test = split_ids(population_ids, SPLIT_SEED)
        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            pool_path = temporary_path / "pool.csv"
            test_path = temporary_path / "test.csv"
            make_split(DEFAULT_INPUT, pool_path, test_path, SPLIT_SEED)
            self.assertEqual(read_split_ids(pool_path), expected_pool)
            self.assertEqual(read_split_ids(test_path), expected_test)

    def test_unknown_identifier_is_rejected(self) -> None:
        population_ids = read_population_ids(DEFAULT_INPUT)
        pool_ids, test_ids = split_ids(population_ids, SPLIT_SEED)
        pool_ids[0] = "not-a-source-id"
        with self.assertRaisesRegex(ValueError, "unknown identifiers"):
            validate_split(population_ids, pool_ids, test_ids, SPLIT_SEED)


if __name__ == "__main__":
    unittest.main()
