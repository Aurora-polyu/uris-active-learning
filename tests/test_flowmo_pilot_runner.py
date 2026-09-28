"""Lightweight contract tests for the frozen FlowMO pilot runner."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from scripts import run_flowmo_pilot_256 as pilot


class FlowMOPilotRunnerTests(unittest.TestCase):
    def test_frozen_split_membership_and_order(self) -> None:
        data = pilot.load_and_validate_data(verify_hashes=False)
        self.assertEqual(len(data["train_ids"]), 256)
        self.assertEqual(len(data["test_ids"]), 648)
        self.assertEqual(data["train_ids"], pilot.read_id_file(pilot.ROOT / pilot.ARTIFACTS["pilot"][0]))
        self.assertEqual(data["test_ids"], pilot.read_id_file(pilot.ROOT / pilot.ARTIFACTS["test"][0]))
        self.assertTrue(set(data["train_ids"]).isdisjoint(data["test_ids"]))
        self.assertTrue(set(data["train_ids"]).issubset(set(pilot.read_id_file(pilot.ROOT / pilot.ARTIFACTS["pool"][0]))))
        self.assertEqual([row["identifier"] for row in data["test_rows"]], data["test_ids"])

    def test_standardization_uses_only_supplied_training_labels(self) -> None:
        training = np.asarray([1.0, 2.0, 5.0], dtype=np.float64)
        mean, std, standardized = pilot.standardize_target(training)
        self.assertEqual(mean, 8.0 / 3.0)
        self.assertAlmostEqual(std, float(np.std(training, ddof=0)))
        self.assertEqual(standardized.dtype, np.float64)
        self.assertAlmostEqual(float(standardized.mean()), 0.0)
        # A large hypothetical held-out label is not an argument to the fit.
        self.assertEqual(mean, float(np.mean(training)))
        with self.assertRaises(pilot.PilotError):
            pilot.standardize_target(np.asarray([7.0, 7.0], dtype=np.float64))

    def test_inverse_transform_scales_variance_by_std_squared(self) -> None:
        mean_ev, variance_ev2 = pilot.inverse_mean_variance(
            np.asarray([0.0, 2.0], dtype=np.float64),
            np.asarray([1.0, 0.25], dtype=np.float64),
            mean_train=3.0,
            std_train=4.0,
        )
        np.testing.assert_array_equal(mean_ev, [3.0, 11.0])
        np.testing.assert_array_equal(variance_ev2, [16.0, 4.0])

    def test_target_selects_order_without_changing_protocol_task_order(self) -> None:
        self.assertEqual(pilot.target_execution_order("HOMO"), ("HOMO", "LUMO"))
        self.assertEqual(pilot.target_execution_order("LUMO"), ("LUMO", "HOMO"))
        self.assertEqual(pilot.TARGETS, ("HOMO", "LUMO"))
        env = {"determinism_settings": {}}
        config = pilot._config("run", datetime.now(timezone.utc), {}, env, {"artifact_records": {}})
        self.assertEqual(config["tasks"], ["HOMO", "LUMO"])
        with self.assertRaises(ValueError):
            pilot.target_execution_order("GAP")

    def test_git_cleanliness_is_detected_as_a_boolean(self) -> None:
        provenance = pilot._git_provenance()
        self.assertEqual(len(provenance["commit"]), 40)
        self.assertEqual(provenance["short_commit"], provenance["commit"][:12])
        self.assertIsInstance(provenance["worktree_clean"], bool)

    def test_prediction_csv_schema_order_values_and_row_count(self) -> None:
        data = pilot.load_and_validate_data(verify_hashes=False)
        rows = []
        for row in data["test_rows"]:
            rows.append({
                "molecule_id": row["identifier"], "smiles": row["smiles_canonical"],
                "y_true_ev": 0.0, "y_pred_ev": 0.1, "latent_variance_ev2": 0.2,
                "latent_std_ev": float(np.sqrt(0.2)), "predictive_variance_ev2": 0.3,
                "predictive_std_ev": float(np.sqrt(0.3)), "lower_95_ev": -0.9,
                "upper_95_ev": 1.1, "covered_95": True,
            })
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "predictions_homo.csv"
            pilot._write_predictions(path, rows)
            pilot.validate_prediction_file(path, data["test_ids"])
            with path.open(encoding="utf-8", newline="") as source:
                reader = csv.DictReader(source)
                self.assertEqual(reader.fieldnames, pilot.CSV_FIELDS)
                self.assertEqual(len(list(reader)), 648)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "strict.json"
            pilot.write_json(path, {"schema_version": "test", "tasks": ["HOMO", "LUMO"], "value": float("nan")})
            document = json.loads(path.read_text(encoding="utf-8"))
            self.assertIsNone(document["value"])
            self.assertTrue(path.read_bytes().endswith(b"\n"))


if __name__ == "__main__":
    unittest.main()
