"""Fast tests for AL-v1 manifest, policy, and acquisition contracts."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts import al_v1_common as al
from scripts import freeze_al_v1
from scripts import flowmo_gpr
from scripts import run_al_v1


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def _create_repo(root: Path, paths: tuple[str, ...]) -> str:
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.name", "AL-v1 tests")
    _git(root, "config", "user.email", "al-v1-tests@example.invalid")
    for relative in paths:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"committed: {relative}\n", encoding="utf-8")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "test baseline")
    return _git(root, "rev-parse", "HEAD")


class ALV1ManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pool_ids = al.pilot.read_id_file(al.ROOT / al.pilot.ARTIFACTS["pool"][0])
        self.test_ids = al.pilot.read_id_file(al.ROOT / al.pilot.ARTIFACTS["test"][0])
        self.initial_ids = al.pilot.read_id_file(al.ROOT / al.INITIAL_MANIFEST_PATH)
        self.random_ids = al.pilot.read_id_file(al.ROOT / al.RANDOM_MANIFEST_PATH)
        self.ledger = json.loads((al.ROOT / al.SEED_LEDGER_PATH).read_text(encoding="utf-8"))

    def test_exact_seeded_replay_uses_recorded_numpy_version(self) -> None:
        self.assertEqual(np.__version__, self.ledger["rng"]["numpy_version"])
        expected_initial, expected_random = al.expected_manifest_lists(self.pool_ids)
        self.assertEqual(self.initial_ids, expected_initial)
        self.assertEqual(self.random_ids, expected_random)
        freeze_al_v1.verify_replay()

    def test_runtime_manifest_validation_checks_structure_without_rng_replay(self) -> None:
        with mock.patch.object(al, "expected_manifest_lists", side_effect=AssertionError("runtime replayed RNG")):
            al.validate_manifest_content(
                pool_ids=self.pool_ids,
                test_ids=self.test_ids,
                seed_ledger=self.ledger,
                initial_ids=self.initial_ids,
                random_ids=self.random_ids,
            )

    def test_manifest_order_membership_and_seed_metadata_are_strict(self) -> None:
        reordered_initial = list(reversed(self.initial_ids))
        with self.assertRaisesRegex(al.ALV1Error, "frozen pool-file order"):
            al.validate_manifest_content(
                pool_ids=self.pool_ids, test_ids=self.test_ids, seed_ledger=self.ledger,
                initial_ids=reordered_initial, random_ids=self.random_ids,
            )
        with self.assertRaisesRegex(al.ALV1Error, "exactly once"):
            al.validate_manifest_content(
                pool_ids=self.pool_ids, test_ids=self.test_ids, seed_ledger=self.ledger,
                initial_ids=self.initial_ids, random_ids=self.random_ids[:-1] + [self.random_ids[0]],
            )
        bad_ledger = json.loads(json.dumps(self.ledger))
        bad_ledger["seeds"]["random_baseline_seed"] += 1
        with self.assertRaisesRegex(al.ALV1Error, "protocol seeds"):
            al.validate_manifest_content(
                pool_ids=self.pool_ids, test_ids=self.test_ids, seed_ledger=bad_ledger,
                initial_ids=self.initial_ids, random_ids=self.random_ids,
            )

    def test_acquisition_exact_ties_use_numeric_id_order(self) -> None:
        ids = ["10", "2", "1"]
        selected, scores = run_al_v1.acquisition_order(
            ids, np.asarray([0.5, 0.5, 0.5]), np.asarray([0.5, 0.5, 0.5]), batch_size=3,
        )
        self.assertEqual(selected, ["1", "2", "10"])
        self.assertEqual(set(scores), set(ids))

    def test_warm_start_variance_rescaling(self) -> None:
        self.assertEqual(flowmo_gpr.rescale_likelihood_variance(0.01, 1.5, 3.0), 0.0025)
        with self.assertRaises(flowmo_gpr.GPRFitError):
            flowmo_gpr.rescale_likelihood_variance(0.01, 0.0, 3.0)

    def test_non_scientific_config_metadata_is_allowed_but_model_changes_fail(self) -> None:
        scientific = json.loads(json.dumps(al.SCIENTIFIC_CONFIG))
        acquisition = json.loads(json.dumps(al.ACQUISITION_CONFIG))
        scientific["note"] = "extra provenance is allowed"
        al.validate_config_semantics(scientific, acquisition)
        scientific["model"]["batch_size"] += 1
        with self.assertRaisesRegex(al.ALV1Error, "Scientific config settings"):
            al.validate_config_semantics(scientific, acquisition)


class ALV1GitAndHashPolicyTests(unittest.TestCase):
    def test_committed_manifest_is_loaded_and_worktree_copy_only_warns(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _create_repo(root, (al.INITIAL_MANIFEST_PATH,))
            path = root / al.INITIAL_MANIFEST_PATH
            path.write_text("identifier\nworking-copy\n", encoding="utf-8")
            warnings: list[str] = []
            with mock.patch.object(al, "ROOT", root):
                content = al.load_committed_artifact(al.INITIAL_MANIFEST_PATH, warnings)
            self.assertEqual(content.decode("utf-8"), f"committed: {al.INITIAL_MANIFEST_PATH}\n")
            self.assertEqual(len(warnings), 1)
            self.assertIn("using HEAD:", warnings[0])
            path.unlink()
            missing_warnings: list[str] = []
            with mock.patch.object(al, "ROOT", root):
                missing_content = al.load_committed_artifact(al.INITIAL_MANIFEST_PATH, missing_warnings)
            self.assertEqual(missing_content, content)
            self.assertTrue(any("working-tree copy" in item.lower() and "missing" in item.lower() for item in missing_warnings))

    def test_hash_mismatch_warns_in_development_and_fails_frozen_final(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "input.csv").write_text("changed\n", encoding="utf-8")
            expected = al.sha256_bytes(b"expected\n")
            with mock.patch.object(al, "ROOT", root), mock.patch.dict(al.REFERENCE_HASHES, {"input.csv": expected}, clear=True):
                warnings: list[str] = []
                records = al.inspect_reference_hashes(mode="development", warnings_out=warnings)
                self.assertFalse(records["input.csv"]["matches"])
                self.assertTrue(any("SHA-256 mismatch" in item for item in warnings))
                with self.assertRaisesRegex(al.ALV1Error, "SHA-256 mismatch"):
                    al.inspect_reference_hashes(mode="frozen-final", warnings_out=[])

    def test_flowmo_patch_mismatch_warns_in_development_and_fails_frozen_final(self) -> None:
        warnings: list[str] = []
        matches = al.check_applied_flowmo_patch(
            mode="development", tracked_patch=b"tracked patch", applied_patch=b"changed patch",
            warnings_out=warnings,
        )
        self.assertFalse(matches)
        self.assertTrue(any("FlowMO worktree patch differs" in item for item in warnings))
        with self.assertRaisesRegex(al.ALV1Error, "FlowMO worktree patch differs"):
            al.check_applied_flowmo_patch(
                mode="frozen-final", tracked_patch=b"tracked patch", applied_patch=b"changed patch",
                warnings_out=[],
            )

    def test_flowmo_checkout_allows_only_the_expected_kernel_patch(self) -> None:
        warnings: list[str] = []
        self.assertEqual(
            al.check_flowmo_worktree_status(
                mode="development", status_porcelain=" M GP/kernels.py\n", warnings_out=warnings,
            ),
            ["GP/kernels.py"],
        )
        self.assertEqual(warnings, [])
        with self.assertRaisesRegex(al.ALV1Error, "additional changed files"):
            al.check_flowmo_worktree_status(
                mode="frozen-final", status_porcelain=" M GP/other.py\n", warnings_out=[],
            )
        dev_warnings: list[str] = []
        al.check_flowmo_worktree_status(
            mode="development", status_porcelain=" M GP/other.py\n", warnings_out=dev_warnings,
        )
        self.assertTrue(any("additional changed files" in item for item in dev_warnings))

    def test_final_git_guard_ignores_unrelated_dirty_paths_and_rejects_execution_edits(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            commit = _create_repo(root, al.EXECUTION_PATHS)
            (root / "notes.txt").write_text("unrelated edit\n", encoding="utf-8")
            with mock.patch.object(al, "ROOT", root):
                self.assertEqual(al.check_execution_files("frozen-final", commit, []), commit)
                (root / "scripts/run_al_v1.py").write_text("modified execution\n", encoding="utf-8")
                with self.assertRaisesRegex(al.ALV1Error, "differ from --reference-commit"):
                    al.check_execution_files("frozen-final", commit, [])

    def test_development_mode_warns_for_relevant_dirty_paths_and_continues(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _create_repo(root, al.EXECUTION_PATHS)
            (root / "scripts/run_al_v1.py").write_text("development edit\n", encoding="utf-8")
            with mock.patch.object(al, "ROOT", root):
                warnings: list[str] = []
                commit = al.check_execution_files("development", None, warnings)
            self.assertEqual(len(commit), 40)
            self.assertTrue(any("Scientific execution files differ" in item for item in warnings))


if __name__ == "__main__":
    unittest.main()
