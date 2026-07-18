import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.pipeline.promote import (
    REQUIRED_BUNDLE_FILES,
    PromotionError,
    inspect_bundle,
    load_bundle_pointer,
    promote_candidate,
)


class PromotionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def _candidate(self, name: str, marker: str) -> Path:
        candidate = self.root / name
        candidate.mkdir()
        manifest = {
            "dataset_version": "test-data",
            "feature_schema_version": "test-features",
            "feature_names": ["return_1d"],
            "forecast_horizon_days": 30,
            "generated_at_utc": "2026-07-17T20:00:00+00:00",
        }
        for file_name in REQUIRED_BUNDLE_FILES:
            path = candidate / file_name
            if file_name == "artifact_manifest.json":
                path.write_text(json.dumps(manifest), encoding="utf-8")
            elif file_name.endswith(".json"):
                path.write_text(json.dumps({"marker": marker}), encoding="utf-8")
            else:
                path.write_bytes(marker.encode("utf-8"))
        return candidate

    def _approval(
        self,
        candidate: Path,
        decision_id: str,
        expected_current: str | None,
        *,
        owner_approved: bool = True,
        bundle_sha256: str | None = None,
    ) -> Path:
        descriptor = inspect_bundle(candidate)
        path = self.root / f"{decision_id}.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "decision_id": decision_id,
                    "approved_by": "project-owner",
                    "approved_at_utc": "2026-07-17T20:05:00+00:00",
                    "owner_approved": owner_approved,
                    "candidate_dir": str(candidate.resolve()),
                    "candidate_bundle_sha256": bundle_sha256 or descriptor.bundle_sha256,
                    "expected_current_bundle_sha256": expected_current,
                }
            ),
            encoding="utf-8",
        )
        return path

    def test_initial_promotion_writes_verified_pointer(self):
        candidate = self._candidate("candidate-a", "a")
        approval = self._approval(candidate, "PROM-001", None)
        pointer_path = self.root / "serving" / "current_bundle.json"

        pointer = promote_candidate(candidate, approval, pointer_path)

        self.assertEqual(pointer.decision_id, "PROM-001")
        self.assertEqual(pointer.resolved_bundle_dir(pointer_path), candidate.resolve())
        self.assertEqual(load_bundle_pointer(pointer_path), pointer)
        self.assertIsNone(pointer.previous_bundle_sha256)

    def test_owner_approval_is_required(self):
        candidate = self._candidate("candidate-a", "a")
        approval = self._approval(
            candidate,
            "PROM-001",
            None,
            owner_approved=False,
        )

        with self.assertRaisesRegex(PromotionError, "owner_approved=true"):
            promote_candidate(candidate, approval, self.root / "current_bundle.json")

    def test_approval_is_bound_to_exact_bundle_digest(self):
        candidate = self._candidate("candidate-a", "a")
        approval = self._approval(
            candidate,
            "PROM-001",
            None,
            bundle_sha256="0" * 64,
        )

        with self.assertRaisesRegex(PromotionError, "candidate bundle digest"):
            promote_candidate(candidate, approval, self.root / "current_bundle.json")

    def test_stale_approval_cannot_replace_newer_champion(self):
        candidate_a = self._candidate("candidate-a", "a")
        candidate_b = self._candidate("candidate-b", "b")
        candidate_c = self._candidate("candidate-c", "c")
        pointer_path = self.root / "current_bundle.json"

        pointer_a = promote_candidate(
            candidate_a,
            self._approval(candidate_a, "PROM-001", None),
            pointer_path,
        )
        stale_b_approval = self._approval(
            candidate_b,
            "PROM-002",
            pointer_a.bundle_sha256,
        )
        pointer_c = promote_candidate(
            candidate_c,
            self._approval(candidate_c, "PROM-003", pointer_a.bundle_sha256),
            pointer_path,
        )

        self.assertEqual(pointer_c.previous_bundle_sha256, pointer_a.bundle_sha256)
        with self.assertRaisesRegex(PromotionError, "current champion changed"):
            promote_candidate(candidate_b, stale_b_approval, pointer_path)
        self.assertEqual(load_bundle_pointer(pointer_path).bundle_sha256, pointer_c.bundle_sha256)

    def test_served_bundle_mutation_is_detected(self):
        candidate = self._candidate("candidate-a", "a")
        approval = self._approval(candidate, "PROM-001", None)
        pointer_path = self.root / "current_bundle.json"
        promote_candidate(candidate, approval, pointer_path)

        (candidate / "model.pt").write_bytes(b"changed-after-approval")

        with self.assertRaisesRegex(PromotionError, "approved bundle pointer"):
            load_bundle_pointer(pointer_path)

    def test_repeating_same_decision_is_idempotent(self):
        candidate = self._candidate("candidate-a", "a")
        approval = self._approval(candidate, "PROM-001", None)
        pointer_path = self.root / "current_bundle.json"

        first = promote_candidate(candidate, approval, pointer_path)
        second = promote_candidate(candidate, approval, pointer_path)

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
