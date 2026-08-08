import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.pipeline.promote import (
    REQUIRED_BUNDLE_FILES,
    BundlePointer,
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

    def _pointer(self, candidate: Path, pointer_path: Path) -> BundlePointer:
        descriptor = inspect_bundle(candidate)
        pointer = BundlePointer(
            schema_version=2,
            bundle_dir=str(candidate.resolve()),
            bundle_sha256=descriptor.bundle_sha256,
            file_sha256=descriptor.file_sha256,
            decision_id="PROM-TEST",
            approved_by="project-owner",
            approved_at_utc="2026-08-08T12:00:00+00:00",
            promoted_at_utc="2026-08-08T12:01:00+00:00",
        )
        pointer_path.parent.mkdir(parents=True, exist_ok=True)
        pointer_path.write_text(json.dumps(pointer.to_dict()), encoding="utf-8")
        return pointer

    def test_bundle_inspection_is_deterministic(self):
        candidate = self._candidate("candidate-a", "a")

        assert inspect_bundle(candidate) == inspect_bundle(candidate)

    def test_schema_v1_promotion_is_retired(self):
        candidate = self._candidate("candidate-a", "a")
        descriptor = inspect_bundle(candidate)
        approval = self.root / "legacy-approval.json"
        approval.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "decision_id": "PROM-LEGACY",
                    "approved_by": "project-owner",
                    "approved_at_utc": "2026-07-17T20:05:00+00:00",
                    "owner_approved": True,
                    "candidate_dir": str(candidate.resolve()),
                    "candidate_bundle_sha256": descriptor.bundle_sha256,
                    "expected_current_bundle_sha256": None,
                }
            ),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(PromotionError, "schema-v1 promotion is retired"):
            promote_candidate(candidate, approval, self.root / "current_bundle.json")

    def test_served_bundle_mutation_is_detected(self):
        candidate = self._candidate("candidate-a", "a")
        pointer_path = self.root / "serving" / "current_bundle.json"
        pointer = self._pointer(candidate, pointer_path)

        self.assertEqual(load_bundle_pointer(pointer_path), pointer)
        (candidate / "model.pt").write_bytes(b"changed-after-approval")

        with self.assertRaisesRegex(PromotionError, "approved bundle pointer"):
            load_bundle_pointer(pointer_path)


if __name__ == "__main__":
    unittest.main()
