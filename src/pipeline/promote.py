from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REQUIRED_BUNDLE_FILES = (
    "model.pt",
    "scaler.json",
    "calibration.json",
    "artifact_manifest.json",
    "thresholds.json",
    "splits.json",
    "test_indices.json",
    "baseline_metrics.json",
)
POINTER_SCHEMA_VERSION = 1
APPROVAL_SCHEMA_VERSION = 1


class PromotionError(RuntimeError):
    """Raised when a candidate cannot be safely promoted."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PromotionError(f"JSON file does not exist: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise PromotionError(f"cannot read JSON file {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise PromotionError(f"JSON file must contain an object: {path}")
    return payload


def _required_string(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise PromotionError(f"{key} must be a non-empty string")
    return value.strip()


def _validate_utc_timestamp(value: str, field_name: str) -> str:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PromotionError(f"{field_name} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise PromotionError(f"{field_name} must include a timezone")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class BundleDescriptor:
    bundle_dir: str
    bundle_sha256: str
    file_sha256: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PromotionApproval:
    schema_version: int
    decision_id: str
    approved_by: str
    approved_at_utc: str
    owner_approved: bool
    candidate_dir: str
    candidate_bundle_sha256: str
    expected_current_bundle_sha256: str | None

    @classmethod
    def load(cls, path: str | Path) -> "PromotionApproval":
        payload = _read_json(Path(path))
        if payload.get("schema_version") != APPROVAL_SCHEMA_VERSION:
            raise PromotionError(f"approval schema_version must be {APPROVAL_SCHEMA_VERSION}")
        if payload.get("owner_approved") is not True:
            raise PromotionError("approval must contain owner_approved=true")
        expected = payload.get("expected_current_bundle_sha256")
        if expected is not None and (not isinstance(expected, str) or not expected.strip()):
            raise PromotionError(
                "expected_current_bundle_sha256 must be null or a non-empty string"
            )
        return cls(
            schema_version=APPROVAL_SCHEMA_VERSION,
            decision_id=_required_string(payload, "decision_id"),
            approved_by=_required_string(payload, "approved_by"),
            approved_at_utc=_validate_utc_timestamp(
                _required_string(payload, "approved_at_utc"), "approved_at_utc"
            ),
            owner_approved=True,
            candidate_dir=_required_string(payload, "candidate_dir"),
            candidate_bundle_sha256=_required_string(payload, "candidate_bundle_sha256"),
            expected_current_bundle_sha256=expected.strip() if expected is not None else None,
        )


@dataclass(frozen=True)
class BundlePointer:
    schema_version: int
    bundle_dir: str
    bundle_sha256: str
    file_sha256: dict[str, str]
    decision_id: str
    approved_by: str
    approved_at_utc: str
    promoted_at_utc: str
    previous_bundle_dir: str | None = None
    previous_bundle_sha256: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BundlePointer":
        if payload.get("schema_version") != POINTER_SCHEMA_VERSION:
            raise PromotionError(f"bundle pointer schema_version must be {POINTER_SCHEMA_VERSION}")
        file_sha256 = payload.get("file_sha256")
        if not isinstance(file_sha256, dict) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in file_sha256.items()
        ):
            raise PromotionError("bundle pointer file_sha256 must be a string mapping")
        previous_dir = payload.get("previous_bundle_dir")
        previous_sha = payload.get("previous_bundle_sha256")
        if previous_dir is not None and not isinstance(previous_dir, str):
            raise PromotionError("previous_bundle_dir must be null or a string")
        if previous_sha is not None and not isinstance(previous_sha, str):
            raise PromotionError("previous_bundle_sha256 must be null or a string")
        return cls(
            schema_version=POINTER_SCHEMA_VERSION,
            bundle_dir=_required_string(payload, "bundle_dir"),
            bundle_sha256=_required_string(payload, "bundle_sha256"),
            file_sha256=dict(file_sha256),
            decision_id=_required_string(payload, "decision_id"),
            approved_by=_required_string(payload, "approved_by"),
            approved_at_utc=_validate_utc_timestamp(
                _required_string(payload, "approved_at_utc"), "approved_at_utc"
            ),
            promoted_at_utc=_validate_utc_timestamp(
                _required_string(payload, "promoted_at_utc"), "promoted_at_utc"
            ),
            previous_bundle_dir=previous_dir,
            previous_bundle_sha256=previous_sha,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def resolved_bundle_dir(self, pointer_path: str | Path) -> Path:
        pointer_path = Path(pointer_path).resolve()
        bundle_dir = Path(self.bundle_dir)
        if not bundle_dir.is_absolute():
            bundle_dir = pointer_path.parent / bundle_dir
        return bundle_dir.resolve()


def inspect_bundle(
    candidate_dir: str | Path,
    *,
    require_promotable: bool = True,
) -> BundleDescriptor:
    candidate_dir = Path(candidate_dir).resolve()
    if not candidate_dir.is_dir():
        raise PromotionError(f"candidate bundle directory does not exist: {candidate_dir}")

    missing = [name for name in REQUIRED_BUNDLE_FILES if not (candidate_dir / name).is_file()]
    if missing:
        raise PromotionError(f"candidate bundle is missing required files: {missing}")

    manifest_payload = _read_json(candidate_dir / "artifact_manifest.json")
    required_manifest_fields = {
        "dataset_version",
        "feature_schema_version",
        "feature_names",
        "forecast_horizon_days",
        "generated_at_utc",
    }
    missing_manifest = sorted(required_manifest_fields.difference(manifest_payload))
    if missing_manifest:
        raise PromotionError(f"artifact manifest is missing required fields: {missing_manifest}")
    if manifest_payload.get("challenger_run_id") is not None:
        challenger_fields = {
            "gold_snapshot_id",
            "gold_manifest_sha256",
            "monitoring_report_id",
            "monitoring_decision_id",
            "training_dataset_sha256",
            "dataset_manifest_sha256",
            "config_sha256",
            "environment_lock_sha256",
            "gold_to_tensor_lineage_verified",
        }
        missing_challenger_fields = sorted(
            name for name in challenger_fields if manifest_payload.get(name) is None
        )
        if missing_challenger_fields:
            raise PromotionError(
                "challenger artifact manifest is missing lineage fields: "
                f"{missing_challenger_fields}"
            )
        if require_promotable and manifest_payload["gold_to_tensor_lineage_verified"] is not True:
            raise PromotionError(
                "challenger gold-to-tensor lineage is unverified; promotion is prohibited"
            )

    file_sha256 = {name: _sha256(candidate_dir / name) for name in REQUIRED_BUNDLE_FILES}
    digest = hashlib.sha256()
    for name in sorted(file_sha256):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha256[name].encode("ascii"))
        digest.update(b"\n")
    return BundleDescriptor(
        bundle_dir=str(candidate_dir),
        bundle_sha256=digest.hexdigest(),
        file_sha256=file_sha256,
    )


def load_bundle_pointer(pointer_path: str | Path, *, verify_bundle: bool = True) -> BundlePointer:
    pointer_path = Path(pointer_path)
    pointer = BundlePointer.from_dict(_read_json(pointer_path))
    if verify_bundle:
        actual = inspect_bundle(pointer.resolved_bundle_dir(pointer_path))
        if actual.bundle_sha256 != pointer.bundle_sha256:
            raise PromotionError("served bundle digest does not match the approved bundle pointer")
        if actual.file_sha256 != pointer.file_sha256:
            raise PromotionError("served bundle file hashes do not match the bundle pointer")
    return pointer


def _relative_bundle_path(bundle_dir: Path, pointer_path: Path) -> str:
    try:
        return os.path.relpath(bundle_dir, start=pointer_path.parent.resolve())
    except ValueError:
        return str(bundle_dir)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as stream:
            temp_name = stream.name
            json.dump(payload, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except OSError as exc:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
        raise PromotionError(f"failed to publish bundle pointer {path}: {exc}") from exc


def promote_candidate(
    candidate_dir: str | Path,
    approval_path: str | Path,
    pointer_path: str | Path,
) -> BundlePointer:
    candidate = inspect_bundle(candidate_dir)
    approval = PromotionApproval.load(approval_path)
    pointer_path = Path(pointer_path).resolve()

    if Path(approval.candidate_dir).resolve() != Path(candidate.bundle_dir):
        raise PromotionError("approval candidate_dir does not match the requested candidate")
    if approval.candidate_bundle_sha256 != candidate.bundle_sha256:
        raise PromotionError("approval is not bound to the candidate bundle digest")

    current: BundlePointer | None = None
    if pointer_path.exists():
        current = load_bundle_pointer(pointer_path)
        if (
            current.decision_id == approval.decision_id
            and current.bundle_sha256 == candidate.bundle_sha256
        ):
            return current
        if approval.expected_current_bundle_sha256 is None:
            raise PromotionError(
                "approval must bind expected_current_bundle_sha256 when a champion exists"
            )
        if current.bundle_sha256 != approval.expected_current_bundle_sha256:
            raise PromotionError(
                "current champion changed after approval; refusing stale promotion"
            )
    elif approval.expected_current_bundle_sha256 is not None:
        raise PromotionError("approval expected a champion, but no bundle pointer exists")

    promoted_at = datetime.now(timezone.utc).isoformat()
    pointer = BundlePointer(
        schema_version=POINTER_SCHEMA_VERSION,
        bundle_dir=_relative_bundle_path(Path(candidate.bundle_dir), pointer_path),
        bundle_sha256=candidate.bundle_sha256,
        file_sha256=candidate.file_sha256,
        decision_id=approval.decision_id,
        approved_by=approval.approved_by,
        approved_at_utc=approval.approved_at_utc,
        promoted_at_utc=promoted_at,
        previous_bundle_dir=current.bundle_dir if current is not None else None,
        previous_bundle_sha256=current.bundle_sha256 if current is not None else None,
    )
    _atomic_write_json(pointer_path, pointer.to_dict())
    return load_bundle_pointer(pointer_path)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect or promote an immutable model bundle under D-020 owner gates."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    inspect_cmd = commands.add_parser("inspect", help="hash and describe a candidate bundle")
    inspect_cmd.add_argument("--candidate-dir", required=True)

    apply_cmd = commands.add_parser("apply", help="atomically publish an approved bundle pointer")
    apply_cmd.add_argument("--candidate-dir", required=True)
    apply_cmd.add_argument("--approval", required=True)
    apply_cmd.add_argument("--pointer", default="artifacts/current_bundle.json")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        if args.command == "inspect":
            payload = inspect_bundle(args.candidate_dir).to_dict()
        else:
            payload = promote_candidate(
                candidate_dir=args.candidate_dir,
                approval_path=args.approval,
                pointer_path=args.pointer,
            ).to_dict()
    except PromotionError as exc:
        parser.error(str(exc))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
