from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pydantic import ValidationError

from marketreason.contracts.retraining import (
    GateOutcome,
    GatePolicyStatus,
    OwnerPromotionApproval,
    RollbackApproval,
)
from marketreason.retraining.promotion import PromotionGateError, load_promotion_report
from src.pipeline.model_registry import AliasRegistry, MlflowAliasRegistry, RegistryError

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
POINTER_SCHEMA_VERSION = 2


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
    registered_model_name: str | None = None
    model_version: str | None = None
    previous_model_version: str | None = None
    promotion_report_id: str | None = None
    promotion_report_sha256: str | None = None
    transition: str = "promotion"

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BundlePointer":
        schema_version = payload.get("schema_version")
        if schema_version not in {1, POINTER_SCHEMA_VERSION}:
            raise PromotionError("bundle pointer schema_version must be 1 or 2")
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
        optional_strings = {
            name: payload.get(name)
            for name in (
                "registered_model_name",
                "model_version",
                "previous_model_version",
                "promotion_report_id",
                "promotion_report_sha256",
                "transition",
            )
        }
        invalid_optional = [
            name
            for name, value in optional_strings.items()
            if value is not None and not isinstance(value, str)
        ]
        if invalid_optional:
            raise PromotionError(
                f"bundle pointer optional fields must be strings: {sorted(invalid_optional)}"
            )
        return cls(
            schema_version=int(schema_version),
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
            registered_model_name=optional_strings["registered_model_name"],
            model_version=optional_strings["model_version"],
            previous_model_version=optional_strings["previous_model_version"],
            promotion_report_id=optional_strings["promotion_report_id"],
            promotion_report_sha256=optional_strings["promotion_report_sha256"],
            transition=optional_strings["transition"] or "promotion",
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def resolved_bundle_dir(self, pointer_path: str | Path) -> Path:
        pointer_path = Path(pointer_path).resolve()
        bundle_dir = Path(self.bundle_dir)
        if not bundle_dir.is_absolute():
            bundle_dir = pointer_path.parent / bundle_dir
        return bundle_dir.resolve()

    def resolved_previous_bundle_dir(self, pointer_path: str | Path) -> Path | None:
        if self.previous_bundle_dir is None:
            return None
        pointer_path = Path(pointer_path).resolve()
        bundle_dir = Path(self.previous_bundle_dir)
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


def _load_owner_promotion_approval(path: str | Path) -> OwnerPromotionApproval:
    try:
        return OwnerPromotionApproval.model_validate(_read_json(Path(path)))
    except ValidationError as exc:
        raise PromotionError(f"invalid RT-5 owner promotion approval: {exc}") from exc


def _load_rollback_approval(path: str | Path) -> RollbackApproval:
    try:
        return RollbackApproval.model_validate(_read_json(Path(path)))
    except ValidationError as exc:
        raise PromotionError(f"invalid owner rollback approval: {exc}") from exc


def _validate_promotion_report(
    *,
    candidate: BundleDescriptor,
    candidate_manifest: dict[str, Any],
    approval: OwnerPromotionApproval,
) -> tuple[str, str]:
    report_path = Path(approval.promotion_report_path).resolve()
    try:
        report_sha256 = _sha256(report_path)
    except OSError as exc:
        raise PromotionError(f"cannot hash promotion report {report_path}: {exc}") from exc
    if report_sha256 != approval.promotion_report_sha256:
        raise PromotionError("owner approval promotion-report digest is stale")
    try:
        report = load_promotion_report(report_path)
    except RuntimeError as exc:
        raise PromotionError(str(exc)) from exc
    if report.report_id != approval.promotion_report_id:
        raise PromotionError("owner approval references the wrong promotion report ID")
    if report.candidate_bundle_sha256 != candidate.bundle_sha256:
        raise PromotionError("promotion report is not bound to the candidate bundle")
    if report.current_champion_sha256 != approval.expected_current_bundle_sha256:
        raise PromotionError("promotion report and approval expect different champions")
    if report.automated_outcome is not GateOutcome.PASS or not report.owner_review_ready:
        raise PromotionError("promotion report did not pass every required automated gate")
    if (
        report.gate_policy is None
        or report.gate_policy.status is not GatePolicyStatus.OWNER_APPROVED
    ):
        raise PromotionError("promotion report does not use an owner-approved gate policy")
    if report.candidate_model_version not in {None, approval.candidate_model_version}:
        raise PromotionError("promotion report and approval model versions differ")
    challenger_run_id = candidate_manifest.get("challenger_run_id")
    if not isinstance(challenger_run_id, str) or not challenger_run_id:
        raise PromotionError("RT-5 promotion requires an RT-4 challenger bundle")
    if report.challenger_run_id != challenger_run_id:
        raise PromotionError("promotion report references a different challenger run")
    return report.report_id, approval.promotion_report_sha256


def _alias_snapshot(registry: AliasRegistry, name: str) -> dict[str, str | None]:
    return {
        alias: registry.get_alias(name, alias) for alias in ("champion", "challenger", "rollback")
    }


def _restore_aliases(
    registry: AliasRegistry,
    name: str,
    snapshot: dict[str, str | None],
) -> None:
    for alias, version in snapshot.items():
        if version is None:
            registry.delete_alias(name, alias)
        else:
            registry.set_alias(name, alias, version)


def _verify_registered_candidate(
    *,
    registry: AliasRegistry,
    approval: OwnerPromotionApproval,
    candidate: BundleDescriptor,
) -> None:
    tags = registry.get_version_tags(
        approval.registered_model_name,
        approval.candidate_model_version,
    )
    expected = {
        "candidate_bundle_sha256": candidate.bundle_sha256,
        "promotion_report_sha256": approval.promotion_report_sha256,
    }
    mismatched = [name for name, value in expected.items() if tags.get(name) != value]
    if mismatched:
        raise PromotionError(
            f"registered candidate tags do not bind promotion evidence: {sorted(mismatched)}"
        )


def _run_smoke_check(
    smoke_check: Callable[[Path], bool] | None,
    pointer_path: Path,
) -> None:
    if smoke_check is None:
        load_bundle_pointer(pointer_path)
        return
    try:
        passed = smoke_check(pointer_path)
    except Exception as exc:
        raise PromotionError(f"post-publication smoke check raised an error: {exc}") from exc
    if passed is not True:
        raise PromotionError("post-publication smoke check failed")


def _compensate_publication(
    *,
    pointer_path: Path,
    prior_pointer_payload: dict[str, Any] | None,
    registry: AliasRegistry,
    registered_model_name: str,
    prior_aliases: dict[str, str | None],
) -> None:
    errors: list[str] = []
    try:
        if prior_pointer_payload is None:
            pointer_path.unlink(missing_ok=True)
        else:
            _atomic_write_json(pointer_path, prior_pointer_payload)
    except OSError as exc:
        errors.append(f"pointer restoration failed: {exc}")
    try:
        _restore_aliases(registry, registered_model_name, prior_aliases)
    except Exception as exc:
        errors.append(f"alias restoration failed: {exc}")
    if errors:
        raise PromotionError("; ".join(errors))


def promote_candidate(
    candidate_dir: str | Path,
    approval_path: str | Path,
    pointer_path: str | Path,
    *,
    registry_client: AliasRegistry | None = None,
    smoke_check: Callable[[Path], bool] | None = None,
) -> BundlePointer:
    candidate = inspect_bundle(candidate_dir)
    approval_payload = _read_json(Path(approval_path))
    if approval_payload.get("schema_version") != 2:
        raise PromotionError(
            "schema-v1 promotion is retired; a passed RT-5 report and schema-v2 owner approval "
            "are required"
        )
    owner_approval = _load_owner_promotion_approval(approval_path)
    pointer_path = Path(pointer_path).resolve()
    candidate_manifest = _read_json(Path(candidate.bundle_dir) / "artifact_manifest.json")

    if Path(owner_approval.candidate_dir).resolve() != Path(candidate.bundle_dir):
        raise PromotionError("approval candidate_dir does not match the requested candidate")
    if owner_approval.candidate_bundle_sha256 != candidate.bundle_sha256:
        raise PromotionError("approval is not bound to the candidate bundle digest")

    promotion_report_id, promotion_report_sha256 = _validate_promotion_report(
        candidate=candidate,
        candidate_manifest=candidate_manifest,
        approval=owner_approval,
    )
    if registry_client is None:
        raise PromotionError("RT-5 promotion requires an MLflow alias registry client")
    _verify_registered_candidate(
        registry=registry_client,
        approval=owner_approval,
        candidate=candidate,
    )

    current: BundlePointer | None = None
    if pointer_path.exists():
        current = load_bundle_pointer(pointer_path)
        if (
            current.decision_id == owner_approval.decision_id
            and current.bundle_sha256 == candidate.bundle_sha256
        ):
            if (
                current.model_version != owner_approval.candidate_model_version
                or registry_client.get_alias(
                    owner_approval.registered_model_name,
                    "champion",
                )
                != owner_approval.candidate_model_version
            ):
                raise PromotionError(
                    "idempotent promotion evidence exists but alias/pointer state has drifted"
                )
            return current
        if owner_approval.expected_current_bundle_sha256 is None:
            raise PromotionError(
                "approval must bind expected_current_bundle_sha256 when a champion exists"
            )
        if current.bundle_sha256 != owner_approval.expected_current_bundle_sha256:
            raise PromotionError(
                "current champion changed after approval; refusing stale promotion"
            )
    if current is None and owner_approval.expected_current_bundle_sha256 is not None:
        raise PromotionError("approval expected a champion, but no bundle pointer exists")

    champion_alias = registry_client.get_alias(
        owner_approval.registered_model_name,
        "champion",
    )
    if champion_alias != owner_approval.expected_current_model_version:
        raise PromotionError("MLflow champion alias changed after owner approval")
    if (
        current is not None
        and current.model_version != owner_approval.expected_current_model_version
    ):
        raise PromotionError("serving pointer and owner-approved champion version differ")

    promoted_at = datetime.now(timezone.utc).isoformat()
    pointer = BundlePointer(
        schema_version=POINTER_SCHEMA_VERSION,
        bundle_dir=_relative_bundle_path(Path(candidate.bundle_dir), pointer_path),
        bundle_sha256=candidate.bundle_sha256,
        file_sha256=candidate.file_sha256,
        decision_id=owner_approval.decision_id,
        approved_by=owner_approval.approved_by,
        approved_at_utc=owner_approval.approved_at_utc.isoformat(),
        promoted_at_utc=promoted_at,
        previous_bundle_dir=current.bundle_dir if current is not None else None,
        previous_bundle_sha256=current.bundle_sha256 if current is not None else None,
        registered_model_name=owner_approval.registered_model_name,
        model_version=owner_approval.candidate_model_version,
        previous_model_version=(current.model_version if current is not None else None),
        promotion_report_id=promotion_report_id,
        promotion_report_sha256=promotion_report_sha256,
        transition="promotion",
    )
    prior_pointer_payload = _read_json(pointer_path) if pointer_path.exists() else None
    prior_aliases = _alias_snapshot(registry_client, owner_approval.registered_model_name)
    try:
        registry_client.set_alias(
            owner_approval.registered_model_name,
            "challenger",
            owner_approval.candidate_model_version,
        )
        if owner_approval.expected_current_model_version is not None:
            registry_client.set_alias(
                owner_approval.registered_model_name,
                "rollback",
                owner_approval.expected_current_model_version,
            )
        registry_client.set_alias(
            owner_approval.registered_model_name,
            "champion",
            owner_approval.candidate_model_version,
        )
        _atomic_write_json(pointer_path, pointer.to_dict())
        _run_smoke_check(smoke_check, pointer_path)
    except Exception as exc:
        try:
            _compensate_publication(
                pointer_path=pointer_path,
                prior_pointer_payload=prior_pointer_payload,
                registry=registry_client,
                registered_model_name=owner_approval.registered_model_name,
                prior_aliases=prior_aliases,
            )
        except PromotionError as compensation_error:
            raise PromotionError(
                f"promotion failed ({exc}); compensation also failed ({compensation_error})"
            ) from exc
        if isinstance(exc, PromotionError):
            raise
        raise PromotionError(f"promotion alias/pointer transaction failed: {exc}") from exc
    return load_bundle_pointer(pointer_path)


def rollback_champion(
    *,
    approval_path: str | Path,
    pointer_path: str | Path,
    registry_client: AliasRegistry | None = None,
    smoke_check: Callable[[Path], bool] | None = None,
) -> BundlePointer:
    approval = _load_rollback_approval(approval_path)
    pointer_path = Path(pointer_path).resolve()
    current = load_bundle_pointer(pointer_path)
    if (
        current.decision_id == approval.decision_id
        and current.bundle_sha256 == approval.target_rollback_bundle_sha256
        and current.transition == "rollback"
    ):
        if approval.registered_model_name is not None:
            if registry_client is None:
                raise PromotionError("registry-backed rollback requires an MLflow alias client")
            if (
                current.model_version != approval.target_rollback_model_version
                or registry_client.get_alias(approval.registered_model_name, "champion")
                != approval.target_rollback_model_version
            ):
                raise PromotionError(
                    "idempotent rollback evidence exists but alias/pointer state has drifted"
                )
        return current
    if current.bundle_sha256 != approval.expected_current_bundle_sha256:
        raise PromotionError("current champion changed after rollback approval")
    target_dir = current.resolved_previous_bundle_dir(pointer_path)
    if target_dir is None or current.previous_bundle_sha256 is None:
        raise PromotionError("serving pointer has no verified rollback target")
    target = inspect_bundle(target_dir)
    if target.bundle_sha256 != current.previous_bundle_sha256:
        raise PromotionError("rollback target bundle digest differs from serving pointer")
    if target.bundle_sha256 != approval.target_rollback_bundle_sha256:
        raise PromotionError("rollback approval is not bound to the target bundle")

    uses_registry = approval.registered_model_name is not None
    if uses_registry:
        if registry_client is None:
            raise PromotionError("registry-backed rollback requires an MLflow alias client")
        if current.registered_model_name != approval.registered_model_name:
            raise PromotionError("rollback approval and serving pointer model names differ")
        if current.model_version != approval.expected_current_model_version:
            raise PromotionError("rollback approval and current model versions differ")
        if current.previous_model_version != approval.target_rollback_model_version:
            raise PromotionError("rollback approval and target model versions differ")
        champion_alias = registry_client.get_alias(
            approval.registered_model_name,
            "champion",
        )
        if champion_alias != approval.expected_current_model_version:
            raise PromotionError("MLflow champion alias changed after rollback approval")

    rolled_back_at = datetime.now(timezone.utc).isoformat()
    pointer = BundlePointer(
        schema_version=POINTER_SCHEMA_VERSION,
        bundle_dir=_relative_bundle_path(target_dir, pointer_path),
        bundle_sha256=target.bundle_sha256,
        file_sha256=target.file_sha256,
        decision_id=approval.decision_id,
        approved_by=approval.approved_by,
        approved_at_utc=approval.approved_at_utc.isoformat(),
        promoted_at_utc=rolled_back_at,
        previous_bundle_dir=current.bundle_dir,
        previous_bundle_sha256=current.bundle_sha256,
        registered_model_name=approval.registered_model_name,
        model_version=approval.target_rollback_model_version,
        previous_model_version=approval.expected_current_model_version,
        transition="rollback",
    )
    if not uses_registry:
        prior_pointer_payload = _read_json(pointer_path)
        try:
            _atomic_write_json(pointer_path, pointer.to_dict())
            _run_smoke_check(smoke_check, pointer_path)
        except Exception as exc:
            _atomic_write_json(pointer_path, prior_pointer_payload)
            if isinstance(exc, PromotionError):
                raise
            raise PromotionError(f"rollback pointer transaction failed: {exc}") from exc
        return load_bundle_pointer(pointer_path)

    assert registry_client is not None
    assert approval.registered_model_name is not None
    assert approval.expected_current_model_version is not None
    assert approval.target_rollback_model_version is not None
    prior_pointer_payload = _read_json(pointer_path)
    prior_aliases = _alias_snapshot(registry_client, approval.registered_model_name)
    try:
        registry_client.set_alias(
            approval.registered_model_name,
            "challenger",
            approval.expected_current_model_version,
        )
        registry_client.set_alias(
            approval.registered_model_name,
            "rollback",
            approval.expected_current_model_version,
        )
        registry_client.set_alias(
            approval.registered_model_name,
            "champion",
            approval.target_rollback_model_version,
        )
        _atomic_write_json(pointer_path, pointer.to_dict())
        _run_smoke_check(smoke_check, pointer_path)
    except Exception as exc:
        try:
            _compensate_publication(
                pointer_path=pointer_path,
                prior_pointer_payload=prior_pointer_payload,
                registry=registry_client,
                registered_model_name=approval.registered_model_name,
                prior_aliases=prior_aliases,
            )
        except PromotionError as compensation_error:
            raise PromotionError(
                f"rollback failed ({exc}); compensation also failed ({compensation_error})"
            ) from exc
        if isinstance(exc, PromotionError):
            raise
        raise PromotionError(f"rollback alias/pointer transaction failed: {exc}") from exc
    return load_bundle_pointer(pointer_path)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect or promote an immutable model bundle under D-020 owner gates."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    inspect_cmd = commands.add_parser("inspect", help="hash and describe a candidate bundle")
    inspect_cmd.add_argument("--candidate-dir", required=True)
    inspect_cmd.add_argument("--promotion-report")

    apply_cmd = commands.add_parser("apply", help="atomically publish an approved bundle pointer")
    apply_cmd.add_argument("--candidate-dir", required=True)
    apply_cmd.add_argument("--approval", required=True)
    apply_cmd.add_argument("--pointer", default="artifacts/current_bundle.json")

    rollback_inspect = commands.add_parser(
        "rollback-inspect",
        help="describe the exact current and rollback targets for owner review",
    )
    rollback_inspect.add_argument("--pointer", default="artifacts/current_bundle.json")

    rollback_apply = commands.add_parser(
        "rollback-apply",
        help="restore the exact owner-approved prior champion",
    )
    rollback_apply.add_argument("--approval", required=True)
    rollback_apply.add_argument("--pointer", default="artifacts/current_bundle.json")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    try:
        if args.command == "inspect":
            descriptor = inspect_bundle(args.candidate_dir)
            manifest = _read_json(Path(descriptor.bundle_dir) / "artifact_manifest.json")
            payload = descriptor.to_dict()
            if manifest.get("challenger_run_id") is not None:
                if args.promotion_report is None:
                    raise PromotionError("RT-4 challenger inspection requires --promotion-report")
                report_path = Path(args.promotion_report).resolve()
                report = load_promotion_report(report_path)
                if report.candidate_bundle_sha256 != descriptor.bundle_sha256:
                    raise PromotionError("promotion report is bound to a different candidate")
                payload["promotion_report"] = {
                    "path": str(report_path),
                    "sha256": _sha256(report_path),
                    "report_id": report.report_id,
                    "automated_outcome": report.automated_outcome.value,
                    "owner_review_ready": report.owner_review_ready,
                    "policy_status": (
                        report.gate_policy.status.value if report.gate_policy is not None else None
                    ),
                }
        elif args.command == "apply":
            approval_payload = _read_json(Path(args.approval))
            payload = promote_candidate(
                candidate_dir=args.candidate_dir,
                approval_path=args.approval,
                pointer_path=args.pointer,
                registry_client=(
                    MlflowAliasRegistry() if approval_payload.get("schema_version") == 2 else None
                ),
            ).to_dict()
        elif args.command == "rollback-inspect":
            pointer = load_bundle_pointer(args.pointer)
            target_dir = pointer.resolved_previous_bundle_dir(args.pointer)
            if target_dir is None or pointer.previous_bundle_sha256 is None:
                raise PromotionError("serving pointer has no rollback target")
            target = inspect_bundle(target_dir)
            if target.bundle_sha256 != pointer.previous_bundle_sha256:
                raise PromotionError("rollback target bundle digest is invalid")
            payload = {
                "current_bundle_sha256": pointer.bundle_sha256,
                "target_rollback_bundle_sha256": target.bundle_sha256,
                "registered_model_name": pointer.registered_model_name,
                "expected_current_model_version": pointer.model_version,
                "target_rollback_model_version": pointer.previous_model_version,
                "owner_rollback_approval_required": True,
            }
        else:
            approval = _load_rollback_approval(args.approval)
            payload = rollback_champion(
                approval_path=args.approval,
                pointer_path=args.pointer,
                registry_client=(
                    MlflowAliasRegistry() if approval.registered_model_name is not None else None
                ),
            ).to_dict()
    except (PromotionError, PromotionGateError, RegistryError) as exc:
        parser.error(str(exc))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
