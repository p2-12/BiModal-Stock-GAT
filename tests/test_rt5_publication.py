import datetime as dt
import json
from pathlib import Path

import pytest

from marketreason.contracts.retraining import (
    GateComparison,
    GateOutcome,
    GatePolicyStatus,
    MetricGate,
    PromotionGateDefinition,
    PromotionGatePolicy,
    PromotionReport,
)
from marketreason.retraining.promotion import persist_promotion_report
from src.pipeline.promote import (
    REQUIRED_BUNDLE_FILES,
    PromotionError,
    inspect_bundle,
    load_bundle_pointer,
    promote_candidate,
    rollback_champion,
)


class FakeAliasRegistry:
    def __init__(self):
        self.aliases: dict[tuple[str, str], str] = {}
        self.tags: dict[tuple[str, str], dict[str, str]] = {}

    def get_alias(self, name: str, alias: str) -> str | None:
        return self.aliases.get((name, alias))

    def get_version_tags(self, name: str, version: str) -> dict[str, str]:
        return dict(self.tags[(name, version)])

    def set_alias(self, name: str, alias: str, version: str) -> None:
        self.aliases[(name, alias)] = version

    def delete_alias(self, name: str, alias: str) -> None:
        self.aliases.pop((name, alias), None)


def _candidate(root: Path, name: str, run_id: str) -> Path:
    candidate = root / name
    candidate.mkdir(parents=True)
    for file_name in REQUIRED_BUNDLE_FILES:
        path = candidate / file_name
        if file_name == "artifact_manifest.json":
            path.write_text(
                json.dumps(
                    {
                        "dataset_version": "fixture-v1",
                        "feature_schema_version": "fixture-features-v1",
                        "feature_names": ["feature"],
                        "forecast_horizon_days": 30,
                        "generated_at_utc": "2026-08-01T12:00:00+00:00",
                        "challenger_run_id": run_id,
                        "gold_snapshot_id": "gold-fixture",
                        "gold_manifest_sha256": "a" * 64,
                        "monitoring_report_id": "monitor-fixture",
                        "monitoring_decision_id": "RETRAIN-fixture",
                        "training_dataset_sha256": "b" * 64,
                        "dataset_manifest_sha256": "c" * 64,
                        "config_sha256": "d" * 64,
                        "environment_lock_sha256": "e" * 64,
                        "gold_to_tensor_lineage_verified": True,
                        "training_seed": 42,
                    }
                ),
                encoding="utf-8",
            )
        else:
            path.write_bytes(f"{name}:{file_name}".encode())
    return candidate


def _promotion_report(
    path: Path,
    *,
    candidate_sha256: str,
    current_sha256: str | None,
    run_id: str,
    model_version: str,
    policy_status: GatePolicyStatus = GatePolicyStatus.OWNER_APPROVED,
) -> PromotionReport:
    definition = PromotionGateDefinition(
        gate_id="integrity",
        metric_name="operational_metrics.api_smoke_passed",
        comparison=GateComparison.MINIMUM_ABSOLUTE,
        direction="higher_is_better",
        absolute_threshold=1.0,
    )
    policy = PromotionGatePolicy(
        policy_version="fixture-approved-v1",
        status=policy_status,
        gates=[definition],
    )
    outcome = (
        GateOutcome.PASS
        if policy_status is GatePolicyStatus.OWNER_APPROVED
        else GateOutcome.INCONCLUSIVE
    )
    report = PromotionReport(
        report_id=f"promotion-{run_id}",
        challenger_run_id=run_id,
        candidate_bundle_sha256=candidate_sha256,
        current_champion_sha256=current_sha256,
        gate_policy=policy,
        candidate_model_version=model_version,
        gates=[
            MetricGate(
                gate_id=definition.gate_id,
                metric_name=definition.metric_name,
                comparison=definition.comparison,
                direction=definition.direction,
                candidate_value=1.0,
                absolute_threshold=definition.absolute_threshold,
                outcome=GateOutcome.PASS,
                reason="fixture smoke passed",
            )
        ],
        automated_outcome=outcome,
        owner_review_ready=outcome is GateOutcome.PASS,
        generated_at_utc=dt.datetime(2026, 8, 1, 12, tzinfo=dt.timezone.utc),
    )
    return persist_promotion_report(report, path)


def _approval(
    path: Path,
    *,
    candidate: Path,
    report_path: Path,
    report: PromotionReport,
    expected_current_sha256: str | None,
    candidate_version: str,
    expected_current_version: str | None,
) -> Path:
    descriptor = inspect_bundle(candidate)
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "decision_id": f"PROM-{candidate_version}",
                "approved_by": "project-owner",
                "approved_at_utc": "2026-08-01T13:00:00+00:00",
                "owner_approved": True,
                "candidate_dir": str(candidate.resolve()),
                "candidate_bundle_sha256": descriptor.bundle_sha256,
                "promotion_report_path": str(report_path.resolve()),
                "promotion_report_sha256": _sha256(report_path),
                "promotion_report_id": report.report_id,
                "expected_current_bundle_sha256": expected_current_sha256,
                "registered_model_name": "marketreason-gat",
                "candidate_model_version": candidate_version,
                "expected_current_model_version": expected_current_version,
            }
        ),
        encoding="utf-8",
    )
    return path


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prepare_promotion(
    tmp_path: Path,
    registry: FakeAliasRegistry,
    *,
    name: str,
    run_id: str,
    model_version: str,
    current_sha256: str | None,
    current_version: str | None,
):
    candidate = _candidate(tmp_path, name, run_id)
    descriptor = inspect_bundle(candidate)
    report_path = tmp_path / f"{name}-promotion-report.json"
    report = _promotion_report(
        report_path,
        candidate_sha256=descriptor.bundle_sha256,
        current_sha256=current_sha256,
        run_id=run_id,
        model_version=model_version,
    )
    registry.tags[("marketreason-gat", model_version)] = {
        "candidate_bundle_sha256": descriptor.bundle_sha256,
        "promotion_report_sha256": _sha256(report_path),
    }
    approval = _approval(
        tmp_path / f"{name}-approval.json",
        candidate=candidate,
        report_path=report_path,
        report=report,
        expected_current_sha256=current_sha256,
        candidate_version=model_version,
        expected_current_version=current_version,
    )
    return candidate, approval, descriptor


def test_rt5_alias_pointer_promotion_and_owner_gated_rollback(tmp_path):
    registry = FakeAliasRegistry()
    pointer_path = tmp_path / "current_bundle.json"
    first, first_approval, first_descriptor = _prepare_promotion(
        tmp_path,
        registry,
        name="candidate-one",
        run_id="run-one",
        model_version="1",
        current_sha256=None,
        current_version=None,
    )
    first_pointer = promote_candidate(
        first,
        first_approval,
        pointer_path,
        registry_client=registry,
    )
    second, second_approval, second_descriptor = _prepare_promotion(
        tmp_path,
        registry,
        name="candidate-two",
        run_id="run-two",
        model_version="2",
        current_sha256=first_pointer.bundle_sha256,
        current_version="1",
    )
    second_pointer = promote_candidate(
        second,
        second_approval,
        pointer_path,
        registry_client=registry,
    )

    assert second_pointer.bundle_sha256 == second_descriptor.bundle_sha256
    assert registry.aliases[("marketreason-gat", "champion")] == "2"
    assert registry.aliases[("marketreason-gat", "challenger")] == "2"
    assert registry.aliases[("marketreason-gat", "rollback")] == "1"

    rollback_approval = tmp_path / "rollback-approval.json"
    rollback_approval.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "decision_id": "ROLLBACK-001",
                "approved_by": "project-owner",
                "approved_at_utc": "2026-08-01T14:00:00+00:00",
                "owner_approved": True,
                "expected_current_bundle_sha256": second_descriptor.bundle_sha256,
                "target_rollback_bundle_sha256": first_descriptor.bundle_sha256,
                "registered_model_name": "marketreason-gat",
                "expected_current_model_version": "2",
                "target_rollback_model_version": "1",
                "reason": "fixture rollback drill",
            }
        ),
        encoding="utf-8",
    )
    rolled_back = rollback_champion(
        approval_path=rollback_approval,
        pointer_path=pointer_path,
        registry_client=registry,
    )

    assert rolled_back.bundle_sha256 == first_descriptor.bundle_sha256
    assert rolled_back.transition == "rollback"
    assert registry.aliases[("marketreason-gat", "champion")] == "1"
    assert registry.aliases[("marketreason-gat", "rollback")] == "2"
    assert load_bundle_pointer(pointer_path) == rolled_back
    assert (
        rollback_champion(
            approval_path=rollback_approval,
            pointer_path=pointer_path,
            registry_client=registry,
        )
        == rolled_back
    )


def test_failed_smoke_restores_pointer_and_aliases(tmp_path):
    registry = FakeAliasRegistry()
    pointer_path = tmp_path / "current_bundle.json"
    first, first_approval, _descriptor = _prepare_promotion(
        tmp_path,
        registry,
        name="candidate-one",
        run_id="run-one",
        model_version="1",
        current_sha256=None,
        current_version=None,
    )
    first_pointer = promote_candidate(
        first,
        first_approval,
        pointer_path,
        registry_client=registry,
    )
    prior_aliases = dict(registry.aliases)
    second, second_approval, _descriptor = _prepare_promotion(
        tmp_path,
        registry,
        name="candidate-two",
        run_id="run-two",
        model_version="2",
        current_sha256=first_pointer.bundle_sha256,
        current_version="1",
    )

    with pytest.raises(PromotionError, match="smoke check failed"):
        promote_candidate(
            second,
            second_approval,
            pointer_path,
            registry_client=registry,
            smoke_check=lambda _path: False,
        )

    assert load_bundle_pointer(pointer_path) == first_pointer
    assert registry.aliases == prior_aliases


def test_fixture_only_gate_report_cannot_be_promoted(tmp_path):
    registry = FakeAliasRegistry()
    candidate = _candidate(tmp_path, "candidate", "run-fixture")
    descriptor = inspect_bundle(candidate)
    report_path = tmp_path / "promotion-report.json"
    report = _promotion_report(
        report_path,
        candidate_sha256=descriptor.bundle_sha256,
        current_sha256=None,
        run_id="run-fixture",
        model_version="1",
        policy_status=GatePolicyStatus.FIXTURE_ONLY,
    )
    approval = _approval(
        tmp_path / "approval.json",
        candidate=candidate,
        report_path=report_path,
        report=report,
        expected_current_sha256=None,
        candidate_version="1",
        expected_current_version=None,
    )
    registry.tags[("marketreason-gat", "1")] = {
        "candidate_bundle_sha256": descriptor.bundle_sha256,
        "promotion_report_sha256": _sha256(report_path),
    }

    with pytest.raises(PromotionError, match="did not pass every required"):
        promote_candidate(
            candidate,
            approval,
            tmp_path / "pointer.json",
            registry_client=registry,
        )


def test_registered_version_must_bind_bundle_and_report_tags(tmp_path):
    registry = FakeAliasRegistry()
    candidate, approval, _descriptor = _prepare_promotion(
        tmp_path,
        registry,
        name="candidate",
        run_id="run-fixture",
        model_version="1",
        current_sha256=None,
        current_version=None,
    )
    registry.tags[("marketreason-gat", "1")]["candidate_bundle_sha256"] = "0" * 64

    with pytest.raises(PromotionError, match="registered candidate tags"):
        promote_candidate(
            candidate,
            approval,
            tmp_path / "pointer.json",
            registry_client=registry,
        )
