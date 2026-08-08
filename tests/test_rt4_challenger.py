import datetime as dt
import json
from pathlib import Path

import pytest

from marketreason.contracts.data import EodCompletenessReport, GoldSnapshotReference
from marketreason.contracts.retraining import (
    ChallengerEvaluationReport,
    ChallengerLaunchApproval,
    ChallengerRunInputs,
    EligibilityRule,
    ModelBundleReference,
    MonitoringPolicy,
    MonitoringReport,
    RetrainDecision,
    RetrainState,
    TimeWindow,
)
from marketreason.retraining.challenger import (
    ChallengerRunError,
    build_challenger_request,
    validate_launch_evidence,
)
from src.pipeline.challenger import execute_challenger
from src.pipeline.promote import REQUIRED_BUNDLE_FILES, PromotionError, inspect_bundle


def _gold() -> GoldSnapshotReference:
    return GoldSnapshotReference(
        manifest_path="/fixtures/gold/manifest.json",
        manifest_sha256="b" * 64,
        snapshot_id="gold-fixture",
        dataset_version="fixture-v1",
        available_cutoff_utc=dt.datetime(2026, 2, 1, tzinfo=dt.timezone.utc),
        security_master_build_id="security-fixture",
        validation_status="passed",
        completeness=EodCompletenessReport(
            calendar_name="XNYS",
            available_cutoff_utc=dt.datetime(2026, 2, 1, tzinfo=dt.timezone.utc),
            start_session=dt.date(2026, 1, 1),
            end_session=dt.date(2026, 1, 30),
            expected_listing_ids=["listing:aapl"],
            expected_rows=30,
            observed_rows=30,
            missing_rows=0,
            incomplete_sessions=[],
            complete_through_session=dt.date(2026, 1, 30),
            label_horizon_calendar_days=30,
            latest_mature_snapshot_session=None,
        ),
    )


def _window() -> TimeWindow:
    return TimeWindow(
        start_at_utc=dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc),
        end_at_utc=dt.datetime(2026, 1, 30, tzinfo=dt.timezone.utc),
        sample_count=30,
    )


def _monitor(arrays_path: Path, *, eligible: bool = True) -> MonitoringReport:
    state = RetrainState.ELIGIBLE if eligible else RetrainState.OBSERVE
    return MonitoringReport(
        report_id="monitor-fixture",
        generated_at_utc=dt.datetime(2026, 1, 30, tzinfo=dt.timezone.utc),
        dataset_path=str(arrays_path.resolve()),
        dataset_sha256="a" * 64,
        dataset_version="fixture-v1",
        gold_snapshot=_gold(),
        data_lineage_verified=True,
        prediction_lineage_verified=False,
        policy=MonitoringPolicy(),
        reference_window=_window(),
        current_window=_window(),
        metrics=[],
        alerts=[],
        decision=RetrainDecision(
            decision_id="RETRAIN-fixture",
            idempotency_key="eligibility-fixture",
            prior_state=RetrainState.OBSERVE,
            new_state=state,
            eligible=eligible,
            owner_action_required=eligible,
            allowed_next_action=("review_challenger_launch" if eligible else "continue_monitoring"),
            actor="system",
            created_at_utc=dt.datetime(2026, 1, 30, tzinfo=dt.timezone.utc),
            rules=[
                EligibilityRule(
                    rule_id="fixture",
                    passed=eligible,
                    reason="fixture eligibility",
                )
            ],
            metric_ids=[],
            reason="fixture",
        ),
    )


def _inputs(tmp_path: Path) -> ChallengerRunInputs:
    return ChallengerRunInputs(
        graph_dataset_path=str((tmp_path / "graph.pt").resolve()),
        graph_dataset_sha256="c" * 64,
        graph_arrays_path=str((tmp_path / "arrays.npz").resolve()),
        graph_arrays_sha256="a" * 64,
        dataset_manifest_path=str((tmp_path / "dataset-manifest.json").resolve()),
        dataset_manifest_sha256="d" * 64,
        dataset_version="fixture-v1",
        feature_schema_version="fixture-features-v1",
        label_rule="xnys_first_session_on_or_after_calendar_horizon_v1",
        label_horizon_calendar_days=30,
        embargo_calendar_days=30,
        gold_snapshot=_gold(),
        monitoring_report_path=str((tmp_path / "monitor.json").resolve()),
        monitoring_report_sha256="e" * 64,
        monitoring_report_id="monitor-fixture",
        monitoring_decision_id="RETRAIN-fixture",
        config_dir=str((tmp_path / "configs").resolve()),
        config_sha256="f" * 64,
        environment_lock_path=str((tmp_path / "uv.lock").resolve()),
        environment_lock_sha256="1" * 64,
        code_commit="2" * 40,
        seed=42,
        gold_to_tensor_lineage_verified=False,
    )


def _approval(inputs: ChallengerRunInputs) -> ChallengerLaunchApproval:
    return ChallengerLaunchApproval(
        decision_id="CHAL-20260730-001",
        approved_by="project-owner",
        approved_at_utc=dt.datetime(2026, 7, 30, 20, tzinfo=dt.timezone.utc),
        owner_approved=True,
        monitoring_report_id=inputs.monitoring_report_id,
        monitoring_decision_id=inputs.monitoring_decision_id,
        monitoring_report_sha256=inputs.monitoring_report_sha256,
        training_dataset_sha256=inputs.graph_dataset_sha256,
        dataset_manifest_sha256=inputs.dataset_manifest_sha256,
        gold_snapshot_id=inputs.gold_snapshot.snapshot_id,
        gold_manifest_sha256=inputs.gold_snapshot.manifest_sha256,
        config_sha256=inputs.config_sha256,
        expected_champion_bundle_sha256=None,
    )


def _write_candidate(candidate_dir: Path, request_run_id: str) -> None:
    candidate_dir.mkdir(parents=True)
    for name in REQUIRED_BUNDLE_FILES:
        path = candidate_dir / name
        if name == "artifact_manifest.json":
            path.write_text(
                json.dumps(
                    {
                        "dataset_version": "fixture-v1",
                        "feature_schema_version": "fixture-features-v1",
                        "feature_names": ["feature"],
                        "forecast_horizon_days": 30,
                        "generated_at_utc": "2026-07-30T20:00:00+00:00",
                        "challenger_run_id": request_run_id,
                        "gold_snapshot_id": "gold-fixture",
                        "gold_manifest_sha256": "b" * 64,
                        "monitoring_report_id": "monitor-fixture",
                        "monitoring_decision_id": "RETRAIN-fixture",
                        "training_dataset_sha256": "c" * 64,
                        "dataset_manifest_sha256": "d" * 64,
                        "config_sha256": "f" * 64,
                        "environment_lock_sha256": "1" * 64,
                        "gold_to_tensor_lineage_verified": False,
                    }
                ),
                encoding="utf-8",
            )
        else:
            path.write_bytes(f"{name}:fixture".encode())


def test_owner_launch_binding_and_eligibility_are_exact(tmp_path):
    inputs = _inputs(tmp_path)
    monitor = _monitor(Path(inputs.graph_arrays_path))
    validate_launch_evidence(monitor, inputs)

    first = build_challenger_request(
        approval=_approval(inputs),
        inputs=inputs,
        output_root=tmp_path,
        expected_champion_bundle_sha256=None,
    )
    second = build_challenger_request(
        approval=_approval(inputs),
        inputs=inputs,
        output_root=tmp_path,
        expected_champion_bundle_sha256=None,
    )
    assert first == second

    with pytest.raises(ChallengerRunError, match="not eligible"):
        validate_launch_evidence(
            _monitor(Path(inputs.graph_arrays_path), eligible=False),
            inputs,
        )

    changed = inputs.model_copy(update={"graph_dataset_sha256": "9" * 64})
    with pytest.raises(ChallengerRunError, match="approval does not bind exact inputs"):
        build_challenger_request(
            approval=_approval(inputs),
            inputs=changed,
            output_root=tmp_path,
            expected_champion_bundle_sha256=None,
        )


def test_challenger_execution_is_idempotent_and_never_publishes(tmp_path, monkeypatch):
    inputs = _inputs(tmp_path)
    approval_path = tmp_path / "approval.json"
    approval_path.write_text(_approval(inputs).model_dump_json(indent=2), encoding="utf-8")
    runner_calls = []

    def fake_runner(command):
        runner_calls.append(command)
        request_path = Path(command[command.index("--challenger-request") + 1])
        request_payload = json.loads(request_path.read_text(encoding="utf-8"))
        _write_candidate(
            Path(request_payload["candidate_output_dir"]),
            request_payload["run_id"],
        )

    def fake_evaluation(*, bundle_dir, subject, **_kwargs):
        descriptor = inspect_bundle(bundle_dir, require_promotable=False)
        return ChallengerEvaluationReport(
            evaluation_id=f"evaluation-{subject}",
            subject=subject,
            generated_at_utc=dt.datetime(2026, 7, 30, 20, tzinfo=dt.timezone.utc),
            bundle=ModelBundleReference(
                bundle_dir=descriptor.bundle_dir,
                bundle_sha256=descriptor.bundle_sha256,
                file_sha256=descriptor.file_sha256,
            ),
            graph_dataset_sha256=inputs.graph_dataset_sha256,
            dataset_version=inputs.dataset_version,
            test_window=_window(),
            test_snapshot_count=5,
            test_node_observations=5,
            label_horizon_calendar_days=30,
            embargo_calendar_days=30,
            split_validation_passed=True,
            metrics={"direction_accuracy": 0.6},
            validation_messages=["fixture"],
        )

    monkeypatch.setattr("src.pipeline.challenger.evaluate_local_bundle", fake_evaluation)

    first = execute_challenger(
        inputs=inputs,
        launch_approval_path=approval_path,
        output_root=tmp_path,
        champion_pointer_path=None,
        command_runner=fake_runner,
    )
    second = execute_challenger(
        inputs=inputs,
        launch_approval_path=approval_path,
        output_root=tmp_path,
        champion_pointer_path=None,
        command_runner=fake_runner,
    )

    assert first == second
    assert len(runner_calls) == 1
    assert first.publication_performed is False
    assert first.promotion_ready is False
    assert first.owner_promotion_approval_required is True

    Path(first.candidate_evaluation_path).write_text("changed", encoding="utf-8")
    with pytest.raises(ChallengerRunError, match="candidate evaluation digest"):
        execute_challenger(
            inputs=inputs,
            launch_approval_path=approval_path,
            output_root=tmp_path,
            champion_pointer_path=None,
            command_runner=fake_runner,
        )


def test_unverified_rt4_bundle_can_be_reported_but_not_promoted(tmp_path):
    candidate = tmp_path / "candidate"
    _write_candidate(candidate, "run-fixture")

    inspect_bundle(candidate, require_promotable=False)
    with pytest.raises(PromotionError, match="gold-to-tensor lineage is unverified"):
        inspect_bundle(candidate)
