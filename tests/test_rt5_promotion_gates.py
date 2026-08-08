import datetime as dt
from pathlib import Path

import pytest

from marketreason.contracts.retraining import (
    ChallengerEvaluationReport,
    ChallengerRunReport,
    GateComparison,
    GateOutcome,
    GatePolicyStatus,
    ModelBundleReference,
    PromotionGateDefinition,
    PromotionGatePolicy,
    TimeWindow,
)
from marketreason.retraining.challenger import (
    persist_challenger_evaluation,
    persist_challenger_report,
    sha256_file,
)
from marketreason.retraining.promotion import (
    PromotionGateError,
    build_promotion_report,
    evaluate_metric_gate,
    persist_promotion_report,
)


def _window() -> TimeWindow:
    return TimeWindow(
        start_at_utc=dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc),
        end_at_utc=dt.datetime(2026, 2, 1, tzinfo=dt.timezone.utc),
        sample_count=100,
    )


def _bundle(label: str) -> ModelBundleReference:
    return ModelBundleReference(
        bundle_dir=f"/fixtures/{label}",
        bundle_sha256=("a" if label == "candidate" else "b") * 64,
        file_sha256={"model.pt": ("c" if label == "candidate" else "d") * 64},
    )


def _evaluation(
    subject: str,
    *,
    slice_sha256: str = "e" * 64,
    accuracy: float,
    macro_f1: float,
) -> ChallengerEvaluationReport:
    return ChallengerEvaluationReport(
        evaluation_id=f"evaluation-{subject}",
        subject=subject,
        generated_at_utc=dt.datetime(2026, 7, 31, tzinfo=dt.timezone.utc),
        bundle=_bundle(subject),
        graph_dataset_sha256="f" * 64,
        dataset_version="fixture-v1",
        test_window=_window(),
        test_snapshot_count=20,
        test_node_observations=100,
        label_horizon_calendar_days=30,
        embargo_calendar_days=30,
        split_validation_passed=True,
        evaluation_slice_sha256=slice_sha256,
        training_seed=42,
        metrics={
            "direction_accuracy": accuracy,
            "macro_f1": macro_f1,
            "multiclass_log_loss": 0.5,
            "calibration_error": 0.1,
            "coverage": 0.95,
            "return_mae": 0.05,
        },
        segment_metrics={"sector:all": {"direction_accuracy": accuracy}},
        research_metrics={"cost_adjusted_benchmark_excess_return": 0.01},
        operational_metrics={
            "bundle_verified": 1.0,
            "api_smoke_passed": 1.0,
            "inference_failure_rate": 0.0,
        },
        validation_messages=["fixture"],
    )


def _policy(status: GatePolicyStatus = GatePolicyStatus.OWNER_APPROVED) -> PromotionGatePolicy:
    return PromotionGatePolicy(
        policy_version="fixture-policy-v1",
        status=status,
        minimum_test_snapshots=5,
        minimum_test_node_observations=25,
        minimum_seed_count=1,
        gates=[
            PromotionGateDefinition(
                gate_id="accuracy",
                metric_name="metrics.direction_accuracy",
                comparison=GateComparison.MINIMUM_IMPROVEMENT,
                direction="higher_is_better",
                minimum_delta=0.01,
            ),
            PromotionGateDefinition(
                gate_id="calibration",
                metric_name="metrics.calibration_error",
                comparison=GateComparison.NON_INFERIORITY,
                direction="lower_is_better",
                maximum_regression=0.02,
            ),
            PromotionGateDefinition(
                gate_id="api-smoke",
                metric_name="operational_metrics.api_smoke_passed",
                comparison=GateComparison.MINIMUM_ABSOLUTE,
                direction="higher_is_better",
                absolute_threshold=1.0,
            ),
        ],
    )


def _challenger_report(tmp_path: Path, *, mismatched_slice: bool = False) -> Path:
    candidate = _evaluation("candidate", accuracy=0.63, macro_f1=0.61)
    champion = _evaluation(
        "champion",
        accuracy=0.60,
        macro_f1=0.60,
        slice_sha256=("9" * 64 if mismatched_slice else "e" * 64),
    )
    candidate_path = tmp_path / "candidate_evaluation.json"
    champion_path = tmp_path / "champion_evaluation.json"
    persist_challenger_evaluation(candidate, candidate_path)
    persist_challenger_evaluation(champion, champion_path)
    request_path = tmp_path / "request.json"
    request_path.write_text("{}\n", encoding="utf-8")
    report = ChallengerRunReport(
        run_id="run-fixture",
        launch_decision_id="CHAL-fixture",
        completed_at_utc=dt.datetime(2026, 7, 31, tzinfo=dt.timezone.utc),
        request_path=str(request_path.resolve()),
        request_sha256=sha256_file(request_path),
        candidate_bundle=candidate.bundle,
        candidate_evaluation=candidate,
        candidate_evaluation_path=str(candidate_path.resolve()),
        candidate_evaluation_sha256=sha256_file(candidate_path),
        champion_evaluation=champion,
        champion_evaluation_path=str(champion_path.resolve()),
        champion_evaluation_sha256=sha256_file(champion_path),
        gold_to_tensor_lineage_verified=True,
        limitations=["fixture"],
    )
    report_path = tmp_path / "challenger_report.json"
    persist_challenger_report(report, report_path)
    return report_path


def test_metric_gates_distinguish_failure_from_missing_evidence():
    candidate = _evaluation("candidate", accuracy=0.605, macro_f1=0.6)
    champion = _evaluation("champion", accuracy=0.60, macro_f1=0.6)
    definition = _policy().gates[0]

    failed = evaluate_metric_gate(definition, candidate=candidate, champion=champion)
    missing = evaluate_metric_gate(definition, candidate=candidate, champion=None)

    assert failed.outcome is GateOutcome.FAIL
    assert missing.outcome is GateOutcome.INCONCLUSIVE


def test_complete_identical_evidence_becomes_ready_for_owner_review(tmp_path):
    report = build_promotion_report(
        challenger_report_path=_challenger_report(tmp_path),
        policy=_policy(),
        candidate_model_version="7",
        gate_code_commit="1" * 40,
        gate_environment_lock_sha256="2" * 64,
    )

    assert report.automated_outcome is GateOutcome.PASS
    assert report.owner_review_ready is True
    assert report.owner_approval_required is True
    assert report.publication_performed is False
    assert all(gate.outcome is GateOutcome.PASS for gate in report.gates)


def test_slice_mismatch_fails_and_fixture_policy_is_inconclusive(tmp_path):
    mismatch = build_promotion_report(
        challenger_report_path=_challenger_report(tmp_path / "mismatch", mismatched_slice=True),
        policy=_policy(),
    )
    fixture = build_promotion_report(
        challenger_report_path=_challenger_report(tmp_path / "fixture"),
        policy=_policy(GatePolicyStatus.FIXTURE_ONLY),
    )

    assert mismatch.automated_outcome is GateOutcome.FAIL
    assert mismatch.owner_review_ready is False
    assert fixture.automated_outcome is GateOutcome.INCONCLUSIVE
    assert any("fixture-only" in limitation for limitation in fixture.limitations)


def test_promotion_report_persistence_is_immutable_and_idempotent(tmp_path):
    report = build_promotion_report(
        challenger_report_path=_challenger_report(tmp_path),
        policy=_policy(),
    )
    output = tmp_path / "promotion_report.json"

    first = persist_promotion_report(report, output)
    second = persist_promotion_report(report, output)
    assert first == second

    changed = report.model_copy(update={"report_id": "different"})
    with pytest.raises(PromotionGateError, match="immutable promotion report"):
        persist_promotion_report(changed, output)
