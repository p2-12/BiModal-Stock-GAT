"""Versioned contracts for monitoring, retraining, and model promotion."""

from __future__ import annotations

import math
from datetime import date
from enum import Enum
from typing import Literal

from pydantic import AwareDatetime, Field, field_validator, model_validator

from .base import ContractModel
from .data import GoldSnapshotReference, ObjectDigest


class MetricLayer(str, Enum):
    DATA_HEALTH = "data_health"
    FEATURE_DRIFT = "feature_drift"
    PREDICTION_DRIFT = "prediction_drift"
    GRAPH_DRIFT = "graph_drift"
    REALIZED_PERFORMANCE = "realized_performance"
    OPERATIONS = "operations"


class MetricDirection(str, Enum):
    HIGHER_IS_WORSE = "higher_is_worse"
    LOWER_IS_WORSE = "lower_is_worse"


class MetricStatus(str, Enum):
    PASS = "pass"
    WARNING = "warning"
    FAIL = "fail"
    INSUFFICIENT_DATA = "insufficient_data"


class AlertSeverity(str, Enum):
    WARNING = "warning"
    CRITICAL = "critical"


class RetrainState(str, Enum):
    HEALTHY = "healthy"
    OBSERVE = "observe"
    ELIGIBLE = "eligible"
    CANDIDATE_RUNNING = "candidate_running"
    CANDIDATE_PASSED = "candidate_passed"
    CANDIDATE_FAILED = "candidate_failed"
    AWAITING_OWNER = "awaiting_owner"
    PROMOTED = "promoted"
    CANDIDATE_REJECTED = "candidate_rejected"
    QUARANTINED = "quarantined"
    ROLLBACK_REVIEW = "rollback_review"


class ModelAlias(str, Enum):
    CHAMPION = "champion"
    CHALLENGER = "challenger"
    ROLLBACK = "rollback"


class GateOutcome(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


class GateComparison(str, Enum):
    MINIMUM_IMPROVEMENT = "minimum_improvement"
    NON_INFERIORITY = "non_inferiority"
    MINIMUM_ABSOLUTE = "minimum_absolute"
    MAXIMUM_ABSOLUTE = "maximum_absolute"


class GatePolicyStatus(str, Enum):
    FIXTURE_ONLY = "fixture_only"
    OWNER_APPROVED = "owner_approved"


class TimeWindow(ContractModel):
    start_at_utc: AwareDatetime
    end_at_utc: AwareDatetime
    sample_count: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_order(self) -> "TimeWindow":
        if self.end_at_utc < self.start_at_utc:
            raise ValueError("end_at_utc must not precede start_at_utc")
        return self


class MonitoringPolicy(ContractModel):
    policy_version: str = "bootstrap-v1-uncalibrated"
    reference_size: int = Field(default=40, ge=5)
    current_size: int = Field(default=20, ge=5)
    minimum_current_observations: int = Field(default=20, ge=5)
    feature_ks_warning: float = Field(default=0.10, ge=0.0, le=1.0)
    feature_ks_failure: float = Field(default=0.20, ge=0.0, le=1.0)
    graph_turnover_warning: float = Field(default=0.25, ge=0.0, le=1.0)
    graph_turnover_failure: float = Field(default=0.50, ge=0.0, le=1.0)
    prediction_ks_warning: float = Field(default=0.10, ge=0.0, le=1.0)
    prediction_ks_failure: float = Field(default=0.20, ge=0.0, le=1.0)
    coverage_warning: float = Field(default=0.80, ge=0.0, le=1.0)
    coverage_failure: float = Field(default=0.60, ge=0.0, le=1.0)
    operation_success_warning: float = Field(default=0.99, ge=0.0, le=1.0)
    operation_success_failure: float = Field(default=0.95, ge=0.0, le=1.0)
    bundle_verified_warning: float = Field(default=1.0, ge=0.0, le=1.0)
    bundle_verified_failure: float = Field(default=0.999999, ge=0.0, le=1.0)
    latency_p95_warning_ms: float = Field(default=1000.0, ge=0.0)
    latency_p95_failure_ms: float = Field(default=5000.0, ge=0.0)
    direction_accuracy_warning: float = Field(default=0.50, ge=0.0, le=1.0)
    direction_accuracy_failure: float = Field(default=0.40, ge=0.0, le=1.0)
    calibration_error_warning: float = Field(default=0.15, ge=0.0, le=1.0)
    calibration_error_failure: float = Field(default=0.25, ge=0.0, le=1.0)
    return_mae_warning: float = Field(default=0.10, ge=0.0)
    return_mae_failure: float = Field(default=0.20, ge=0.0)
    minimum_segment_outcomes: int = Field(default=5, ge=2)
    finite_ratio_warning: float = Field(default=0.999, ge=0.0, le=1.0)
    finite_ratio_failure: float = Field(default=0.99, ge=0.0, le=1.0)
    required_persistence: int = Field(default=2, ge=2)
    minimum_failed_features: int = Field(default=2, ge=1)

    @model_validator(mode="after")
    def validate_threshold_order(self) -> "MonitoringPolicy":
        if self.feature_ks_warning > self.feature_ks_failure:
            raise ValueError("feature KS warning threshold must not exceed failure threshold")
        if self.graph_turnover_warning > self.graph_turnover_failure:
            raise ValueError("graph turnover warning threshold must not exceed failure threshold")
        if self.prediction_ks_warning > self.prediction_ks_failure:
            raise ValueError("prediction KS warning threshold must not exceed failure threshold")
        if self.coverage_warning < self.coverage_failure:
            raise ValueError("coverage warning threshold must not be below failure threshold")
        if self.operation_success_warning < self.operation_success_failure:
            raise ValueError("operation-success warning threshold must not be below failure")
        if self.bundle_verified_warning < self.bundle_verified_failure:
            raise ValueError("bundle-verification warning threshold must not be below failure")
        if self.latency_p95_warning_ms > self.latency_p95_failure_ms:
            raise ValueError("latency warning threshold must not exceed failure threshold")
        if self.direction_accuracy_warning < self.direction_accuracy_failure:
            raise ValueError("direction-accuracy warning threshold must not be below failure")
        if self.calibration_error_warning > self.calibration_error_failure:
            raise ValueError("calibration-error warning threshold must not exceed failure")
        if self.return_mae_warning > self.return_mae_failure:
            raise ValueError("return-MAE warning threshold must not exceed failure")
        if self.finite_ratio_warning < self.finite_ratio_failure:
            raise ValueError("finite-ratio warning threshold must not be below failure threshold")
        return self


class MonitorMetric(ContractModel):
    schema_version: Literal[1] = 1
    metric_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    metric_version: str = "1"
    layer: MetricLayer
    entity_scope: str = Field(min_length=1)
    reference_window: TimeWindow
    current_window: TimeWindow
    value: float
    warning_threshold: float
    failure_threshold: float
    direction: MetricDirection
    status: MetricStatus
    reasons: list[str] = Field(default_factory=list)
    dataset_version: str = Field(min_length=1)
    model_version: str | None = None
    computed_at_utc: AwareDatetime

    @field_validator("value", "warning_threshold", "failure_threshold")
    @classmethod
    def require_finite_number(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("metric values and thresholds must be finite")
        return value


class DriftAlert(ContractModel):
    schema_version: Literal[1] = 1
    alert_id: str = Field(min_length=1)
    metric_id: str = Field(min_length=1)
    metric_name: str = Field(min_length=1)
    status: MetricStatus
    severity: AlertSeverity
    persistence_count: int = Field(ge=1)
    first_observed_at_utc: AwareDatetime
    last_observed_at_utc: AwareDatetime
    message: str = Field(min_length=1)


class EligibilityRule(ContractModel):
    rule_id: str = Field(min_length=1)
    passed: bool
    reason: str = Field(min_length=1)


class RetrainDecision(ContractModel):
    schema_version: Literal[1] = 1
    decision_id: str = Field(min_length=1)
    idempotency_key: str = Field(min_length=1)
    prior_state: RetrainState
    new_state: RetrainState
    eligible: bool
    owner_action_required: bool
    allowed_next_action: Literal[
        "continue_monitoring", "review_challenger_launch", "repair_or_backfill_data"
    ]
    actor: Literal["system", "project-owner"]
    created_at_utc: AwareDatetime
    rules: list[EligibilityRule]
    metric_ids: list[str]
    reason: str = Field(min_length=1)


class MonitoringReport(ContractModel):
    schema_version: Literal[1, 2, 3] = 3
    report_id: str = Field(min_length=1)
    generated_at_utc: AwareDatetime
    dataset_path: str = Field(min_length=1)
    dataset_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    dataset_version: str = Field(min_length=1)
    gold_snapshot: GoldSnapshotReference | None = None
    data_lineage_verified: bool = False
    prediction_batch: "PredictionBatchReference | None" = None
    outcome_batch: "OutcomeBatchReference | None" = None
    prediction_lineage_verified: bool = False
    policy: MonitoringPolicy
    reference_window: TimeWindow
    current_window: TimeWindow
    metrics: list[MonitorMetric]
    alerts: list[DriftAlert]
    decision: RetrainDecision


class PredictionProbabilities(ContractModel):
    sell: float = Field(ge=0.0, le=1.0)
    hold: float = Field(ge=0.0, le=1.0)
    buy: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_sum(self) -> "PredictionProbabilities":
        if not math.isclose(self.sell + self.hold + self.buy, 1.0, abs_tol=1e-6):
            raise ValueError("prediction probabilities must sum to one")
        return self


class PredictionSegments(ContractModel):
    sector: str = Field(min_length=1)
    liquidity_bucket: str = Field(min_length=1)
    regime: str = Field(min_length=1)
    listing_status: Literal["active", "delisted"]


class ChampionPrediction(ContractModel):
    schema_version: Literal[1] = 1
    prediction_id: str = Field(min_length=1)
    listing_id: str = Field(min_length=1)
    ticker: str = Field(min_length=1)
    snapshot_session: date
    predicted_at_utc: AwareDatetime
    model_alias: Literal["champion"] = "champion"
    model_version: str = Field(min_length=1)
    bundle_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    bundle_verified: bool
    predicted_return_30d: float
    probabilities: PredictionProbabilities
    predicted_class: Literal["sell", "hold", "buy"]
    confidence: float = Field(ge=0.0, le=1.0)
    abstained: bool
    sell_return_threshold: float
    buy_return_threshold: float
    latency_ms: float = Field(ge=0.0)
    operation_succeeded: bool
    failure_code: str | None = None
    trace_id: str = Field(min_length=1)
    segments: PredictionSegments

    @field_validator(
        "predicted_return_30d",
        "confidence",
        "sell_return_threshold",
        "buy_return_threshold",
        "latency_ms",
    )
    @classmethod
    def require_finite_prediction_value(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("prediction values must be finite")
        return value

    @model_validator(mode="after")
    def validate_prediction(self) -> "ChampionPrediction":
        if self.sell_return_threshold >= self.buy_return_threshold:
            raise ValueError("sell_return_threshold must be below buy_return_threshold")
        probabilities = self.probabilities.model_dump()
        expected_class = max(probabilities, key=probabilities.__getitem__)
        if self.predicted_class != expected_class:
            raise ValueError("predicted_class must identify the largest class probability")
        if not math.isclose(self.confidence, probabilities[expected_class], abs_tol=1e-6):
            raise ValueError("confidence must equal the predicted-class probability")
        if self.operation_succeeded and self.failure_code is not None:
            raise ValueError("successful predictions cannot carry a failure_code")
        if not self.operation_succeeded and self.failure_code is None:
            raise ValueError("failed predictions must carry a failure_code")
        return self


class PredictionBatchReference(ContractModel):
    manifest_path: str = Field(min_length=1)
    manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    batch_id: str = Field(min_length=1)
    row_count: int = Field(ge=1)
    model_version: str = Field(min_length=1)
    bundle_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    gold_snapshot_id: str = Field(min_length=1)
    gold_manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class PredictionBatchManifest(ContractModel):
    schema_version: Literal[1] = 1
    batch_id: str = Field(min_length=1)
    generated_at_utc: AwareDatetime
    model_alias: Literal["champion"] = "champion"
    model_version: str = Field(min_length=1)
    bundle_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    gold_snapshot: GoldSnapshotReference
    prediction_object: ObjectDigest
    row_count: int = Field(ge=1)
    validation_status: Literal["passed"]
    validation_messages: list[str]


class MaturedPredictionOutcome(ContractModel):
    schema_version: Literal[1] = 1
    prediction_id: str = Field(min_length=1)
    listing_id: str = Field(min_length=1)
    snapshot_session: date
    label_session: date
    label_available_at_utc: AwareDatetime
    realized_return_30d: float
    realized_class: Literal["sell", "hold", "buy"]
    direction_correct: bool
    absolute_error: float = Field(ge=0.0)
    squared_error: float = Field(ge=0.0)
    confidence: float = Field(ge=0.0, le=1.0)
    abstained: bool
    segments: PredictionSegments

    @field_validator("realized_return_30d", "absolute_error", "squared_error", "confidence")
    @classmethod
    def require_finite_outcome_value(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("outcome values must be finite")
        return value


class LabelJoinSummary(ContractModel):
    prediction_rows: int = Field(ge=1)
    joined_rows: int = Field(ge=0)
    not_yet_mature_rows: int = Field(ge=0)
    missing_snapshot_rows: int = Field(ge=0)
    missing_exact_label_rows: int = Field(ge=0)
    failed_prediction_rows: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_counts(self) -> "LabelJoinSummary":
        classified = (
            self.joined_rows
            + self.not_yet_mature_rows
            + self.missing_snapshot_rows
            + self.missing_exact_label_rows
            + self.failed_prediction_rows
        )
        if classified != self.prediction_rows:
            raise ValueError("label-join counts must classify every prediction row")
        return self


class OutcomeBatchReference(ContractModel):
    manifest_path: str = Field(min_length=1)
    manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    batch_id: str = Field(min_length=1)
    row_count: int = Field(ge=0)
    prediction_batch_id: str = Field(min_length=1)
    outcome_gold_snapshot_id: str = Field(min_length=1)
    outcome_gold_manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    summary: LabelJoinSummary


class OutcomeBatchManifest(ContractModel):
    schema_version: Literal[1] = 1
    batch_id: str = Field(min_length=1)
    generated_at_utc: AwareDatetime
    prediction_batch: PredictionBatchReference
    outcome_gold_snapshot: GoldSnapshotReference
    outcome_object: ObjectDigest
    summary: LabelJoinSummary
    validation_status: Literal["passed"]
    validation_messages: list[str]


class ThresholdRecommendation(ContractModel):
    metric_name: str = Field(min_length=1)
    direction: MetricDirection
    sample_count: int = Field(ge=1)
    warning_threshold: float
    failure_threshold: float

    @field_validator("warning_threshold", "failure_threshold")
    @classmethod
    def require_finite_threshold(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("threshold recommendations must be finite")
        return value


class ThresholdCalibrationReport(ContractModel):
    schema_version: Literal[1] = 1
    calibration_id: str = Field(min_length=1)
    policy_version: Literal["historical-v1-candidate"] = "historical-v1-candidate"
    generated_at_utc: AwareDatetime
    source_report_ids: list[str] = Field(min_length=1)
    stable_window_start: date
    stable_window_end: date
    horizon_calendar_days: int = Field(default=30, ge=1)
    matured_horizon_blocks: int = Field(ge=0)
    minimum_required_reports: int = Field(ge=2)
    minimum_required_horizon_blocks: int = Field(ge=2)
    status: Literal["candidate", "insufficient_data"]
    recommendations: list[ThresholdRecommendation]
    approved_for_monitoring: Literal[False] = False
    owner_approval_required: Literal[True] = True


class ModelBundleReference(ContractModel):
    bundle_dir: str = Field(min_length=1)
    bundle_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    file_sha256: dict[str, str] = Field(min_length=1)

    @field_validator("file_sha256")
    @classmethod
    def validate_file_hashes(cls, value: dict[str, str]) -> dict[str, str]:
        invalid = [
            name
            for name, digest in value.items()
            if not name
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ]
        if invalid:
            raise ValueError(f"bundle file hashes are invalid: {sorted(invalid)}")
        return value


class ChallengerLaunchApproval(ContractModel):
    schema_version: Literal[1] = 1
    decision_id: str = Field(min_length=1)
    approved_by: Literal["project-owner"]
    approved_at_utc: AwareDatetime
    owner_approved: Literal[True]
    monitoring_report_id: str = Field(min_length=1)
    monitoring_decision_id: str = Field(min_length=1)
    monitoring_report_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    training_dataset_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    dataset_manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    gold_snapshot_id: str = Field(min_length=1)
    gold_manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    config_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    expected_champion_bundle_sha256: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )


class ChallengerRunInputs(ContractModel):
    graph_dataset_path: str = Field(min_length=1)
    graph_dataset_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    graph_arrays_path: str = Field(min_length=1)
    graph_arrays_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    dataset_manifest_path: str = Field(min_length=1)
    dataset_manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    dataset_version: str = Field(min_length=1)
    feature_schema_version: str = Field(min_length=1)
    label_rule: str = Field(min_length=1)
    label_horizon_calendar_days: int = Field(ge=1)
    embargo_calendar_days: int = Field(ge=1)
    gold_snapshot: GoldSnapshotReference
    monitoring_report_path: str = Field(min_length=1)
    monitoring_report_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    monitoring_report_id: str = Field(min_length=1)
    monitoring_decision_id: str = Field(min_length=1)
    config_dir: str = Field(min_length=1)
    config_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    environment_lock_path: str = Field(min_length=1)
    environment_lock_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    code_commit: str = Field(pattern=r"^[a-f0-9]{40}$")
    seed: int
    gold_to_tensor_lineage_verified: bool

    @model_validator(mode="after")
    def validate_causal_frame(self) -> "ChallengerRunInputs":
        if self.embargo_calendar_days < self.label_horizon_calendar_days:
            raise ValueError("embargo must cover the complete label horizon")
        if self.gold_snapshot.dataset_version != self.dataset_version:
            raise ValueError("gold and graph dataset versions must match")
        if (
            self.gold_snapshot.completeness.label_horizon_calendar_days
            != self.label_horizon_calendar_days
        ):
            raise ValueError("gold and training label horizons must match")
        return self


class ChallengerRunRequest(ContractModel):
    schema_version: Literal[1] = 1
    run_id: str = Field(min_length=1)
    launch_approval: ChallengerLaunchApproval
    inputs: ChallengerRunInputs
    candidate_output_dir: str = Field(min_length=1)
    expected_champion_bundle_sha256: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )

    @model_validator(mode="after")
    def validate_approval_binding(self) -> "ChallengerRunRequest":
        approval = self.launch_approval
        inputs = self.inputs
        bindings = {
            "monitoring_report_id": (
                approval.monitoring_report_id,
                inputs.monitoring_report_id,
            ),
            "monitoring_decision_id": (
                approval.monitoring_decision_id,
                inputs.monitoring_decision_id,
            ),
            "monitoring_report_sha256": (
                approval.monitoring_report_sha256,
                inputs.monitoring_report_sha256,
            ),
            "training_dataset_sha256": (
                approval.training_dataset_sha256,
                inputs.graph_dataset_sha256,
            ),
            "dataset_manifest_sha256": (
                approval.dataset_manifest_sha256,
                inputs.dataset_manifest_sha256,
            ),
            "gold_snapshot_id": (
                approval.gold_snapshot_id,
                inputs.gold_snapshot.snapshot_id,
            ),
            "gold_manifest_sha256": (
                approval.gold_manifest_sha256,
                inputs.gold_snapshot.manifest_sha256,
            ),
            "config_sha256": (approval.config_sha256, inputs.config_sha256),
            "expected_champion_bundle_sha256": (
                approval.expected_champion_bundle_sha256,
                self.expected_champion_bundle_sha256,
            ),
        }
        mismatched = [name for name, (approved, actual) in bindings.items() if approved != actual]
        if mismatched:
            raise ValueError(f"challenger launch approval bindings differ: {sorted(mismatched)}")
        return self


class ChallengerEvaluationReport(ContractModel):
    schema_version: Literal[1, 2] = 2
    evaluation_id: str = Field(min_length=1)
    subject: Literal["candidate", "champion"]
    generated_at_utc: AwareDatetime
    bundle: ModelBundleReference
    graph_dataset_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    dataset_version: str = Field(min_length=1)
    test_window: TimeWindow
    test_snapshot_count: int = Field(ge=1)
    test_node_observations: int = Field(ge=1)
    label_horizon_calendar_days: int = Field(ge=1)
    embargo_calendar_days: int = Field(ge=1)
    split_validation_passed: bool
    evaluation_slice_sha256: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )
    training_seed: int | None = None
    metrics: dict[str, float] = Field(min_length=1)
    baseline_metrics: dict[str, float] = Field(default_factory=dict)
    segment_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    research_metrics: dict[str, float] = Field(default_factory=dict)
    operational_metrics: dict[str, float] = Field(default_factory=dict)
    validation_messages: list[str]
    limitations: list[str] = Field(default_factory=list)

    @field_validator("metrics", "baseline_metrics", "research_metrics", "operational_metrics")
    @classmethod
    def validate_finite_metrics(cls, value: dict[str, float]) -> dict[str, float]:
        invalid = [name for name, metric in value.items() if not math.isfinite(metric)]
        if invalid:
            raise ValueError(f"evaluation metrics are non-finite: {sorted(invalid)}")
        return value

    @field_validator("segment_metrics")
    @classmethod
    def validate_finite_segment_metrics(
        cls, value: dict[str, dict[str, float]]
    ) -> dict[str, dict[str, float]]:
        invalid = [
            f"{segment}.{name}"
            for segment, metrics in value.items()
            for name, metric in metrics.items()
            if not math.isfinite(metric)
        ]
        if invalid:
            raise ValueError(f"segment evaluation metrics are non-finite: {sorted(invalid)}")
        return value

    @model_validator(mode="after")
    def validate_embargo(self) -> "ChallengerEvaluationReport":
        if self.embargo_calendar_days < self.label_horizon_calendar_days:
            raise ValueError("evaluation embargo must cover the complete label horizon")
        return self


class ChallengerRunReport(ContractModel):
    schema_version: Literal[1] = 1
    run_id: str = Field(min_length=1)
    launch_decision_id: str = Field(min_length=1)
    completed_at_utc: AwareDatetime
    status: Literal["completed"] = "completed"
    request_path: str = Field(min_length=1)
    request_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    candidate_bundle: ModelBundleReference
    candidate_evaluation: ChallengerEvaluationReport
    candidate_evaluation_path: str = Field(min_length=1)
    candidate_evaluation_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    champion_evaluation: ChallengerEvaluationReport | None = None
    champion_evaluation_path: str | None = None
    champion_evaluation_sha256: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )
    gold_to_tensor_lineage_verified: bool
    publication_performed: Literal[False] = False
    promotion_ready: Literal[False] = False
    owner_promotion_approval_required: Literal[True] = True
    limitations: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_champion_evaluation_reference(self) -> "ChallengerRunReport":
        fields = (
            self.champion_evaluation,
            self.champion_evaluation_path,
            self.champion_evaluation_sha256,
        )
        if any(value is None for value in fields) and any(value is not None for value in fields):
            raise ValueError("champion evaluation, path, and digest must be supplied together")
        return self


class PromotionGateDefinition(ContractModel):
    gate_id: str = Field(min_length=1)
    metric_name: str = Field(min_length=1)
    comparison: GateComparison
    direction: Literal["higher_is_better", "lower_is_better"]
    minimum_delta: float = Field(default=0.0, ge=0.0)
    maximum_regression: float = Field(default=0.0, ge=0.0)
    absolute_threshold: float | None = None
    required: bool = True
    segment: str = "all"

    @field_validator("absolute_threshold")
    @classmethod
    def validate_absolute_threshold(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("absolute gate thresholds must be finite")
        return value

    @model_validator(mode="after")
    def validate_comparison_parameters(self) -> "PromotionGateDefinition":
        uses_absolute = self.comparison in {
            GateComparison.MINIMUM_ABSOLUTE,
            GateComparison.MAXIMUM_ABSOLUTE,
        }
        if uses_absolute and self.absolute_threshold is None:
            raise ValueError("absolute comparisons require absolute_threshold")
        if not uses_absolute and self.absolute_threshold is not None:
            raise ValueError("relative comparisons cannot define absolute_threshold")
        return self


class PromotionGatePolicy(ContractModel):
    schema_version: Literal[1] = 1
    policy_version: str = Field(min_length=1)
    status: GatePolicyStatus = GatePolicyStatus.FIXTURE_ONLY
    minimum_test_snapshots: int = Field(default=2, ge=1)
    minimum_test_node_observations: int = Field(default=2, ge=1)
    minimum_seed_count: int = Field(default=1, ge=1)
    require_identical_evaluation_slice: bool = True
    gates: list[PromotionGateDefinition] = Field(min_length=1)

    @field_validator("gates")
    @classmethod
    def validate_unique_gate_ids(
        cls, value: list[PromotionGateDefinition]
    ) -> list[PromotionGateDefinition]:
        gate_ids = [gate.gate_id for gate in value]
        if len(gate_ids) != len(set(gate_ids)):
            raise ValueError("promotion gate IDs must be unique")
        return value


class MetricGate(ContractModel):
    schema_version: Literal[1] = 1
    gate_id: str = Field(min_length=1)
    metric_name: str = Field(min_length=1)
    comparison: GateComparison = GateComparison.NON_INFERIORITY
    direction: Literal["higher_is_better", "lower_is_better"]
    champion_value: float | None = None
    candidate_value: float | None = None
    observed_delta: float | None = None
    minimum_delta: float = 0.0
    maximum_regression: float = 0.0
    absolute_threshold: float | None = None
    required: bool = True
    segment: str = "all"
    outcome: GateOutcome
    reason: str = Field(min_length=1)

    @field_validator(
        "champion_value",
        "candidate_value",
        "observed_delta",
        "minimum_delta",
        "maximum_regression",
        "absolute_threshold",
    )
    @classmethod
    def require_finite_gate_value(cls, value: float | None) -> float | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("gate values must be finite")
        return value


class PromotionReport(ContractModel):
    schema_version: Literal[1, 2] = 2
    report_id: str = Field(min_length=1)
    challenger_run_id: str | None = None
    challenger_report_path: str | None = None
    challenger_report_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    candidate_bundle_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    current_champion_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    candidate_evaluation_id: str | None = None
    candidate_evaluation_sha256: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )
    champion_evaluation_id: str | None = None
    champion_evaluation_sha256: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )
    evaluation_slice_sha256: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )
    gate_code_commit: str | None = Field(default=None, pattern=r"^[a-f0-9]{40}$")
    gate_environment_lock_sha256: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )
    gate_policy: PromotionGatePolicy | None = None
    candidate_model_version: str | None = None
    target_alias: ModelAlias = ModelAlias.CHALLENGER
    gates: list[MetricGate]
    automated_outcome: GateOutcome
    owner_review_ready: bool = False
    owner_approval_required: Literal[True] = True
    owner_decision_id: str | None = None
    publication_performed: Literal[False] = False
    limitations: list[str] = Field(default_factory=list)
    generated_at_utc: AwareDatetime

    @model_validator(mode="after")
    def validate_automated_outcome(self) -> "PromotionReport":
        if self.gate_policy is None:
            return self
        results = {gate.gate_id: gate for gate in self.gates}
        missing = [
            definition.gate_id
            for definition in self.gate_policy.gates
            if definition.gate_id not in results
        ]
        if missing:
            raise ValueError(f"promotion report is missing policy gates: {sorted(missing)}")
        for definition in self.gate_policy.gates:
            result = results[definition.gate_id]
            binding = (
                result.metric_name == definition.metric_name
                and result.comparison is definition.comparison
                and result.direction == definition.direction
                and result.minimum_delta == definition.minimum_delta
                and result.maximum_regression == definition.maximum_regression
                and result.absolute_threshold == definition.absolute_threshold
                and result.required == definition.required
                and result.segment == definition.segment
            )
            if not binding:
                raise ValueError(
                    f"gate result differs from policy definition: {definition.gate_id}"
                )
        required = [gate for gate in self.gates if gate.required]
        if any(gate.outcome is GateOutcome.FAIL for gate in required):
            expected = GateOutcome.FAIL
        elif (
            any(gate.outcome is GateOutcome.INCONCLUSIVE for gate in required)
            or self.gate_policy.status is GatePolicyStatus.FIXTURE_ONLY
        ):
            expected = GateOutcome.INCONCLUSIVE
        else:
            expected = GateOutcome.PASS
        if self.automated_outcome is not expected:
            raise ValueError("automated outcome does not match required gate outcomes")
        if self.owner_review_ready != (expected is GateOutcome.PASS):
            raise ValueError("owner_review_ready must match a complete automated pass")
        return self


class OwnerPromotionApproval(ContractModel):
    schema_version: Literal[2] = 2
    decision_id: str = Field(min_length=1)
    approved_by: Literal["project-owner"]
    approved_at_utc: AwareDatetime
    owner_approved: Literal[True]
    candidate_dir: str = Field(min_length=1)
    candidate_bundle_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    promotion_report_path: str = Field(min_length=1)
    promotion_report_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    promotion_report_id: str = Field(min_length=1)
    expected_current_bundle_sha256: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )
    registered_model_name: str = Field(min_length=1)
    candidate_model_version: str = Field(min_length=1)
    expected_current_model_version: str | None = None

    @model_validator(mode="after")
    def validate_expected_current_binding(self) -> "OwnerPromotionApproval":
        if (self.expected_current_bundle_sha256 is None) != (
            self.expected_current_model_version is None
        ):
            raise ValueError("expected current bundle and model version must be supplied together")
        return self


class RollbackApproval(ContractModel):
    schema_version: Literal[1] = 1
    decision_id: str = Field(min_length=1)
    approved_by: Literal["project-owner"]
    approved_at_utc: AwareDatetime
    owner_approved: Literal[True]
    expected_current_bundle_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    target_rollback_bundle_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    registered_model_name: str | None = None
    expected_current_model_version: str | None = None
    target_rollback_model_version: str | None = None
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_registry_binding(self) -> "RollbackApproval":
        values = (
            self.registered_model_name,
            self.expected_current_model_version,
            self.target_rollback_model_version,
        )
        if any(value is None for value in values) and any(value is not None for value in values):
            raise ValueError("rollback registry fields must be supplied together")
        return self
