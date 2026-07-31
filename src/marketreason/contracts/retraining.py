"""Versioned contracts for monitoring, retraining, and model promotion."""

from __future__ import annotations

import math
from enum import Enum
from typing import Literal

from pydantic import AwareDatetime, Field, field_validator, model_validator

from .base import ContractModel
from .data import GoldSnapshotReference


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
    schema_version: Literal[1, 2] = 2
    report_id: str = Field(min_length=1)
    generated_at_utc: AwareDatetime
    dataset_path: str = Field(min_length=1)
    dataset_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    dataset_version: str = Field(min_length=1)
    gold_snapshot: GoldSnapshotReference | None = None
    data_lineage_verified: bool = False
    policy: MonitoringPolicy
    reference_window: TimeWindow
    current_window: TimeWindow
    metrics: list[MonitorMetric]
    alerts: list[DriftAlert]
    decision: RetrainDecision


class MetricGate(ContractModel):
    gate_id: str = Field(min_length=1)
    metric_name: str = Field(min_length=1)
    direction: Literal["higher_is_better", "lower_is_better"]
    champion_value: float
    candidate_value: float
    minimum_delta: float = 0.0
    maximum_regression: float = 0.0
    required: bool = True
    segment: str = "all"
    outcome: GateOutcome
    reason: str = Field(min_length=1)


class PromotionReport(ContractModel):
    schema_version: Literal[1] = 1
    report_id: str = Field(min_length=1)
    candidate_bundle_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    current_champion_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    candidate_model_version: str = Field(min_length=1)
    target_alias: ModelAlias = ModelAlias.CHALLENGER
    gates: list[MetricGate]
    automated_outcome: GateOutcome
    owner_approval_required: bool = True
    owner_decision_id: str | None = None
    generated_at_utc: AwareDatetime
