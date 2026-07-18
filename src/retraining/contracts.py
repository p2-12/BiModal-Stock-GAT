"""Compatibility imports for the legacy ``src.retraining.contracts`` path.

New code should import these contracts from ``src.marketreason.contracts.retraining``. This module
will remain until all legacy ``src.*`` entrypoints have migrated and downstream callers have had a
deprecation window.
"""

from src.marketreason.contracts.retraining import (
    AlertSeverity,
    ContractModel,
    DriftAlert,
    EligibilityRule,
    GateOutcome,
    MetricDirection,
    MetricGate,
    MetricLayer,
    MetricStatus,
    ModelAlias,
    MonitoringPolicy,
    MonitoringReport,
    MonitorMetric,
    PromotionReport,
    RetrainDecision,
    RetrainState,
    TimeWindow,
)

__all__ = [
    "AlertSeverity",
    "ContractModel",
    "DriftAlert",
    "EligibilityRule",
    "GateOutcome",
    "MetricDirection",
    "MetricGate",
    "MetricLayer",
    "MetricStatus",
    "ModelAlias",
    "MonitorMetric",
    "MonitoringPolicy",
    "MonitoringReport",
    "PromotionReport",
    "RetrainDecision",
    "RetrainState",
    "TimeWindow",
]
