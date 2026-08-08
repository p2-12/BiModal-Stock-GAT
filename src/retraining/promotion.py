"""Compatibility imports for RT-5 promotion-gate behavior."""

from marketreason.retraining.promotion import (
    PromotionGateError,
    build_promotion_report,
    evaluate_metric_gate,
    load_promotion_gate_policy,
    load_promotion_report,
    persist_promotion_report,
)

__all__ = [
    "PromotionGateError",
    "build_promotion_report",
    "evaluate_metric_gate",
    "load_promotion_gate_policy",
    "load_promotion_report",
    "persist_promotion_report",
]
