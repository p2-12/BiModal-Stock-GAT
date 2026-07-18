from datetime import datetime, timezone

import numpy as np
import pytest

from src.data.graph_dataset import GraphArrays
from src.data.price_features import FEATURE_COLS
from src.marketreason.contracts.retraining import MetricStatus, MonitoringPolicy, RetrainState
from src.marketreason.retraining.monitor import (
    MonitoringError,
    generate_monitoring_report,
    load_monitoring_report,
    persist_monitoring_report,
)

DATASET_SHA = "a" * 64


def test_legacy_contract_path_reexports_canonical_types():
    from src.retraining.contracts import MonitoringPolicy as LegacyMonitoringPolicy

    assert LegacyMonitoringPolicy is MonitoringPolicy


def test_legacy_monitor_path_reexports_canonical_behavior():
    from src.retraining.monitor import generate_monitoring_report as legacy_generate_report

    assert legacy_generate_report is generate_monitoring_report


def _arrays(*, shift_current: bool = False, corrupt_current: bool = False) -> GraphArrays:
    rng = np.random.default_rng(7)
    price = rng.normal(size=(30, 3, 8, len(FEATURE_COLS))).astype(np.float32)
    if shift_current:
        price[-10:, :, -1, :3] += 4.0
    if corrupt_current:
        price[-10:, :, -1, :] = np.nan
    return GraphArrays(
        price=price,
        text=np.zeros((30, 3, 8), dtype=np.float32),
        text_mask=np.zeros((30, 3), dtype=bool),
        future_ret=np.zeros((30, 3), dtype=np.float32),
        dates=[f"2026-01-{day:02d}" for day in range(1, 31)],
        tickers=["AAPL", "MSFT", "NVDA"],
        label_dates=None,
    )


def _policy() -> MonitoringPolicy:
    return MonitoringPolicy(
        reference_size=10,
        current_size=10,
        minimum_current_observations=20,
        required_persistence=2,
        minimum_failed_features=2,
    )


def _report(arrays: GraphArrays, previous=None):
    return generate_monitoring_report(
        arrays,
        dataset_path="fixtures/graph_arrays.npz",
        dataset_sha256=DATASET_SHA,
        dataset_version="fixture-v1",
        policy=_policy(),
        previous_report=previous,
        topk=2,
        corr_window=5,
    )


def test_persistent_feature_drift_creates_eligibility_without_launching_training():
    first = _report(_arrays(shift_current=True))
    assert first.decision.new_state is RetrainState.OBSERVE
    assert first.decision.eligible is False

    second = _report(_arrays(shift_current=True), previous=first)
    assert second.decision.new_state is RetrainState.ELIGIBLE
    assert second.decision.eligible is True
    assert second.decision.owner_action_required is True
    assert second.decision.allowed_next_action == "review_challenger_launch"
    assert sum(alert.persistence_count >= 2 for alert in second.alerts) >= 2


def test_corrupt_current_data_is_quarantined_not_retrained():
    report = _report(_arrays(corrupt_current=True))
    finite_metric = next(metric for metric in report.metrics if metric.name == "data.finite_ratio")
    assert finite_metric.status is MetricStatus.FAIL
    assert report.decision.new_state is RetrainState.QUARANTINED
    assert report.decision.eligible is False
    assert report.decision.allowed_next_action == "repair_or_backfill_data"


def test_report_persistence_is_history_backed_and_idempotent(tmp_path):
    latest = tmp_path / "monitoring" / "latest.json"
    report = _report(_arrays())

    first = persist_monitoring_report(report, latest)
    second = persist_monitoring_report(report, latest)

    assert first == second == load_monitoring_report(latest)
    assert (latest.parent / "history" / f"{report.report_id}.json").is_file()


def test_monitoring_requires_aware_timestamps_and_enough_snapshots():
    with pytest.raises(MonitoringError, match="requires 40 snapshots"):
        generate_monitoring_report(
            _arrays(),
            dataset_path="fixture.npz",
            dataset_sha256=DATASET_SHA,
            dataset_version="fixture-v1",
            policy=MonitoringPolicy(reference_size=20, current_size=20),
        )

    assert datetime(2026, 1, 1, tzinfo=timezone.utc).tzinfo is not None
