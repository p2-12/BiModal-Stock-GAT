from __future__ import annotations

import hashlib
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from marketreason.contracts.data import GoldSnapshotReference
from marketreason.contracts.retraining import (
    AlertSeverity,
    DriftAlert,
    EligibilityRule,
    MetricDirection,
    MetricLayer,
    MetricStatus,
    MonitoringPolicy,
    MonitoringReport,
    MonitorMetric,
    RetrainDecision,
    RetrainState,
    TimeWindow,
)
from marketreason.data.features import PRICE_FEATURE_NAMES
from marketreason.retraining.predictions import LoadedOutcomeBatch, LoadedPredictionBatch


class GraphArrayView(Protocol):
    price: np.ndarray
    dates: list[str]
    tickers: list[str]


class MonitoringError(RuntimeError):
    """Raised when a monitoring report cannot be generated or persisted safely."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _aware_date(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _ks_statistic(reference: np.ndarray, current: np.ndarray) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = np.sort(reference[np.isfinite(reference)])
    current = np.sort(current[np.isfinite(current)])
    if reference.size == 0 or current.size == 0:
        return 1.0
    values = np.concatenate((reference, current))
    ref_cdf = np.searchsorted(reference, values, side="right") / reference.size
    cur_cdf = np.searchsorted(current, values, side="right") / current.size
    return float(np.max(np.abs(ref_cdf - cur_cdf)))


def _status(
    value: float,
    warning: float,
    failure: float,
    direction: MetricDirection,
) -> MetricStatus:
    if direction is MetricDirection.HIGHER_IS_WORSE:
        if value >= failure:
            return MetricStatus.FAIL
        if value >= warning:
            return MetricStatus.WARNING
    else:
        if value <= failure:
            return MetricStatus.FAIL
        if value <= warning:
            return MetricStatus.WARNING
    return MetricStatus.PASS


def _price_mask(arrays: GraphArrayView) -> np.ndarray:
    value = getattr(arrays, "price_mask", None)
    if value is None:
        return np.ones_like(arrays.price, dtype=bool)
    return np.asarray(value, dtype=bool)


def _node_mask(arrays: GraphArrayView) -> np.ndarray:
    value = getattr(arrays, "node_mask", None)
    if value is None:
        return np.ones(arrays.price.shape[:2], dtype=bool)
    return np.asarray(value, dtype=bool)


def _edge_set(
    arrays: GraphArrayView, indices: range, topk: int, corr_window: int
) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    price_mask = _price_mask(arrays)
    node_mask = _node_mask(arrays)
    for index in indices:
        price = arrays.price[index]
        window = min(corr_window, price.shape[1])
        valid_nodes = node_mask[index] & price_mask[index, :, -window:, 0].all(axis=1)
        node_indices = np.flatnonzero(valid_nodes)
        if len(node_indices) < 2:
            continue
        returns = np.asarray(price[node_indices, -window:, 0], dtype=float)
        correlation = np.corrcoef(returns)
        correlation = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)
        for source in range(correlation.shape[0]):
            order = np.argsort(-np.abs(correlation[source]))
            for target_value in [value for value in order if value != source][:topk]:
                source_node = int(node_indices[source])
                target_node = int(node_indices[int(target_value)])
                edges.add((source_node, target_node))
                edges.add((target_node, source_node))
            source_node = int(node_indices[source])
            edges.add((source_node, source_node))
    return edges


def _graph_turnover(reference: set[tuple[int, int]], current: set[tuple[int, int]]) -> float:
    union = reference | current
    if not union:
        return 0.0
    return float(1.0 - len(reference & current) / len(union))


def _window(
    dates: list[str],
    indices: range,
    ticker_count: int,
    node_mask: np.ndarray | None = None,
) -> TimeWindow:
    sample_count = (
        int(node_mask[indices.start : indices.stop].sum())
        if node_mask is not None
        else len(indices) * ticker_count
    )
    return TimeWindow(
        start_at_utc=_aware_date(dates[indices.start]),
        end_at_utc=_aware_date(dates[indices.stop - 1]),
        sample_count=sample_count,
    )


def _metric_id(report_seed: str, name: str) -> str:
    return hashlib.sha256(f"{report_seed}:{name}".encode()).hexdigest()[:24]


def _previous_alerts(report: MonitoringReport | None) -> dict[str, DriftAlert]:
    if report is None:
        return {}
    return {alert.metric_name: alert for alert in report.alerts}


def _monitor_metric(
    *,
    report_seed: str,
    name: str,
    layer: MetricLayer,
    entity_scope: str,
    reference_window: TimeWindow,
    current_window: TimeWindow,
    value: float,
    warning: float,
    failure: float,
    direction: MetricDirection,
    dataset_version: str,
    computed_at: datetime,
    reason: str,
    model_version: str | None,
    sufficient: bool = True,
) -> MonitorMetric:
    return MonitorMetric(
        metric_id=_metric_id(report_seed, name),
        name=name,
        layer=layer,
        entity_scope=entity_scope,
        reference_window=reference_window,
        current_window=current_window,
        value=value,
        warning_threshold=warning,
        failure_threshold=failure,
        direction=direction,
        status=(
            _status(value, warning, failure, direction)
            if sufficient
            else MetricStatus.INSUFFICIENT_DATA
        ),
        reasons=[reason],
        dataset_version=dataset_version,
        model_version=model_version,
        computed_at_utc=computed_at,
    )


def _prediction_rows_for_window(
    batch: LoadedPredictionBatch,
    window: TimeWindow,
):
    start = window.start_at_utc.date()
    end = window.end_at_utc.date()
    return [record for record in batch.records if start <= record.snapshot_session <= end]


def _outcome_rows_for_window(batch: LoadedOutcomeBatch, window: TimeWindow):
    start = window.start_at_utc.date()
    end = window.end_at_utc.date()
    return [record for record in batch.records if start <= record.snapshot_session <= end]


def _expected_calibration_error(confidence: np.ndarray, correct: np.ndarray) -> float:
    if confidence.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, 6)
    error = 0.0
    for index in range(len(edges) - 1):
        lower = edges[index]
        upper = edges[index + 1]
        mask = (confidence >= lower) & (
            confidence <= upper if index == len(edges) - 2 else confidence < upper
        )
        if not np.any(mask):
            continue
        error += float(mask.mean()) * abs(
            float(confidence[mask].mean()) - float(correct[mask].mean())
        )
    return error


def _prediction_monitor_metrics(
    *,
    report_seed: str,
    prediction_batch: LoadedPredictionBatch,
    outcome_batch: LoadedOutcomeBatch | None,
    reference_window: TimeWindow,
    current_window: TimeWindow,
    policy: MonitoringPolicy,
    dataset_version: str,
    computed_at: datetime,
) -> list[MonitorMetric]:
    reference = _prediction_rows_for_window(prediction_batch, reference_window)
    current = _prediction_rows_for_window(prediction_batch, current_window)
    model_version = prediction_batch.reference.model_version
    enough_predictions = bool(reference) and bool(current)
    reference_confidence = np.asarray([record.confidence for record in reference], dtype=float)
    current_confidence = np.asarray([record.confidence for record in current], dtype=float)
    confidence_ks = (
        _ks_statistic(reference_confidence, current_confidence) if enough_predictions else 0.0
    )
    current_count = len(current)
    coverage = (
        sum(not record.abstained for record in current) / current_count if current_count else 0.0
    )
    success_ratio = (
        sum(record.operation_succeeded for record in current) / current_count
        if current_count
        else 0.0
    )
    bundle_ratio = (
        sum(record.bundle_verified for record in current) / current_count if current_count else 0.0
    )
    successful_latencies = [record.latency_ms for record in current if record.operation_succeeded]
    latency_p95 = float(np.quantile(successful_latencies, 0.95)) if successful_latencies else 0.0
    metrics = [
        _monitor_metric(
            report_seed=report_seed,
            name="prediction.ks.confidence",
            layer=MetricLayer.PREDICTION_DRIFT,
            entity_scope="champion_confidence",
            reference_window=reference_window,
            current_window=current_window,
            value=confidence_ks,
            warning=policy.prediction_ks_warning,
            failure=policy.prediction_ks_failure,
            direction=MetricDirection.HIGHER_IS_WORSE,
            dataset_version=dataset_version,
            computed_at=computed_at,
            reason=f"reference rows={len(reference)}, current rows={current_count}",
            model_version=model_version,
            sufficient=enough_predictions,
        ),
        _monitor_metric(
            report_seed=report_seed,
            name="prediction.coverage_ratio",
            layer=MetricLayer.PREDICTION_DRIFT,
            entity_scope="non_abstained_predictions",
            reference_window=reference_window,
            current_window=current_window,
            value=coverage,
            warning=policy.coverage_warning,
            failure=policy.coverage_failure,
            direction=MetricDirection.LOWER_IS_WORSE,
            dataset_version=dataset_version,
            computed_at=computed_at,
            reason=f"current prediction rows={current_count}",
            model_version=model_version,
            sufficient=current_count > 0,
        ),
        _monitor_metric(
            report_seed=report_seed,
            name="operations.success_ratio",
            layer=MetricLayer.OPERATIONS,
            entity_scope="champion_batch_inference",
            reference_window=reference_window,
            current_window=current_window,
            value=success_ratio,
            warning=policy.operation_success_warning,
            failure=policy.operation_success_failure,
            direction=MetricDirection.LOWER_IS_WORSE,
            dataset_version=dataset_version,
            computed_at=computed_at,
            reason=f"current prediction rows={current_count}",
            model_version=model_version,
            sufficient=current_count > 0,
        ),
        _monitor_metric(
            report_seed=report_seed,
            name="operations.bundle_verified_ratio",
            layer=MetricLayer.OPERATIONS,
            entity_scope="champion_bundle",
            reference_window=reference_window,
            current_window=current_window,
            value=bundle_ratio,
            warning=policy.bundle_verified_warning,
            failure=policy.bundle_verified_failure,
            direction=MetricDirection.LOWER_IS_WORSE,
            dataset_version=dataset_version,
            computed_at=computed_at,
            reason=f"current prediction rows={current_count}",
            model_version=model_version,
            sufficient=current_count > 0,
        ),
        _monitor_metric(
            report_seed=report_seed,
            name="operations.latency_p95_ms",
            layer=MetricLayer.OPERATIONS,
            entity_scope="successful_champion_predictions",
            reference_window=reference_window,
            current_window=current_window,
            value=latency_p95,
            warning=policy.latency_p95_warning_ms,
            failure=policy.latency_p95_failure_ms,
            direction=MetricDirection.HIGHER_IS_WORSE,
            dataset_version=dataset_version,
            computed_at=computed_at,
            reason=f"successful current rows={len(successful_latencies)}",
            model_version=model_version,
            sufficient=bool(successful_latencies),
        ),
    ]
    if outcome_batch is None:
        return metrics

    outcomes = _outcome_rows_for_window(outcome_batch, current_window)
    covered = [record for record in outcomes if not record.abstained]
    enough_outcomes = len(covered) >= policy.minimum_segment_outcomes
    accuracy = (
        sum(record.direction_correct for record in covered) / len(covered) if covered else 0.0
    )
    mae = float(np.mean([record.absolute_error for record in covered])) if covered else 0.0
    confidence = np.asarray([record.confidence for record in covered], dtype=float)
    correct = np.asarray([record.direction_correct for record in covered], dtype=float)
    calibration_error = _expected_calibration_error(confidence, correct)
    metrics.extend(
        [
            _monitor_metric(
                report_seed=report_seed,
                name="performance.direction_accuracy",
                layer=MetricLayer.REALIZED_PERFORMANCE,
                entity_scope="matured_non_abstained_predictions",
                reference_window=reference_window,
                current_window=current_window,
                value=accuracy,
                warning=policy.direction_accuracy_warning,
                failure=policy.direction_accuracy_failure,
                direction=MetricDirection.LOWER_IS_WORSE,
                dataset_version=dataset_version,
                computed_at=computed_at,
                reason=f"matured covered rows={len(covered)}",
                model_version=model_version,
                sufficient=enough_outcomes,
            ),
            _monitor_metric(
                report_seed=report_seed,
                name="performance.return_mae",
                layer=MetricLayer.REALIZED_PERFORMANCE,
                entity_scope="matured_non_abstained_predictions",
                reference_window=reference_window,
                current_window=current_window,
                value=mae,
                warning=policy.return_mae_warning,
                failure=policy.return_mae_failure,
                direction=MetricDirection.HIGHER_IS_WORSE,
                dataset_version=dataset_version,
                computed_at=computed_at,
                reason=f"matured covered rows={len(covered)}",
                model_version=model_version,
                sufficient=enough_outcomes,
            ),
            _monitor_metric(
                report_seed=report_seed,
                name="performance.calibration_error",
                layer=MetricLayer.REALIZED_PERFORMANCE,
                entity_scope="five_equal_width_confidence_bins",
                reference_window=reference_window,
                current_window=current_window,
                value=calibration_error,
                warning=policy.calibration_error_warning,
                failure=policy.calibration_error_failure,
                direction=MetricDirection.HIGHER_IS_WORSE,
                dataset_version=dataset_version,
                computed_at=computed_at,
                reason=f"matured covered rows={len(covered)}",
                model_version=model_version,
                sufficient=enough_outcomes,
            ),
        ]
    )
    segment_fields = ("sector", "liquidity_bucket", "regime", "listing_status")
    for field in segment_fields:
        values = sorted({str(getattr(record.segments, field)) for record in covered})
        for value in values:
            segment = [
                record for record in covered if str(getattr(record.segments, field)) == value
            ]
            segment_accuracy = sum(record.direction_correct for record in segment) / len(segment)
            safe_value = value.lower().replace(" ", "_").replace("/", "_")
            metrics.append(
                _monitor_metric(
                    report_seed=report_seed,
                    name=f"performance.segment_accuracy.{field}.{safe_value}",
                    layer=MetricLayer.REALIZED_PERFORMANCE,
                    entity_scope=f"{field}={value}",
                    reference_window=reference_window,
                    current_window=current_window,
                    value=segment_accuracy,
                    warning=policy.direction_accuracy_warning,
                    failure=policy.direction_accuracy_failure,
                    direction=MetricDirection.LOWER_IS_WORSE,
                    dataset_version=dataset_version,
                    computed_at=computed_at,
                    reason=f"segment matured covered rows={len(segment)}",
                    model_version=model_version,
                    sufficient=len(segment) >= policy.minimum_segment_outcomes,
                )
            )
    return metrics


def generate_monitoring_report(
    arrays: GraphArrayView,
    *,
    dataset_path: str | Path,
    dataset_sha256: str,
    dataset_version: str,
    policy: MonitoringPolicy | None = None,
    previous_report: MonitoringReport | None = None,
    gold_snapshot: GoldSnapshotReference | None = None,
    prediction_batch: LoadedPredictionBatch | None = None,
    outcome_batch: LoadedOutcomeBatch | None = None,
    topk: int = 6,
    corr_window: int = 60,
) -> MonitoringReport:
    policy = policy or MonitoringPolicy()
    required_snapshots = policy.reference_size + policy.current_size
    if len(arrays.dates) < required_snapshots:
        raise MonitoringError(
            f"monitoring requires {required_snapshots} snapshots, found {len(arrays.dates)}"
        )
    if arrays.price.shape[-1] != len(PRICE_FEATURE_NAMES):
        raise MonitoringError(
            f"feature dimension {arrays.price.shape[-1]} does not match "
            f"{len(PRICE_FEATURE_NAMES)} names"
        )

    current_stop = len(arrays.dates)
    current_start = current_stop - policy.current_size
    reference_start = current_start - policy.reference_size
    reference_indices = range(reference_start, current_start)
    current_indices = range(current_start, current_stop)
    node_mask = _node_mask(arrays)
    reference_window = _window(
        arrays.dates,
        reference_indices,
        len(arrays.tickers),
        node_mask,
    )
    current_window = _window(
        arrays.dates,
        current_indices,
        len(arrays.tickers),
        node_mask,
    )
    computed_at = current_window.end_at_utc
    report_seed = ":".join(
        [
            dataset_sha256,
            dataset_version,
            policy.policy_version,
            current_window.end_at_utc.isoformat(),
            gold_snapshot.manifest_sha256 if gold_snapshot is not None else "legacy-unverified",
            (
                prediction_batch.reference.manifest_sha256
                if prediction_batch is not None
                else "no-predictions"
            ),
            (
                outcome_batch.reference.manifest_sha256
                if outcome_batch is not None
                else "no-outcomes"
            ),
        ]
    )
    report_id = hashlib.sha256(report_seed.encode()).hexdigest()[:24]

    reference_latest = arrays.price[reference_indices.start : reference_indices.stop, :, -1, :]
    current_latest = arrays.price[current_indices.start : current_indices.stop, :, -1, :]
    price_mask = _price_mask(arrays)
    reference_latest_mask = price_mask[reference_indices.start : reference_indices.stop, :, -1, :]
    current_latest_mask = price_mask[current_indices.start : current_indices.stop, :, -1, :]
    metrics: list[MonitorMetric] = []

    declared_current = current_latest[current_latest_mask]
    finite_ratio = float(np.isfinite(declared_current).mean()) if declared_current.size else 0.0
    metrics.append(
        MonitorMetric(
            metric_id=_metric_id(report_seed, "data.finite_ratio"),
            name="data.finite_ratio",
            layer=MetricLayer.DATA_HEALTH,
            entity_scope="all_features",
            reference_window=reference_window,
            current_window=current_window,
            value=finite_ratio,
            warning_threshold=policy.finite_ratio_warning,
            failure_threshold=policy.finite_ratio_failure,
            direction=MetricDirection.LOWER_IS_WORSE,
            status=_status(
                finite_ratio,
                policy.finite_ratio_warning,
                policy.finite_ratio_failure,
                MetricDirection.LOWER_IS_WORSE,
            ),
            reasons=["finite values across current snapshot/node/feature observations"],
            dataset_version=dataset_version,
            computed_at_utc=computed_at,
        )
    )
    if prediction_batch is not None:
        metrics.extend(
            _prediction_monitor_metrics(
                report_seed=report_seed,
                prediction_batch=prediction_batch,
                outcome_batch=outcome_batch,
                reference_window=reference_window,
                current_window=current_window,
                policy=policy,
                dataset_version=dataset_version,
                computed_at=computed_at,
            )
        )

    for feature_index, feature_name in enumerate(PRICE_FEATURE_NAMES):
        value = _ks_statistic(
            np.where(
                reference_latest_mask[..., feature_index],
                reference_latest[..., feature_index],
                np.nan,
            ),
            np.where(
                current_latest_mask[..., feature_index],
                current_latest[..., feature_index],
                np.nan,
            ),
        )
        metric_name = f"feature.ks.{feature_name}"
        metrics.append(
            MonitorMetric(
                metric_id=_metric_id(report_seed, metric_name),
                name=metric_name,
                layer=MetricLayer.FEATURE_DRIFT,
                entity_scope=feature_name,
                reference_window=reference_window,
                current_window=current_window,
                value=value,
                warning_threshold=policy.feature_ks_warning,
                failure_threshold=policy.feature_ks_failure,
                direction=MetricDirection.HIGHER_IS_WORSE,
                status=_status(
                    value,
                    policy.feature_ks_warning,
                    policy.feature_ks_failure,
                    MetricDirection.HIGHER_IS_WORSE,
                ),
                reasons=["two-sample empirical Kolmogorov-Smirnov distance"],
                dataset_version=dataset_version,
                computed_at_utc=computed_at,
            )
        )

    reference_edges = _edge_set(arrays, reference_indices, topk, corr_window)
    current_edges = _edge_set(arrays, current_indices, topk, corr_window)
    graph_turnover = _graph_turnover(reference_edges, current_edges)
    metrics.append(
        MonitorMetric(
            metric_id=_metric_id(report_seed, "graph.edge_turnover"),
            name="graph.edge_turnover",
            layer=MetricLayer.GRAPH_DRIFT,
            entity_scope="union_of_window_edges",
            reference_window=reference_window,
            current_window=current_window,
            value=graph_turnover,
            warning_threshold=policy.graph_turnover_warning,
            failure_threshold=policy.graph_turnover_failure,
            direction=MetricDirection.HIGHER_IS_WORSE,
            status=_status(
                graph_turnover,
                policy.graph_turnover_warning,
                policy.graph_turnover_failure,
                MetricDirection.HIGHER_IS_WORSE,
            ),
            reasons=["one minus Jaccard similarity of reference/current edge sets"],
            dataset_version=dataset_version,
            computed_at_utc=computed_at,
        )
    )

    prior_alerts = _previous_alerts(previous_report)
    alerts: list[DriftAlert] = []
    for metric in metrics:
        if metric.status not in {MetricStatus.WARNING, MetricStatus.FAIL}:
            continue
        previous = prior_alerts.get(metric.name)
        persistence = (previous.persistence_count + 1) if previous is not None else 1
        alerts.append(
            DriftAlert(
                alert_id=hashlib.sha256(f"{metric.metric_id}:{persistence}".encode()).hexdigest()[
                    :24
                ],
                metric_id=metric.metric_id,
                metric_name=metric.name,
                status=metric.status,
                severity=(
                    AlertSeverity.CRITICAL
                    if metric.status is MetricStatus.FAIL
                    else AlertSeverity.WARNING
                ),
                persistence_count=persistence,
                first_observed_at_utc=(
                    previous.first_observed_at_utc if previous is not None else computed_at
                ),
                last_observed_at_utc=computed_at,
                message=f"{metric.name} is {metric.status.value} under {policy.policy_version}",
            )
        )

    finite_data_ok = metrics[0].status is not MetricStatus.FAIL
    data_integrity_ok = finite_data_ok
    lineage_verified = False
    prediction_lineage_verified = False
    lineage_reason = "canonical gold snapshot was not supplied"
    if gold_snapshot is not None:
        complete_through = gold_snapshot.completeness.complete_through_session
        current_end = current_window.end_at_utc.date()
        reference_start = reference_window.start_at_utc.date()
        lineage_verified = (
            gold_snapshot.validation_status == "passed"
            and gold_snapshot.dataset_version == dataset_version
            and gold_snapshot.completeness.start_session <= reference_start
            and complete_through is not None
            and complete_through >= current_end
        )
        lineage_reason = (
            "canonical gold snapshot covers the complete monitoring windows"
            if lineage_verified
            else "canonical gold snapshot is invalid, mismatched, or incomplete for the windows"
        )
        completeness_ratio = (
            gold_snapshot.completeness.observed_rows / gold_snapshot.completeness.expected_rows
        )
        gold_metric = MonitorMetric(
            metric_id=_metric_id(report_seed, "data.gold_completeness_ratio"),
            name="data.gold_completeness_ratio",
            layer=MetricLayer.DATA_HEALTH,
            entity_scope="expected_session_listing_rows",
            reference_window=reference_window,
            current_window=current_window,
            value=completeness_ratio,
            warning_threshold=1.0,
            failure_threshold=0.999999,
            direction=MetricDirection.LOWER_IS_WORSE,
            status=MetricStatus.PASS if lineage_verified else MetricStatus.FAIL,
            reasons=[lineage_reason],
            dataset_version=dataset_version,
            computed_at_utc=computed_at,
        )
        metrics.insert(1, gold_metric)
        if gold_metric.status is MetricStatus.FAIL:
            previous = prior_alerts.get(gold_metric.name)
            persistence = (previous.persistence_count + 1) if previous is not None else 1
            alerts.append(
                DriftAlert(
                    alert_id=hashlib.sha256(
                        f"{gold_metric.metric_id}:{persistence}".encode()
                    ).hexdigest()[:24],
                    metric_id=gold_metric.metric_id,
                    metric_name=gold_metric.name,
                    status=MetricStatus.FAIL,
                    severity=AlertSeverity.CRITICAL,
                    persistence_count=persistence,
                    first_observed_at_utc=(
                        previous.first_observed_at_utc if previous is not None else computed_at
                    ),
                    last_observed_at_utc=computed_at,
                    message=f"{gold_metric.name} failed canonical lineage verification",
                )
            )
        data_integrity_ok = data_integrity_ok and lineage_verified
    if prediction_batch is not None:
        prediction_windows_covered = bool(
            _prediction_rows_for_window(prediction_batch, reference_window)
        ) and bool(_prediction_rows_for_window(prediction_batch, current_window))
        if outcome_batch is None:
            prediction_lineage_verified = (
                gold_snapshot is not None
                and prediction_windows_covered
                and prediction_batch.reference.gold_snapshot_id == gold_snapshot.snapshot_id
                and prediction_batch.reference.gold_manifest_sha256 == gold_snapshot.manifest_sha256
            )
        else:
            prediction_lineage_verified = (
                gold_snapshot is not None
                and prediction_windows_covered
                and outcome_batch.reference.prediction_batch_id
                == prediction_batch.reference.batch_id
                and outcome_batch.reference.outcome_gold_snapshot_id == gold_snapshot.snapshot_id
                and outcome_batch.reference.outcome_gold_manifest_sha256
                == gold_snapshot.manifest_sha256
            )
    elif outcome_batch is not None:
        prediction_lineage_verified = False
    operational_failures = [
        metric
        for metric in metrics
        if metric.name
        in {
            "operations.success_ratio",
            "operations.bundle_verified_ratio",
        }
        and metric.status is MetricStatus.FAIL
    ]
    enough_current = current_window.sample_count >= policy.minimum_current_observations
    persistent_failed_features = [
        alert
        for alert in alerts
        if alert.metric_name.startswith("feature.ks.")
        and alert.status is MetricStatus.FAIL
        and alert.persistence_count >= policy.required_persistence
    ]
    persistent_drift = len(persistent_failed_features) >= policy.minimum_failed_features

    action: Literal["continue_monitoring", "review_challenger_launch", "repair_or_backfill_data"]
    if (
        not finite_data_ok
        or (gold_snapshot is not None and not lineage_verified)
        or (prediction_batch is not None and not prediction_lineage_verified)
        or (outcome_batch is not None and prediction_batch is None)
        or operational_failures
    ):
        new_state = RetrainState.QUARANTINED
        eligible = False
        action = "repair_or_backfill_data"
        reason = "current data failed integrity checks; retraining is prohibited"
    elif gold_snapshot is None:
        new_state = RetrainState.OBSERVE
        eligible = False
        action = "continue_monitoring"
        reason = "legacy graph-only monitoring is unverified and cannot create eligibility"
    elif enough_current and persistent_drift:
        new_state = RetrainState.ELIGIBLE
        eligible = True
        action = "review_challenger_launch"
        reason = "persistent feature drift meets review eligibility; owner launch is required"
    elif alerts:
        new_state = RetrainState.OBSERVE
        eligible = False
        action = "continue_monitoring"
        reason = "drift evidence has not met persistence and sample requirements"
    else:
        new_state = RetrainState.HEALTHY
        eligible = False
        action = "continue_monitoring"
        reason = "all measured bootstrap monitor checks pass"

    prior_state = previous_report.decision.new_state if previous_report else RetrainState.HEALTHY
    decision_key = hashlib.sha256(f"eligibility:{report_seed}".encode()).hexdigest()
    decision = RetrainDecision(
        decision_id=f"RETRAIN-{decision_key[:16]}",
        idempotency_key=decision_key,
        prior_state=prior_state,
        new_state=new_state,
        eligible=eligible,
        owner_action_required=eligible,
        allowed_next_action=action,
        actor="system",
        created_at_utc=computed_at,
        rules=[
            EligibilityRule(
                rule_id="data_integrity",
                passed=data_integrity_ok,
                reason="finite-ratio failure quarantines the batch",
            ),
            EligibilityRule(
                rule_id="canonical_gold_lineage",
                passed=lineage_verified,
                reason=lineage_reason,
            ),
            EligibilityRule(
                rule_id="prediction_lineage",
                passed=(prediction_lineage_verified if prediction_batch is not None else True),
                reason=(
                    "prediction/outcome manifests match the canonical gold snapshot"
                    if prediction_lineage_verified
                    else (
                        "prediction monitoring was not supplied"
                        if prediction_batch is None
                        else "prediction/outcome lineage is missing or mismatched"
                    )
                ),
            ),
            EligibilityRule(
                rule_id="operational_integrity",
                passed=not operational_failures,
                reason=(
                    "champion operations and bundle integrity have no failure metric"
                    if not operational_failures
                    else "champion operations or bundle verification failed"
                ),
            ),
            EligibilityRule(
                rule_id="minimum_current_observations",
                passed=enough_current,
                reason=(
                    f"current observations={current_window.sample_count}, "
                    f"minimum={policy.minimum_current_observations}"
                ),
            ),
            EligibilityRule(
                rule_id="persistent_feature_drift",
                passed=persistent_drift,
                reason=(
                    f"persistent failed features={len(persistent_failed_features)}, "
                    f"minimum={policy.minimum_failed_features}, "
                    f"required persistence={policy.required_persistence}"
                ),
            ),
        ],
        metric_ids=[metric.metric_id for metric in metrics],
        reason=reason,
    )
    return MonitoringReport(
        report_id=report_id,
        generated_at_utc=computed_at,
        dataset_path=str(Path(dataset_path).resolve()),
        dataset_sha256=dataset_sha256,
        dataset_version=dataset_version,
        gold_snapshot=gold_snapshot,
        data_lineage_verified=lineage_verified,
        prediction_batch=(prediction_batch.reference if prediction_batch is not None else None),
        outcome_batch=outcome_batch.reference if outcome_batch is not None else None,
        prediction_lineage_verified=prediction_lineage_verified,
        policy=policy,
        reference_window=reference_window,
        current_window=current_window,
        metrics=metrics,
        alerts=alerts,
        decision=decision,
    )


def load_monitoring_report(path: str | Path) -> MonitoringReport:
    try:
        return MonitoringReport.model_validate_json(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise MonitoringError(f"cannot load monitoring report {path}: {exc}") from exc


def _atomic_write(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as stream:
            temp_name = stream.name
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except OSError as exc:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
        raise MonitoringError(f"cannot persist monitoring report {path}: {exc}") from exc


def persist_monitoring_report(
    report: MonitoringReport, latest_path: str | Path
) -> MonitoringReport:
    latest_path = Path(latest_path)
    history_path = latest_path.parent / "history" / f"{report.report_id}.json"
    if history_path.exists():
        existing = load_monitoring_report(history_path)
        _atomic_write(latest_path, existing.model_dump_json(indent=2) + "\n")
        return existing
    payload = report.model_dump_json(indent=2) + "\n"
    _atomic_write(history_path, payload)
    _atomic_write(latest_path, payload)
    return report
