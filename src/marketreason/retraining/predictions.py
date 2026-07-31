"""Immutable champion predictions, delayed labels, and monitoring calibration evidence."""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as parquet
from pydantic import AwareDatetime

from marketreason.contracts.data import GoldSnapshotReference, ObjectDigest
from marketreason.contracts.retraining import (
    ChampionPrediction,
    LabelJoinSummary,
    MaturedPredictionOutcome,
    MetricDirection,
    MonitoringReport,
    OutcomeBatchManifest,
    OutcomeBatchReference,
    PredictionBatchManifest,
    PredictionBatchReference,
    ThresholdCalibrationReport,
    ThresholdRecommendation,
)
from marketreason.data.gold import (
    gold_snapshot_reference,
    load_gold_snapshot_manifest,
    sha256_file,
)
from marketreason.data.sessions import label_session


class PredictionPersistenceError(RuntimeError):
    """Raised when prediction or outcome evidence is invalid or cannot be persisted."""


@dataclass(frozen=True)
class LoadedPredictionBatch:
    reference: PredictionBatchReference
    records: list[ChampionPrediction]


@dataclass(frozen=True)
class LoadedOutcomeBatch:
    reference: OutcomeBatchReference
    records: list[MaturedPredictionOutcome]


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as stream:
            temp_name = stream.name
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except OSError as exc:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
        raise PredictionPersistenceError(f"cannot write monitoring evidence {path}: {exc}") from exc


def _jsonl(records: list[ChampionPrediction] | list[MaturedPredictionOutcome]) -> bytes:
    if not records:
        return b""
    return "\n".join(record.model_dump_json() for record in records).encode("utf-8") + b"\n"


def _manifest_reference(
    manifest_path: Path,
    manifest: PredictionBatchManifest,
) -> PredictionBatchReference:
    return PredictionBatchReference(
        manifest_path=str(manifest_path.resolve()),
        manifest_sha256=sha256_file(manifest_path),
        batch_id=manifest.batch_id,
        row_count=manifest.row_count,
        model_version=manifest.model_version,
        bundle_sha256=manifest.bundle_sha256,
        gold_snapshot_id=manifest.gold_snapshot.snapshot_id,
        gold_manifest_sha256=manifest.gold_snapshot.manifest_sha256,
    )


def persist_prediction_batch(
    predictions: list[ChampionPrediction],
    *,
    gold_snapshot: GoldSnapshotReference,
    output_root: str | Path,
) -> PredictionBatchReference:
    if not predictions:
        raise PredictionPersistenceError("at least one champion prediction is required")
    ordered = sorted(predictions, key=lambda value: value.prediction_id)
    if len({record.prediction_id for record in ordered}) != len(ordered):
        raise PredictionPersistenceError("prediction_id values must be unique")
    session_listing = {(record.snapshot_session, record.listing_id) for record in ordered}
    if len(session_listing) != len(ordered):
        raise PredictionPersistenceError("listing/session predictions must be unique")
    model_versions = {record.model_version for record in ordered}
    bundle_hashes = {record.bundle_sha256 for record in ordered}
    if len(model_versions) != 1 or len(bundle_hashes) != 1:
        raise PredictionPersistenceError("one batch must use one champion model version and bundle")

    complete_through = gold_snapshot.completeness.complete_through_session
    for record in ordered:
        if not (
            gold_snapshot.completeness.start_session
            <= record.snapshot_session
            <= gold_snapshot.completeness.end_session
        ):
            raise PredictionPersistenceError("prediction session is outside the gold snapshot")
        if complete_through is None or record.snapshot_session > complete_through:
            raise PredictionPersistenceError(
                "predictions require a canonically complete observation session"
            )
        if record.predicted_at_utc.date() < record.snapshot_session:
            raise PredictionPersistenceError("prediction cannot predate its observation session")

    digest = hashlib.sha256()
    digest.update(gold_snapshot.manifest_sha256.encode())
    digest.update(next(iter(model_versions)).encode())
    digest.update(next(iter(bundle_hashes)).encode())
    for record in ordered:
        digest.update(record.model_dump_json().encode())
        digest.update(b"\n")
    batch_id = digest.hexdigest()[:24]
    output_dir = Path(output_root) / "monitoring" / "predictions" / f"batch_id={batch_id}"
    prediction_path = output_dir / "predictions.jsonl"
    manifest_path = output_dir / "manifest.json"
    payload = _jsonl(ordered)
    if not prediction_path.exists():
        _atomic_write(prediction_path, payload)
    elif sha256_file(prediction_path) != hashlib.sha256(payload).hexdigest():
        raise PredictionPersistenceError(
            "existing prediction batch content conflicts with batch ID"
        )

    manifest = PredictionBatchManifest(
        batch_id=batch_id,
        generated_at_utc=max(record.predicted_at_utc for record in ordered),
        model_version=next(iter(model_versions)),
        bundle_sha256=next(iter(bundle_hashes)),
        gold_snapshot=gold_snapshot,
        prediction_object=ObjectDigest(
            path=str(prediction_path.resolve()),
            sha256=sha256_file(prediction_path),
            row_count=len(ordered),
        ),
        row_count=len(ordered),
        validation_status="passed",
        validation_messages=[
            "unique prediction IDs and listing/session rows",
            "one verified champion bundle identity",
            "canonically complete observation sessions",
        ],
    )
    manifest_payload = (manifest.model_dump_json(indent=2) + "\n").encode()
    if manifest_path.exists():
        existing = PredictionBatchManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
        if existing != manifest:
            raise PredictionPersistenceError("existing prediction manifest conflicts with batch ID")
    else:
        _atomic_write(manifest_path, manifest_payload)
    return _manifest_reference(manifest_path, manifest)


def load_prediction_batch(path: str | Path) -> LoadedPredictionBatch:
    manifest_path = Path(path)
    try:
        manifest = PredictionBatchManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise PredictionPersistenceError(f"cannot load prediction manifest {path}: {exc}") from exc
    prediction_path = Path(manifest.prediction_object.path)
    if sha256_file(prediction_path) != manifest.prediction_object.sha256:
        raise PredictionPersistenceError("prediction object digest mismatch")
    try:
        records = [
            ChampionPrediction.model_validate_json(line)
            for line in prediction_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, ValueError) as exc:
        raise PredictionPersistenceError(f"cannot load prediction rows: {exc}") from exc
    if len(records) != manifest.row_count:
        raise PredictionPersistenceError("prediction row count does not match its manifest")
    return LoadedPredictionBatch(
        reference=_manifest_reference(manifest_path, manifest),
        records=records,
    )


def _outcome_reference(
    manifest_path: Path,
    manifest: OutcomeBatchManifest,
) -> OutcomeBatchReference:
    return OutcomeBatchReference(
        manifest_path=str(manifest_path.resolve()),
        manifest_sha256=sha256_file(manifest_path),
        batch_id=manifest.batch_id,
        row_count=manifest.outcome_object.row_count or 0,
        prediction_batch_id=manifest.prediction_batch.batch_id,
        outcome_gold_snapshot_id=manifest.outcome_gold_snapshot.snapshot_id,
        outcome_gold_manifest_sha256=manifest.outcome_gold_snapshot.manifest_sha256,
        summary=manifest.summary,
    )


def _gold_frame(manifest_path: str | Path) -> tuple[GoldSnapshotReference, pd.DataFrame]:
    manifest = load_gold_snapshot_manifest(manifest_path)
    parquet_objects = [
        output for output in manifest.output_objects if output.path.endswith(".parquet")
    ]
    if len(parquet_objects) != 1:
        raise PredictionPersistenceError("gold manifest must contain one Parquet observation table")
    frame = parquet.read_table(parquet_objects[0].path).to_pandas()
    frame["session_date"] = pd.to_datetime(frame["session_date"]).dt.date
    return gold_snapshot_reference(manifest_path), frame


def materialize_matured_outcomes(
    prediction_manifest_path: str | Path,
    *,
    outcome_gold_manifest_path: str | Path,
    output_root: str | Path,
) -> OutcomeBatchReference:
    prediction_batch = load_prediction_batch(prediction_manifest_path)
    outcome_gold, frame = _gold_frame(outcome_gold_manifest_path)
    indexed = frame.set_index(["listing_id", "session_date"], drop=False)
    outcomes: list[MaturedPredictionOutcome] = []
    not_yet_mature = 0
    missing_snapshot = 0
    missing_exact_label = 0
    failed_prediction = 0

    for prediction in prediction_batch.records:
        if not prediction.operation_succeeded:
            failed_prediction += 1
            continue
        target_session = label_session(
            prediction.snapshot_session,
            outcome_gold.completeness.label_horizon_calendar_days,
            calendar_name=outcome_gold.completeness.calendar_name,
        ).date()
        if target_session > outcome_gold.completeness.end_session:
            not_yet_mature += 1
            continue
        origin_key = (prediction.listing_id, prediction.snapshot_session)
        if origin_key not in indexed.index:
            missing_snapshot += 1
            continue
        origin = indexed.loc[origin_key]
        if isinstance(origin, pd.DataFrame):
            raise PredictionPersistenceError("duplicate origin rows in gold snapshot")
        if not bool(origin["observed"]) or pd.isna(origin["close"]):
            missing_snapshot += 1
            continue
        label_key = (prediction.listing_id, target_session)
        if label_key not in indexed.index:
            missing_exact_label += 1
            continue
        label = indexed.loc[label_key]
        if isinstance(label, pd.DataFrame):
            raise PredictionPersistenceError("duplicate exact-label rows in gold snapshot")
        if not bool(label["observed"]) or pd.isna(label["close"]):
            missing_exact_label += 1
            continue

        realized_return = math.log(float(label["close"]) / float(origin["close"]))
        if realized_return <= prediction.sell_return_threshold:
            realized_class = "sell"
        elif realized_return >= prediction.buy_return_threshold:
            realized_class = "buy"
        else:
            realized_class = "hold"
        error = realized_return - prediction.predicted_return_30d
        outcomes.append(
            MaturedPredictionOutcome(
                prediction_id=prediction.prediction_id,
                listing_id=prediction.listing_id,
                snapshot_session=prediction.snapshot_session,
                label_session=target_session,
                label_available_at_utc=pd.Timestamp(label["bar_available_at_utc"]).to_pydatetime(),
                realized_return_30d=realized_return,
                realized_class=realized_class,
                direction_correct=realized_class == prediction.predicted_class,
                absolute_error=abs(error),
                squared_error=error**2,
                confidence=prediction.confidence,
                abstained=prediction.abstained,
                segments=prediction.segments,
            )
        )

    outcomes.sort(key=lambda value: value.prediction_id)
    summary = LabelJoinSummary(
        prediction_rows=len(prediction_batch.records),
        joined_rows=len(outcomes),
        not_yet_mature_rows=not_yet_mature,
        missing_snapshot_rows=missing_snapshot,
        missing_exact_label_rows=missing_exact_label,
        failed_prediction_rows=failed_prediction,
    )
    digest = hashlib.sha256()
    digest.update(prediction_batch.reference.manifest_sha256.encode())
    digest.update(outcome_gold.manifest_sha256.encode())
    batch_id = digest.hexdigest()[:24]
    output_dir = Path(output_root) / "monitoring" / "outcomes" / f"batch_id={batch_id}"
    outcome_path = output_dir / "outcomes.jsonl"
    manifest_path = output_dir / "manifest.json"
    payload = _jsonl(outcomes)
    if not outcome_path.exists():
        _atomic_write(outcome_path, payload)
    elif sha256_file(outcome_path) != hashlib.sha256(payload).hexdigest():
        raise PredictionPersistenceError("existing outcome content conflicts with batch ID")

    manifest = OutcomeBatchManifest(
        batch_id=batch_id,
        generated_at_utc=outcome_gold.available_cutoff_utc,
        prediction_batch=prediction_batch.reference,
        outcome_gold_snapshot=outcome_gold,
        outcome_object=ObjectDigest(
            path=str(outcome_path.resolve()),
            sha256=sha256_file(outcome_path),
            row_count=len(outcomes),
        ),
        summary=summary,
        validation_status="passed",
        validation_messages=[
            "exact XNYS label sessions",
            "no later-session substitution",
            "original prediction thresholds retained",
        ],
    )
    manifest_payload = (manifest.model_dump_json(indent=2) + "\n").encode()
    if manifest_path.exists():
        existing = OutcomeBatchManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
        if existing != manifest:
            raise PredictionPersistenceError("existing outcome manifest conflicts with batch ID")
    else:
        _atomic_write(manifest_path, manifest_payload)
    return _outcome_reference(manifest_path, manifest)


def load_outcome_batch(path: str | Path) -> LoadedOutcomeBatch:
    manifest_path = Path(path)
    try:
        manifest = OutcomeBatchManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise PredictionPersistenceError(f"cannot load outcome manifest {path}: {exc}") from exc
    outcome_path = Path(manifest.outcome_object.path)
    if sha256_file(outcome_path) != manifest.outcome_object.sha256:
        raise PredictionPersistenceError("outcome object digest mismatch")
    try:
        records = [
            MaturedPredictionOutcome.model_validate_json(line)
            for line in outcome_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, ValueError) as exc:
        raise PredictionPersistenceError(f"cannot load outcome rows: {exc}") from exc
    if len(records) != (manifest.outcome_object.row_count or 0):
        raise PredictionPersistenceError("outcome row count does not match its manifest")
    return LoadedOutcomeBatch(
        reference=_outcome_reference(manifest_path, manifest),
        records=records,
    )


def calibrate_monitoring_thresholds(
    reports: list[MonitoringReport],
    *,
    generated_at_utc: AwareDatetime | None = None,
    minimum_required_reports: int = 12,
    minimum_required_horizon_blocks: int = 6,
    horizon_calendar_days: int = 30,
) -> ThresholdCalibrationReport:
    if len(reports) < 2:
        raise PredictionPersistenceError("threshold calibration requires at least two reports")
    ordered = sorted(reports, key=lambda report: report.current_window.end_at_utc)
    if len({report.report_id for report in ordered}) != len(ordered):
        raise PredictionPersistenceError("threshold calibration report IDs must be unique")
    invalid_reports = [
        report.report_id
        for report in ordered
        if not report.data_lineage_verified
        or report.decision.new_state.value == "quarantined"
        or any(
            metric.status.value == "fail" and metric.layer.value in {"data_health", "operations"}
            for metric in report.metrics
        )
    ]
    if invalid_reports:
        raise PredictionPersistenceError(
            "threshold calibration requires stable integrity-verified reports; invalid: "
            + ", ".join(invalid_reports)
        )
    metric_samples: dict[tuple[str, MetricDirection], list[float]] = {}
    for report in ordered:
        for metric in report.metrics:
            if metric.status.value == "insufficient_data":
                continue
            metric_samples.setdefault((metric.name, metric.direction), []).append(metric.value)
    recommendations: list[ThresholdRecommendation] = []
    for (name, direction), values in sorted(metric_samples.items()):
        if len(values) < 2:
            continue
        if direction is MetricDirection.HIGHER_IS_WORSE:
            warning, failure = np.quantile(values, [0.95, 0.99])
        else:
            failure, warning = np.quantile(values, [0.01, 0.05])
        recommendations.append(
            ThresholdRecommendation(
                metric_name=name,
                direction=direction,
                sample_count=len(values),
                warning_threshold=float(warning),
                failure_threshold=float(failure),
            )
        )

    start = ordered[0].current_window.start_at_utc.date()
    end = ordered[-1].current_window.end_at_utc.date()
    elapsed_days = max(0, (end - start).days)
    matured_blocks = elapsed_days // horizon_calendar_days
    status = (
        "candidate"
        if len(ordered) >= minimum_required_reports
        and matured_blocks >= minimum_required_horizon_blocks
        else "insufficient_data"
    )
    digest = hashlib.sha256()
    for report in ordered:
        digest.update(report.report_id.encode())
        digest.update(b"\n")
    return ThresholdCalibrationReport(
        calibration_id=digest.hexdigest()[:24],
        generated_at_utc=generated_at_utc or datetime.now(timezone.utc),
        source_report_ids=[report.report_id for report in ordered],
        stable_window_start=start,
        stable_window_end=end,
        horizon_calendar_days=horizon_calendar_days,
        matured_horizon_blocks=matured_blocks,
        minimum_required_reports=minimum_required_reports,
        minimum_required_horizon_blocks=minimum_required_horizon_blocks,
        status=status,
        recommendations=recommendations,
    )


def persist_threshold_calibration(
    report: ThresholdCalibrationReport,
    output_path: str | Path,
) -> ThresholdCalibrationReport:
    _atomic_write(
        Path(output_path),
        (report.model_dump_json(indent=2) + "\n").encode(),
    )
    return report
