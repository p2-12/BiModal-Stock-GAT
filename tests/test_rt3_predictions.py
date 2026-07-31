import datetime as dt
import hashlib
from pathlib import Path

import numpy as np
import pyarrow as arrow
import pyarrow.parquet as parquet
from pydantic import ValidationError

from marketreason.contracts.data import (
    EodCompletenessReport,
    GoldSnapshotManifest,
    GoldSnapshotReference,
    ObjectDigest,
    PriceAdjustment,
    RightsClass,
)
from marketreason.contracts.retraining import (
    ChampionPrediction,
    LabelJoinSummary,
    MaturedPredictionOutcome,
    MonitoringPolicy,
    OutcomeBatchReference,
    PredictionBatchReference,
    PredictionProbabilities,
    PredictionSegments,
    RetrainState,
    TimeWindow,
)
from marketreason.data.gold import GOLD_ARROW_SCHEMA, gold_snapshot_reference, sha256_file
from marketreason.data.sessions import XNYS_LABEL_RULE_V1, label_session
from marketreason.retraining.monitor import generate_monitoring_report
from marketreason.retraining.predictions import (
    LoadedOutcomeBatch,
    LoadedPredictionBatch,
    calibrate_monitoring_thresholds,
    load_outcome_batch,
    load_prediction_batch,
    materialize_matured_outcomes,
    persist_prediction_batch,
)
from src.data.graph_dataset import GraphArrays
from src.data.price_features import FEATURE_COLS


def _prediction(
    prediction_id: str,
    listing_id: str,
    ticker: str,
    session: dt.date,
    *,
    bundle_verified: bool = True,
    confidence: float = 0.7,
    predicted_class: str = "buy",
) -> ChampionPrediction:
    probabilities = (
        PredictionProbabilities(sell=0.1, hold=0.2, buy=0.7)
        if predicted_class == "buy"
        else PredictionProbabilities(sell=0.7, hold=0.2, buy=0.1)
    )
    return ChampionPrediction(
        prediction_id=prediction_id,
        listing_id=listing_id,
        ticker=ticker,
        snapshot_session=session,
        predicted_at_utc=dt.datetime.combine(
            session,
            dt.time(22),
            tzinfo=dt.timezone.utc,
        ),
        model_version="champion-v1",
        bundle_sha256="a" * 64,
        bundle_verified=bundle_verified,
        predicted_return_30d=0.05 if predicted_class == "buy" else -0.05,
        probabilities=probabilities,
        predicted_class=predicted_class,
        confidence=confidence,
        abstained=False,
        sell_return_threshold=-0.02,
        buy_return_threshold=0.02,
        latency_ms=25.0,
        operation_succeeded=True,
        trace_id=f"trace:{prediction_id}",
        segments=PredictionSegments(
            sector="technology",
            liquidity_bucket="large",
            regime="normal",
            listing_status="active",
        ),
    )


def _gold_manifest(tmp_path: Path) -> Path:
    origin = dt.date(2026, 1, 2)
    target = label_session(origin, 30).date()
    cutoff = dt.datetime(2026, 2, 3, 2, tzinfo=dt.timezone.utc)
    rows = []
    for listing_id, ticker, origin_close, target_close, target_observed in [
        ("listing:aapl", "AAPL", 100.0, 110.0, True),
        ("listing:msft", "MSFT", 200.0, None, False),
    ]:
        for session, close, observed in [
            (origin, origin_close, True),
            (target, target_close, target_observed),
        ]:
            rows.append(
                {
                    "schema_version": 1,
                    "session_date": session,
                    "listing_id": listing_id,
                    "issuer_id": f"issuer:{listing_id}",
                    "mic": "XNAS",
                    "currency": "USD",
                    "listing_valid_from": dt.date(2000, 1, 1),
                    "listing_valid_to": None,
                    "observed": observed,
                    "available_cutoff_utc": cutoff,
                    "bar_available_at_utc": cutoff if observed else None,
                    "bar_retrieved_at_utc": cutoff if observed else None,
                    "ticker": ticker if observed else None,
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close,
                    "volume": 1_000_000.0 if observed else None,
                    "adjustment": "raw",
                    "adjustment_version": "raw-v1" if observed else None,
                    "provider": "fixture" if observed else None,
                    "provider_record_id": None,
                    "raw_object_sha256": "b" * 64 if observed else None,
                    "quality_flag": "verified" if observed else None,
                    "rights_class": "unknown",
                }
            )
    parquet_path = tmp_path / "gold" / "observations.parquet"
    parquet_path.parent.mkdir(parents=True)
    parquet.write_table(arrow.Table.from_pylist(rows, schema=GOLD_ARROW_SCHEMA), parquet_path)
    completeness = EodCompletenessReport(
        calendar_name="XNYS",
        available_cutoff_utc=cutoff,
        start_session=origin,
        end_session=target,
        expected_listing_ids=["listing:aapl", "listing:msft"],
        expected_rows=4,
        observed_rows=3,
        missing_rows=1,
        incomplete_sessions=[target],
        complete_through_session=origin,
        label_horizon_calendar_days=30,
        latest_mature_snapshot_session=origin,
    )
    completeness_path = tmp_path / "gold" / "completeness.json"
    completeness_path.write_text(completeness.model_dump_json(indent=2), encoding="utf-8")
    manifest = GoldSnapshotManifest(
        snapshot_id="gold-outcome-fixture",
        dataset_version="fixture-v1",
        generated_at_utc=cutoff,
        available_cutoff_utc=cutoff,
        start_session=origin,
        end_session=target,
        calendar_name="XNYS",
        label_rule=XNYS_LABEL_RULE_V1,
        label_horizon_calendar_days=30,
        adjustment=PriceAdjustment.RAW,
        security_master_build_id="security-fixture",
        source_objects=[ObjectDigest(path="fixture:source", sha256="c" * 64)],
        output_objects=[
            ObjectDigest(
                path=str(parquet_path.resolve()),
                sha256=sha256_file(parquet_path),
                row_count=4,
            ),
            ObjectDigest(
                path=str(completeness_path.resolve()),
                sha256=sha256_file(completeness_path),
            ),
        ],
        completeness=completeness,
        validation_status="passed",
        validation_messages=["fixture"],
        rights_classes=[RightsClass.UNKNOWN],
        environment_lock_sha256="d" * 64,
    )
    manifest_path = tmp_path / "gold" / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return manifest_path


def test_prediction_contract_rejects_probability_class_mismatch():
    prediction = _prediction(
        "prediction:aapl",
        "listing:aapl",
        "AAPL",
        dt.date(2026, 1, 2),
    )
    payload = prediction.model_dump()
    payload["predicted_class"] = "sell"

    try:
        ChampionPrediction.model_validate(payload)
    except ValidationError as exc:
        assert "largest class probability" in str(exc)
    else:
        raise AssertionError("invalid predicted class was accepted")


def test_prediction_and_exact_label_batches_are_manifest_backed(tmp_path):
    gold_path = _gold_manifest(tmp_path)
    gold = gold_snapshot_reference(gold_path)
    predictions = [
        _prediction(
            "prediction:aapl",
            "listing:aapl",
            "AAPL",
            dt.date(2026, 1, 2),
        ),
        _prediction(
            "prediction:msft",
            "listing:msft",
            "MSFT",
            dt.date(2026, 1, 2),
        ),
    ]

    prediction_ref = persist_prediction_batch(
        predictions,
        gold_snapshot=gold,
        output_root=tmp_path,
    )
    repeated_ref = persist_prediction_batch(
        predictions,
        gold_snapshot=gold,
        output_root=tmp_path,
    )
    loaded_predictions = load_prediction_batch(prediction_ref.manifest_path)
    outcome_ref = materialize_matured_outcomes(
        prediction_ref.manifest_path,
        outcome_gold_manifest_path=gold_path,
        output_root=tmp_path,
    )
    loaded_outcomes = load_outcome_batch(outcome_ref.manifest_path)

    assert prediction_ref == repeated_ref
    assert len(loaded_predictions.records) == 2
    assert outcome_ref.summary.joined_rows == 1
    assert outcome_ref.summary.missing_exact_label_rows == 1
    assert len(loaded_outcomes.records) == 1
    assert loaded_outcomes.records[0].prediction_id == "prediction:aapl"
    assert loaded_outcomes.records[0].label_session == label_session(dt.date(2026, 1, 2), 30).date()


def _monitor_arrays() -> GraphArrays:
    rng = np.random.default_rng(11)
    return GraphArrays(
        price=rng.normal(size=(30, 2, 8, len(FEATURE_COLS))).astype(np.float32),
        text=np.zeros((30, 2, 8), dtype=np.float32),
        text_mask=np.zeros((30, 2), dtype=bool),
        future_ret=np.zeros((30, 2), dtype=np.float32),
        dates=[f"2026-01-{day:02d}" for day in range(1, 31)],
        tickers=["AAPL", "MSFT"],
        label_dates=None,
    )


def _monitor_gold() -> GoldSnapshotReference:
    completeness = EodCompletenessReport(
        calendar_name="XNYS",
        available_cutoff_utc=dt.datetime(2026, 3, 1, tzinfo=dt.timezone.utc),
        start_session=dt.date(2026, 1, 1),
        end_session=dt.date(2026, 1, 30),
        expected_listing_ids=["listing:aapl", "listing:msft"],
        expected_rows=60,
        observed_rows=60,
        missing_rows=0,
        incomplete_sessions=[],
        complete_through_session=dt.date(2026, 1, 30),
        label_horizon_calendar_days=30,
        latest_mature_snapshot_session=None,
    )
    return GoldSnapshotReference(
        manifest_path="/fixtures/gold/manifest.json",
        manifest_sha256="e" * 64,
        snapshot_id="gold-monitor-fixture",
        dataset_version="fixture-v1",
        available_cutoff_utc=dt.datetime(2026, 3, 1, tzinfo=dt.timezone.utc),
        security_master_build_id="security-fixture",
        validation_status="passed",
        completeness=completeness,
    )


def _loaded_monitoring_inputs(*, bundle_verified: bool = True):
    gold = _monitor_gold()
    predictions = []
    outcomes = []
    for day in range(1, 31):
        for ticker, listing_id in [
            ("AAPL", "listing:aapl"),
            ("MSFT", "listing:msft"),
        ]:
            prediction = _prediction(
                f"prediction:{ticker}:{day}",
                listing_id,
                ticker,
                dt.date(2026, 1, day),
                bundle_verified=bundle_verified,
            )
            predictions.append(prediction)
            if day >= 21:
                outcomes.append(
                    MaturedPredictionOutcome(
                        prediction_id=prediction.prediction_id,
                        listing_id=listing_id,
                        snapshot_session=prediction.snapshot_session,
                        label_session=dt.date(2026, 3, day - 20),
                        label_available_at_utc=dt.datetime(
                            2026, 3, day - 20, 22, tzinfo=dt.timezone.utc
                        ),
                        realized_return_30d=0.06,
                        realized_class="buy",
                        direction_correct=True,
                        absolute_error=0.01,
                        squared_error=0.0001,
                        confidence=prediction.confidence,
                        abstained=False,
                        segments=prediction.segments,
                    )
                )
    prediction_reference = PredictionBatchReference(
        manifest_path="/fixtures/predictions/manifest.json",
        manifest_sha256="f" * 64,
        batch_id="predictions-fixture",
        row_count=len(predictions),
        model_version="champion-v1",
        bundle_sha256="a" * 64,
        gold_snapshot_id=gold.snapshot_id,
        gold_manifest_sha256=gold.manifest_sha256,
    )
    outcome_reference = OutcomeBatchReference(
        manifest_path="/fixtures/outcomes/manifest.json",
        manifest_sha256=hashlib.sha256(b"outcomes").hexdigest(),
        batch_id="outcomes-fixture",
        row_count=len(outcomes),
        prediction_batch_id=prediction_reference.batch_id,
        outcome_gold_snapshot_id=gold.snapshot_id,
        outcome_gold_manifest_sha256=gold.manifest_sha256,
        summary=LabelJoinSummary(
            prediction_rows=len(predictions),
            joined_rows=len(outcomes),
            not_yet_mature_rows=len(predictions) - len(outcomes),
            missing_snapshot_rows=0,
            missing_exact_label_rows=0,
            failed_prediction_rows=0,
        ),
    )
    return (
        gold,
        LoadedPredictionBatch(prediction_reference, predictions),
        LoadedOutcomeBatch(outcome_reference, outcomes),
    )


def test_monitor_persists_prediction_performance_segment_and_operations_metrics():
    gold, predictions, outcomes = _loaded_monitoring_inputs()
    report = generate_monitoring_report(
        _monitor_arrays(),
        dataset_path="fixtures/graph.npz",
        dataset_sha256="1" * 64,
        dataset_version="fixture-v1",
        policy=MonitoringPolicy(
            reference_size=10,
            current_size=10,
            minimum_current_observations=20,
            minimum_segment_outcomes=5,
        ),
        gold_snapshot=gold,
        prediction_batch=predictions,
        outcome_batch=outcomes,
        topk=2,
        corr_window=5,
    )
    names = {metric.name for metric in report.metrics}

    assert report.prediction_lineage_verified is True
    assert report.prediction_batch == predictions.reference
    assert report.outcome_batch == outcomes.reference
    assert "prediction.ks.confidence" in names
    assert "prediction.coverage_ratio" in names
    assert "performance.direction_accuracy" in names
    assert "performance.calibration_error" in names
    assert "performance.segment_accuracy.sector.technology" in names
    assert "operations.success_ratio" in names
    assert "operations.bundle_verified_ratio" in names


def test_bundle_integrity_failure_quarantines_without_authorizing_training():
    gold, predictions, outcomes = _loaded_monitoring_inputs(bundle_verified=False)
    report = generate_monitoring_report(
        _monitor_arrays(),
        dataset_path="fixtures/graph.npz",
        dataset_sha256="2" * 64,
        dataset_version="fixture-v1",
        policy=MonitoringPolicy(
            reference_size=10,
            current_size=10,
            minimum_current_observations=20,
            minimum_segment_outcomes=5,
        ),
        gold_snapshot=gold,
        prediction_batch=predictions,
        outcome_batch=outcomes,
        topk=2,
        corr_window=5,
    )

    assert report.decision.new_state is RetrainState.QUARANTINED
    assert report.decision.eligible is False
    assert report.decision.owner_action_required is False


def test_threshold_calibration_is_candidate_only_and_requires_elapsed_blocks():
    gold, predictions, outcomes = _loaded_monitoring_inputs()
    base = generate_monitoring_report(
        _monitor_arrays(),
        dataset_path="fixtures/graph.npz",
        dataset_sha256="3" * 64,
        dataset_version="fixture-v1",
        policy=MonitoringPolicy(
            reference_size=10,
            current_size=10,
            minimum_current_observations=20,
            minimum_segment_outcomes=5,
        ),
        gold_snapshot=gold,
        prediction_batch=predictions,
        outcome_batch=outcomes,
        topk=2,
        corr_window=5,
    )
    reports = []
    for index, month in enumerate([1, 2, 3]):
        current = TimeWindow(
            start_at_utc=dt.datetime(2026, month, 1, tzinfo=dt.timezone.utc),
            end_at_utc=dt.datetime(2026, month, 28, tzinfo=dt.timezone.utc),
            sample_count=20,
        )
        reports.append(
            base.model_copy(
                update={
                    "report_id": f"stable-{index}",
                    "current_window": current,
                }
            )
        )

    calibration = calibrate_monitoring_thresholds(
        reports,
        generated_at_utc=dt.datetime(2026, 4, 1, tzinfo=dt.timezone.utc),
        minimum_required_reports=3,
        minimum_required_horizon_blocks=2,
    )

    assert calibration.status == "candidate"
    assert calibration.matured_horizon_blocks >= 2
    assert calibration.approved_for_monitoring is False
    assert calibration.owner_approval_required is True
    assert calibration.recommendations
