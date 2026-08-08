import json

import numpy as np
import pytest
import torch

from app.backend.service import AppService, AppSettings, ModelBundleError
from src.config import load_config
from src.data.artifact_manifest import ArtifactManifest
from src.data.graph_dataset import GraphArrays, GraphSnapshotDataset, save_graph_arrays
from src.data.price_features import FEATURE_COLS
from src.data.scaling import PriceFeatureScaler
from src.pipeline.common import build_model
from src.pipeline.promote import REQUIRED_BUNDLE_FILES, BundlePointer, inspect_bundle


def _arrays():
    rng = np.random.default_rng(7)
    return GraphArrays(
        price=rng.normal(size=(3, 2, 60, len(FEATURE_COLS))).astype(np.float32),
        text=np.zeros((3, 2, 768), dtype=np.float32),
        text_mask=np.zeros((3, 2), dtype=bool),
        future_ret=rng.normal(scale=0.03, size=(3, 2)).astype(np.float32),
        dates=["2025-01-03", "2025-01-10", "2025-01-17"],
        tickers=["AAPL", "MSFT"],
        label_dates=["2025-02-03", "2025-02-10", "2025-02-18"],
    )


def _write_arrays(tmp_path, arrays=None):
    arrays = arrays or _arrays()
    path = tmp_path / "graph_arrays.npz"
    save_graph_arrays(path, arrays)
    return arrays, path


def _write_valid_bundle(tmp_path, arrays=None, feature_names=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs")
    arrays, arrays_path = _write_arrays(tmp_path, arrays)
    dataset = GraphSnapshotDataset(
        arrays=arrays,
        topk=cfg.data.topk,
        corr_window=cfg.data.corr_window,
        use_abs_corr=cfg.data.use_abs_corr,
    )
    model = build_model(cfg, out_dim=3, dataset=dataset)
    model_path = tmp_path / "model.pt"
    scaler_path = tmp_path / "scaler.json"
    calibration_path = tmp_path / "calibration.json"
    manifest_path = tmp_path / "artifact_manifest.json"
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, model_path)
    PriceFeatureScaler.fit(arrays.price, FEATURE_COLS).save(scaler_path)
    calibration_path.write_text(
        json.dumps({"method": "identity_temperature", "temperature": 1.0, "fitted": False}),
        encoding="utf-8",
    )
    ArtifactManifest(
        dataset_version=cfg.data.dataset_version,
        feature_schema_version=cfg.data.feature_schema_version,
        feature_names=feature_names or list(FEATURE_COLS),
        lookback=cfg.data.lookback,
        label_rule="first_trading_close_on_or_after_snapshot_plus_30_calendar_days",
        forecast_horizon_days=cfg.data.forecast_horizon_days,
        topk=cfg.data.topk,
        corr_window=cfg.data.corr_window,
        use_abs_corr=cfg.data.use_abs_corr,
        scaler_path=str(scaler_path),
        thresholds=(-0.01, 0.01),
        split_dates={"train": ["2025-01-03"], "val": ["2025-01-10"], "test": ["2025-01-17"]},
        source_versions={"price_training": "stooq"},
        model_path=str(model_path),
        calibration_path=str(calibration_path),
        ticker_universe=list(arrays.tickers),
        dataset_shape={
            "price": list(arrays.price.shape),
            "future_ret": list(arrays.future_ret.shape),
        },
    ).save(manifest_path)
    for name in REQUIRED_BUNDLE_FILES:
        path = tmp_path / name
        if not path.exists():
            path.write_text("{}", encoding="utf-8")
    return arrays_path, model_path, scaler_path, calibration_path, manifest_path


def _service(tmp_path, **settings):
    defaults = {
        "mlflow_tracking_uri": f"file:{tmp_path / 'mlruns'}",
        "bundle_pointer_path": None,
    }
    defaults.update(settings)
    return AppService(AppSettings(**defaults))


def test_missing_model_strict_mode_raises_bundle_error(tmp_path):
    _, arrays_path = _write_arrays(tmp_path)
    svc = _service(
        tmp_path,
        dataset_path=str(arrays_path),
        model_path=str(tmp_path / "missing_model.pt"),
        scaler_path=str(tmp_path / "missing_scaler.json"),
        calibration_path=str(tmp_path / "missing_calibration.json"),
        manifest_path=str(tmp_path / "missing_manifest.json"),
        model_required=True,
    )
    with pytest.raises(ModelBundleError):
        svc.predict_portfolio(
            "2025-01-17",
            portfolio_positions=[type("Position", (), {"ticker": "AAPL"})()],
            candidate_tickers=["MSFT"],
        )


def test_portfolio_prediction_runs_from_cached_fixture_in_demo_mode(tmp_path):
    _, arrays_path = _write_arrays(tmp_path)
    svc = _service(
        tmp_path,
        dataset_path=str(arrays_path),
        model_path=str(tmp_path / "missing_model.pt"),
        scaler_path=str(tmp_path / "missing_scaler.json"),
        calibration_path=str(tmp_path / "missing_calibration.json"),
        manifest_path=str(tmp_path / "missing_manifest.json"),
        model_required=False,
    )
    out = svc.predict_portfolio(
        "2025-01-17",
        portfolio_positions=[type("Position", (), {"ticker": "AAPL"})()],
        candidate_tickers=["MSFT"],
    )
    assert out["model_status"] == "demo_heuristic"
    assert len(out["results"]) == 2
    for row in out["results"]:
        assert abs(sum(row["class_probs"].values()) - 1.0) < 1e-6
        assert row["uncertainty_interval"][0] < row["uncertainty_interval"][1]


def test_portfolio_prediction_runs_with_valid_local_bundle(tmp_path):
    arrays_path, model_path, scaler_path, calibration_path, manifest_path = _write_valid_bundle(
        tmp_path
    )
    svc = _service(
        tmp_path,
        dataset_path=str(arrays_path),
        model_path=str(model_path),
        scaler_path=str(scaler_path),
        calibration_path=str(calibration_path),
        manifest_path=str(manifest_path),
        model_required=True,
    )
    out = svc.predict_portfolio(
        None,
        portfolio_positions=[type("Position", (), {"ticker": "AAPL"})()],
        candidate_tickers=["MSFT"],
    )
    assert out["as_of_date"] == "2025-01-17"
    assert out["model_status"] == "loaded_model"
    assert len(out["results"]) == 2
    for row in out["results"]:
        assert abs(sum(row["class_probs"].values()) - 1.0) < 1e-6


def test_schema_mismatch_rejected_in_strict_mode(tmp_path):
    arrays_path, model_path, scaler_path, calibration_path, manifest_path = _write_valid_bundle(
        tmp_path, feature_names=["bad_feature"]
    )
    svc = _service(
        tmp_path,
        dataset_path=str(arrays_path),
        model_path=str(model_path),
        scaler_path=str(scaler_path),
        calibration_path=str(calibration_path),
        manifest_path=str(manifest_path),
        model_required=True,
    )
    with pytest.raises(ModelBundleError):
        svc.predict_portfolio(
            "2025-01-17",
            portfolio_positions=[type("Position", (), {"ticker": "AAPL"})()],
            candidate_tickers=[],
        )


def test_portfolio_prediction_resolves_owner_approved_bundle_pointer(tmp_path):
    candidate_dir = tmp_path / "candidate"
    arrays_path, *_ = _write_valid_bundle(candidate_dir)
    descriptor = inspect_bundle(candidate_dir)
    pointer_path = tmp_path / "serving" / "current_bundle.json"
    pointer_path.parent.mkdir(parents=True)
    pointer = BundlePointer(
        schema_version=2,
        bundle_dir=str(candidate_dir.resolve()),
        bundle_sha256=descriptor.bundle_sha256,
        file_sha256=descriptor.file_sha256,
        decision_id="PROM-TEST-001",
        approved_by="project-owner",
        approved_at_utc="2026-07-17T20:05:00+00:00",
        promoted_at_utc="2026-07-17T20:06:00+00:00",
        registered_model_name="marketreason-gat",
        model_version="1",
        promotion_report_id="promotion-fixture",
    )
    pointer_path.write_text(json.dumps(pointer.to_dict()), encoding="utf-8")
    svc = _service(
        tmp_path,
        dataset_path=str(arrays_path),
        bundle_pointer_path=str(pointer_path),
        model_path=str(tmp_path / "not-used.pt"),
        scaler_path=str(tmp_path / "not-used-scaler.json"),
        calibration_path=str(tmp_path / "not-used-calibration.json"),
        manifest_path=str(tmp_path / "not-used-manifest.json"),
        model_required=True,
    )

    out = svc.predict_portfolio(
        "2025-01-17",
        portfolio_positions=[type("Position", (), {"ticker": "AAPL"})()],
        candidate_tickers=["MSFT"],
    )
    health = svc.sources_health()["artifacts"]

    assert out["model_status"] == "loaded_model"
    assert health["bundle_source"] == "approved_pointer"
    assert health["promotion_decision_id"] == "PROM-TEST-001"
    assert health["registered_model_name"] == "marketreason-gat"
    assert health["model_version"] == "1"
    assert health["promotion_report_id"] == "promotion-fixture"
