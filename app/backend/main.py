from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException

from app.backend.schemas import GraphSnapshotRequest, PortfolioPredictRequest, PredictRequest
from app.backend.service import AppService, AppSettings, ModelBundleError


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


settings = AppSettings(
    dataset_path=os.getenv("GRAPH_ARRAYS_PATH", "artifacts/graph_arrays.npz"),
    config_dir=os.getenv("CONFIG_DIR", "configs"),
    model_path=os.getenv("MODEL_PATH", "artifacts/model.pt"),
    scaler_path=os.getenv("SCALER_PATH", "artifacts/scaler.json"),
    calibration_path=os.getenv("CALIBRATION_PATH", "artifacts/calibration.json"),
    manifest_path=os.getenv("MANIFEST_PATH", "artifacts/artifact_manifest.json"),
    bundle_pointer_path=os.getenv("BUNDLE_POINTER_PATH", "artifacts/current_bundle.json"),
    monitor_report_path=os.getenv("MONITOR_REPORT_PATH", "artifacts/monitoring/latest.json"),
    provider_cache_dir=os.getenv("PROVIDER_CACHE_DIR", "artifacts/provider_cache"),
    mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    model_required=_env_bool("MODEL_REQUIRED", True),
)
svc = AppService(settings)
app = FastAPI(title="BiModal Stock GAT App API")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    try:
        return svc.predict(req.ticker, req.date)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/predict/portfolio")
def predict_portfolio(req: PortfolioPredictRequest):
    try:
        return svc.predict_portfolio(
            req.as_of_date,
            req.portfolio_positions,
            req.candidate_tickers,
        )
    except ModelBundleError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/graph/snapshot")
def graph_snapshot(req: GraphSnapshotRequest):
    try:
        return svc.snapshot(req.date, req.tickers)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/graph/metadata")
def graph_metadata():
    return svc.graph_metadata()


@app.get("/metrics/runs")
def metrics_runs(experiment_name: str = "Default", max_results: int = 20):
    return {"runs": svc.mlflow_runs(experiment_name=experiment_name, max_results=max_results)}


@app.get("/monitor/live")
def monitor_live():
    return svc.live_monitor()


@app.get("/sources/health")
def sources_health():
    return svc.sources_health()
