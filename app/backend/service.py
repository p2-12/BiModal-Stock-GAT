from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch

from marketreason.config import MarketReasonSettings
from marketreason.retraining.monitor import MonitoringError, load_monitoring_report
from src.config import load_config
from src.data.artifact_manifest import ArtifactManifest
from src.data.graph_dataset import GraphSnapshotDataset, load_graph_arrays
from src.data.price_features import FEATURE_COLS
from src.data.scaling import PriceFeatureScaler
from src.pipeline.common import build_model
from src.pipeline.promote import BundlePointer, PromotionError, load_bundle_pointer
from src.services.logging import get_logger, new_trace_id


class ModelBundleError(RuntimeError):
    """Raised when strict serving cannot load a compatible model bundle."""


@dataclass
class AppSettings:
    dataset_path: str = "artifacts/graph_arrays.npz"
    config_dir: str = "configs"
    model_path: str = "artifacts/model.pt"
    scaler_path: str = "artifacts/scaler.json"
    calibration_path: str = "artifacts/calibration.json"
    manifest_path: str = "artifacts/artifact_manifest.json"
    bundle_pointer_path: str | None = "artifacts/current_bundle.json"
    monitor_report_path: str = "artifacts/monitoring/latest.json"
    provider_cache_dir: str = "artifacts/provider_cache"
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    model_required: bool = True
    runtime_settings: MarketReasonSettings = field(
        default_factory=MarketReasonSettings,
        repr=False,
    )


class AppService:
    def __init__(self, settings: AppSettings):
        self.settings = settings
        self._dataset: GraphSnapshotDataset | None = None
        self._model = None
        self._model_status: str | None = None
        self._scaler: PriceFeatureScaler | None = None
        self._calibration: dict[str, Any] | None = None
        self._manifest: ArtifactManifest | None = None
        self._bundle_pointer: BundlePointer | None = None
        self.cfg = load_config(settings.config_dir)
        self._logger = get_logger("backend")
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    @property
    def dataset(self) -> GraphSnapshotDataset:
        if self._dataset is None:
            arrays = load_graph_arrays(self.settings.dataset_path)
            self._dataset = GraphSnapshotDataset(
                arrays=arrays,
                topk=self.cfg.data.topk,
                corr_window=self.cfg.data.corr_window,
                use_abs_corr=self.cfg.data.use_abs_corr,
            )
        return self._dataset

    def graph_metadata(self):
        arr = self.dataset.arr
        return {
            "dates": arr.dates,
            "latest_date": arr.dates[-1] if arr.dates else None,
            "tickers": arr.tickers,
            "feature_count": int(arr.price.shape[-1]),
            "feature_names": FEATURE_COLS,
            "label_dates_present": arr.label_dates is not None,
            "future_ret_shape": list(arr.future_ret.shape),
        }

    def snapshot(self, date: str, tickers: list[str] | None):
        idx = self.dataset.arr.dates.index(date)
        data = self.dataset[idx]
        all_tickers = self.dataset.arr.tickers
        keep = set(tickers) if tickers else set(all_tickers)

        nodes = []
        for i, t in enumerate(all_tickers):
            if t not in keep:
                continue
            ret = float(data.y[i].item())
            conf = min(0.99, max(0.01, abs(ret) * 10.0))
            pred_class = 2 if ret > 0 else 0
            nodes.append(
                {
                    "id": i,
                    "ticker": t,
                    "mode": "historical_label",
                    "pred_class": pred_class,
                    "pred_return_30d": ret,
                    "pred_ret": ret,
                    "confidence": conf,
                }
            )

        keep_ids = {n["id"] for n in nodes}
        edges = []
        for k in range(data.edge_index.shape[1]):
            s = int(data.edge_index[0, k])
            d = int(data.edge_index[1, k])
            if s in keep_ids and d in keep_ids:
                attr = data.edge_attr[k].detach().cpu().numpy()
                corr_abs = float(attr[0])
                corr_sign = float(attr[1]) if len(attr) > 1 else 1.0
                edges.append(
                    {
                        "source": s,
                        "target": d,
                        "corr_abs": corr_abs,
                        "corr_sign": corr_sign,
                        "corr": corr_abs * corr_sign,
                    }
                )
        return {"date": date, "mode": "historical_label", "nodes": nodes, "edges": edges}

    def predict(self, ticker: str, date: str):
        trace_id = new_trace_id()
        self._logger.info(
            "prediction_requested",
            extra={"prediction_trace_id": trace_id, "ticker": ticker, "date": date},
        )
        snap = self.snapshot(date, [ticker])
        if not snap["nodes"]:
            raise ValueError("Ticker/date not found")
        out = snap["nodes"][0]
        out["prediction_trace_id"] = trace_id
        return out

    def mlflow_runs(self, experiment_name: str = "Default", max_results: int = 20):
        try:
            exp = mlflow.get_experiment_by_name(experiment_name)
        except Exception as exc:
            self._logger.warning("mlflow_unavailable", extra={"error": str(exc)})
            return []
        if exp is None:
            return []
        runs: Any = mlflow.search_runs([exp.experiment_id], max_results=max_results)
        if not isinstance(runs, pd.DataFrame):
            return []
        return runs.fillna("").to_dict(orient="records")

    def live_monitor(self):
        dataset_file = Path(self.settings.dataset_path)
        mtime = dataset_file.stat().st_mtime if dataset_file.exists() else 0
        report_path = Path(self.settings.monitor_report_path)
        base = {
            "latest_ingestion_timestamps": {
                "graph_arrays": mtime,
                "monitor_report": report_path.stat().st_mtime if report_path.exists() else 0,
            }
        }
        if not report_path.exists():
            return {
                **base,
                "status": "unavailable",
                "metrics": [],
                "alerts": ["monitor_report_missing"],
                "decision": None,
            }
        try:
            report = load_monitoring_report(report_path)
        except MonitoringError as exc:
            return {
                **base,
                "status": "invalid",
                "metrics": [],
                "alerts": [f"monitor_report_invalid: {exc}"],
                "decision": None,
            }
        return {
            **base,
            "status": "ready",
            **report.model_dump(mode="json"),
        }

    def sources_health(self):
        dataset_file = Path(self.settings.dataset_path)
        provider_cache = Path(self.settings.provider_cache_dir)
        cache_files = list(provider_cache.glob("*")) if provider_cache.exists() else []
        newest_cache_mtime = max((p.stat().st_mtime for p in cache_files), default=0)
        runtime = self.settings.runtime_settings
        stooq_configured = bool(
            runtime.stooq_api_key and runtime.stooq_api_key.get_secret_value().strip()
        )
        alpha_configured = bool(
            runtime.alpha_vantage_api_key
            and runtime.alpha_vantage_api_key.get_secret_value().strip()
        )
        return {
            "price_training": {
                "provider": self.cfg.data.price_source,
                "status": "configured",
                "stooq_api_key_configured": stooq_configured,
            },
            "price_serving": {
                "provider": "alpha_vantage_time_series_daily",
                "api_key_configured": alpha_configured,
            },
            "news": {
                "status": "blocked_by_decision",
                "decision_id": "D-017",
                "providers": [],
                "alpha_vantage_api_key_configured": alpha_configured,
                "sec_user_agent_configured": bool(runtime.sec_user_agent),
            },
            "artifacts": {
                "graph_arrays_exists": dataset_file.exists(),
                "graph_arrays_mtime": dataset_file.stat().st_mtime if dataset_file.exists() else 0,
                **self._bundle_health(),
            },
            "provider_cache": {
                "path": str(provider_cache),
                "file_count": len(cache_files),
                "newest_cache_mtime": newest_cache_mtime,
            },
        }

    def predict_portfolio(
        self,
        as_of_date: str | None,
        portfolio_positions: list[Any],
        candidate_tickers: list[str],
    ):
        requested_core = list(
            dict.fromkeys(
                [p.ticker.upper() for p in portfolio_positions]
                + [t.upper() for t in candidate_tickers]
            )
        )
        context = [str(t).upper() for t in self.cfg.data.context_universe]
        available = set(self.dataset.arr.tickers)
        missing_core = [t for t in requested_core if t not in available]
        if missing_core:
            raise ValueError(
                "Requested tickers are not available in the current graph artifact: "
                f"{missing_core}. Available tickers: {self.dataset.arr.tickers}"
            )

        requested = list(dict.fromkeys([*requested_core, *context]))
        tickers = [t for t in requested if t in available]
        if not requested_core:
            tickers = list(self.dataset.arr.tickers)
        if not tickers:
            raise ValueError("No requested tickers are available in the current graph artifact")

        date = as_of_date or self.dataset.arr.dates[-1]
        if date not in self.dataset.arr.dates:
            raise ValueError(
                f"Date {date} is not available. "
                f"Available range: {self.dataset.arr.dates[0]} to {self.dataset.arr.dates[-1]}"
            )

        idx = self.dataset.arr.dates.index(date)
        data = self.dataset[idx]
        model, model_status = self._load_model()
        if model is None:
            pred_return, probs = self._heuristic_predictions(data)
        else:
            infer_data = data.clone()
            if self._scaler is not None:
                infer_data.price = self._scaler.transform_tensor(infer_data.price)
            with torch.no_grad():
                out = model(
                    infer_data.price,
                    infer_data.text,
                    infer_data.text_mask,
                    infer_data.edge_index,
                    infer_data.edge_attr,
                )
            logits = out["logits"] if isinstance(out, dict) else out
            temperature = float((self._calibration or {}).get("temperature", 1.0))
            logits = logits / max(temperature, 1e-6)
            pred_return = (
                out["pred_return"].detach().cpu().numpy()
                if isinstance(out, dict) and "pred_return" in out
                else logits[:, 2].detach().cpu().numpy()
            )
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()

        ticker_to_id = {t: i for i, t in enumerate(self.dataset.arr.tickers)}
        result_tickers = set(requested_core or tickers)
        results = []
        for ticker in [t for t in tickers if t in result_tickers]:
            i = ticker_to_id[ticker]
            p = probs[i]
            signal_idx = int(np.argmax(p))
            signal = ["sell", "hold", "buy"][signal_idx]
            uncertainty = float(max(0.02, np.std(pred_return) if len(pred_return) > 1 else 0.05))
            results.append(
                {
                    "ticker": ticker,
                    "pred_return_30d": float(pred_return[i]),
                    "class_probs": {
                        "sell": float(p[0]),
                        "hold": float(p[1]),
                        "buy": float(p[2]),
                    },
                    "signal": signal,
                    "confidence": float(np.max(p)),
                    "uncertainty_interval": [
                        float(pred_return[i] - uncertainty),
                        float(pred_return[i] + uncertainty),
                    ],
                    "source_freshness": {
                        "price": "artifact_snapshot",
                        "news": "artifact_or_zero_news_mask",
                    },
                    "news_event_count": float(data.text_mask[i].item()),
                    "filing_event_count": 0.0,
                    "graph_neighbors": self._neighbors(data, i),
                    "model_status": model_status,
                }
            )
        return {"as_of_date": date, "results": results, "model_status": model_status}

    def _load_model(self):
        if self._model_status is not None:
            if self._model is None and self.settings.model_required:
                raise ModelBundleError(self._model_status)
            return self._model, self._model_status
        try:
            required_paths, pointer = self._resolve_bundle_paths()
        except PromotionError as exc:
            return self._handle_model_unavailable(f"approved bundle pointer invalid: {exc}")
        path = required_paths["model"]
        missing = [name for name, req_path in required_paths.items() if not req_path.exists()]
        if missing:
            return self._handle_model_unavailable(f"missing required bundle files: {missing}")
        try:
            manifest = ArtifactManifest.load(required_paths["manifest"])
            self._validate_manifest(manifest)
            model = build_model(self.cfg, out_dim=3, dataset=self.dataset)
            state = torch.load(path, map_location="cpu", weights_only=False)
            model.load_state_dict(state)
            model.eval()
            self._scaler = PriceFeatureScaler.load(required_paths["scaler"])
            if self._scaler.feature_names != FEATURE_COLS:
                raise ModelBundleError("scaler feature_names do not match FEATURE_COLS")
            self._calibration = json.loads(
                required_paths["calibration"].read_text(encoding="utf-8")
            )
            self._manifest = manifest
            self._bundle_pointer = pointer
            self._model = model
            self._model_status = "loaded_model"
        except Exception as exc:
            self._logger.warning("model_load_failed", extra={"error": str(exc)})
            return self._handle_model_unavailable(f"model bundle invalid: {exc}")
        return self._model, self._model_status

    def _handle_model_unavailable(self, reason: str):
        self._model = None
        if self.settings.model_required:
            self._model_status = f"model_required_unavailable: {reason}"
            raise ModelBundleError(self._model_status)
        self._model_status = "demo_heuristic"
        return None, self._model_status

    def _validate_manifest(self, manifest: ArtifactManifest) -> None:
        errors = []
        if manifest.feature_names != FEATURE_COLS:
            errors.append("manifest feature_names do not match FEATURE_COLS")
        if manifest.lookback != self.cfg.data.lookback:
            errors.append("manifest lookback does not match config")
        if manifest.forecast_horizon_days != self.cfg.data.forecast_horizon_days:
            errors.append("manifest forecast_horizon_days does not match config")
        if manifest.topk != self.cfg.data.topk:
            errors.append("manifest topk does not match config")
        if manifest.corr_window != self.cfg.data.corr_window:
            errors.append("manifest corr_window does not match config")
        if bool(manifest.use_abs_corr) != bool(self.cfg.data.use_abs_corr):
            errors.append("manifest use_abs_corr does not match config")
        if self.dataset.arr.price.shape[-1] != len(FEATURE_COLS):
            errors.append("dataset feature dimension does not match FEATURE_COLS")
        if self.dataset.arr.future_ret.ndim != 2:
            errors.append("dataset is not a scalar 30-calendar-day label artifact")
        if self.dataset.arr.label_dates is None:
            errors.append("dataset is missing label_dates")
        if errors:
            raise ModelBundleError("; ".join(errors))

    def _resolve_bundle_paths(self) -> tuple[dict[str, Path], BundlePointer | None]:
        pointer_setting = self.settings.bundle_pointer_path
        if pointer_setting:
            pointer_path = Path(pointer_setting)
            if pointer_path.exists():
                pointer = load_bundle_pointer(pointer_path)
                bundle_dir = pointer.resolved_bundle_dir(pointer_path)
                return (
                    {
                        "model": bundle_dir / "model.pt",
                        "scaler": bundle_dir / "scaler.json",
                        "calibration": bundle_dir / "calibration.json",
                        "manifest": bundle_dir / "artifact_manifest.json",
                    },
                    pointer,
                )
        return (
            {
                "model": Path(self.settings.model_path),
                "scaler": Path(self.settings.scaler_path),
                "calibration": Path(self.settings.calibration_path),
                "manifest": Path(self.settings.manifest_path),
            },
            None,
        )

    def _bundle_health(self) -> dict[str, Any]:
        try:
            paths, pointer = self._resolve_bundle_paths()
        except PromotionError as exc:
            return {
                "model_required": self.settings.model_required,
                "bundle_source": "approved_pointer",
                "bundle_status": "incompatible",
                "manifest_compatible": False,
                "pointer_error": str(exc),
            }
        exists = {f"{name}_exists": path.exists() for name, path in paths.items()}
        out: dict[str, Any] = {
            "model_required": self.settings.model_required,
            "bundle_source": "approved_pointer" if pointer is not None else "legacy_paths",
            **exists,
            "bundle_status": "ready" if all(exists.values()) else "missing",
        }
        if pointer is not None:
            out.update(
                {
                    "promotion_decision_id": pointer.decision_id,
                    "bundle_sha256": pointer.bundle_sha256,
                    "promoted_at_utc": pointer.promoted_at_utc,
                    "rollback_available": pointer.previous_bundle_sha256 is not None,
                    "registered_model_name": pointer.registered_model_name,
                    "model_version": pointer.model_version,
                    "promotion_report_id": pointer.promotion_report_id,
                    "release_transition": pointer.transition,
                }
            )
        if all(exists.values()):
            try:
                manifest = ArtifactManifest.load(paths["manifest"])
                self._validate_manifest(manifest)
                out["manifest_compatible"] = True
            except Exception as exc:
                out["manifest_compatible"] = False
                out["bundle_status"] = "incompatible"
                out["manifest_error"] = str(exc)
        else:
            out["manifest_compatible"] = False
        return out

    def _heuristic_predictions(self, data):
        price = data.price.detach().cpu().numpy()
        mom_idx = FEATURE_COLS.index("Mom_20") if "Mom_20" in FEATURE_COLS else 0
        pred_return = np.clip(0.5 * price[:, -1, mom_idx], -0.25, 0.25)
        logits = np.stack([-pred_return, -np.abs(pred_return), pred_return], axis=1) * 10.0
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs = probs / probs.sum(axis=1, keepdims=True)
        return pred_return, probs

    def _neighbors(self, data, node_id: int) -> list[dict[str, str | float]]:
        out: list[dict[str, str | float]] = []
        tickers = self.dataset.arr.tickers
        for k in range(data.edge_index.shape[1]):
            s = int(data.edge_index[0, k])
            d = int(data.edge_index[1, k])
            if s != node_id or d == node_id:
                continue
            attr = data.edge_attr[k].detach().cpu().numpy()
            corr_abs = float(attr[0])
            corr_sign = float(attr[1]) if len(attr) > 1 else 1.0
            out.append(
                {
                    "ticker": tickers[d],
                    "corr_abs": corr_abs,
                    "corr_sign": corr_sign,
                    "corr": corr_abs * corr_sign,
                }
            )
        return sorted(out, key=lambda item: float(item["corr_abs"]), reverse=True)[:5]
