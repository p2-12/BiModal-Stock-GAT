from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ArtifactManifest:
    dataset_version: str
    feature_schema_version: str
    feature_names: list[str]
    lookback: int
    label_rule: str
    forecast_horizon_days: int
    topk: int
    corr_window: int
    use_abs_corr: bool
    scaler_path: str
    thresholds: tuple[float, float] | None
    split_dates: dict[str, list[str]]
    source_versions: dict[str, str]
    model_path: str | None = None
    calibration_path: str | None = None
    thresholds_path: str | None = None
    splits_path: str | None = None
    test_indices_path: str | None = None
    mlflow_run_id: str | None = None
    git_commit: str | None = None
    dataset_shape: dict[str, Any] = field(default_factory=dict)
    ticker_universe: list[str] = field(default_factory=list)
    listing_universe: list[str] = field(default_factory=list)
    challenger_run_id: str | None = None
    gold_snapshot_id: str | None = None
    gold_manifest_sha256: str | None = None
    monitoring_report_id: str | None = None
    monitoring_decision_id: str | None = None
    training_dataset_sha256: str | None = None
    dataset_manifest_sha256: str | None = None
    config_sha256: str | None = None
    environment_lock_sha256: str | None = None
    gold_to_tensor_lineage_verified: bool | None = None
    training_seed: int | None = None
    generated_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.thresholds is not None:
            payload["thresholds"] = list(self.thresholds)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ArtifactManifest":
        thresholds = payload.get("thresholds")
        if thresholds is not None:
            thresholds = (float(thresholds[0]), float(thresholds[1]))
        return cls(
            dataset_version=payload["dataset_version"],
            feature_schema_version=payload["feature_schema_version"],
            feature_names=list(payload["feature_names"]),
            lookback=int(payload["lookback"]),
            label_rule=payload["label_rule"],
            forecast_horizon_days=int(payload["forecast_horizon_days"]),
            topk=int(payload["topk"]),
            corr_window=int(payload["corr_window"]),
            use_abs_corr=bool(payload["use_abs_corr"]),
            scaler_path=payload["scaler_path"],
            thresholds=thresholds,
            split_dates={k: list(v) for k, v in payload.get("split_dates", {}).items()},
            source_versions=dict(payload.get("source_versions", {})),
            model_path=payload.get("model_path"),
            calibration_path=payload.get("calibration_path"),
            thresholds_path=payload.get("thresholds_path"),
            splits_path=payload.get("splits_path"),
            test_indices_path=payload.get("test_indices_path"),
            mlflow_run_id=payload.get("mlflow_run_id"),
            git_commit=payload.get("git_commit"),
            dataset_shape=dict(payload.get("dataset_shape", {})),
            ticker_universe=list(payload.get("ticker_universe", [])),
            listing_universe=list(payload.get("listing_universe", [])),
            challenger_run_id=payload.get("challenger_run_id"),
            gold_snapshot_id=payload.get("gold_snapshot_id"),
            gold_manifest_sha256=payload.get("gold_manifest_sha256"),
            monitoring_report_id=payload.get("monitoring_report_id"),
            monitoring_decision_id=payload.get("monitoring_decision_id"),
            training_dataset_sha256=payload.get("training_dataset_sha256"),
            dataset_manifest_sha256=payload.get("dataset_manifest_sha256"),
            config_sha256=payload.get("config_sha256"),
            environment_lock_sha256=payload.get("environment_lock_sha256"),
            gold_to_tensor_lineage_verified=payload.get("gold_to_tensor_lineage_verified"),
            training_seed=(
                int(payload["training_seed"]) if payload.get("training_seed") is not None else None
            ),
            generated_at_utc=payload.get(
                "generated_at_utc", datetime.now(timezone.utc).isoformat()
            ),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ArtifactManifest":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
