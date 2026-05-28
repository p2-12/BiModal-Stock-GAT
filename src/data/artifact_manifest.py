from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import json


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
    generated_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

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
            generated_at_utc=payload["generated_at_utc"],
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ArtifactManifest":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
