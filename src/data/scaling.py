from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch


@dataclass(frozen=True)
class PriceFeatureScaler:
    feature_names: list[str]
    mean: list[float]
    scale: list[float]

    @classmethod
    def fit(
        cls,
        price: np.ndarray,
        feature_names: list[str],
        mask: np.ndarray | None = None,
    ) -> "PriceFeatureScaler":
        if price.ndim != 4:
            raise ValueError("price must be [T,S,L,F]")
        if price.shape[-1] != len(feature_names):
            raise ValueError(
                f"feature count mismatch: price has {price.shape[-1]}, "
                f"feature_names has {len(feature_names)}"
            )
        values = price.astype(np.float64)
        if mask is not None:
            if mask.shape != price.shape:
                raise ValueError("feature mask must have the same shape as price")
            values = np.where(mask, values, np.nan)
        flat = values.reshape(-1, price.shape[-1])
        mean = np.nanmean(flat, axis=0)
        scale = np.nanstd(flat, axis=0)
        if not np.isfinite(mean).all() or not np.isfinite(scale).all():
            raise ValueError("every feature must have at least one finite training observation")
        scale = np.where(scale < 1e-12, 1.0, scale)
        return cls(
            feature_names=list(feature_names),
            mean=mean.astype(float).tolist(),
            scale=scale.astype(float).tolist(),
        )

    @classmethod
    def fit_dataset(
        cls, dataset: Any, indices: np.ndarray, feature_names: list[str]
    ) -> "PriceFeatureScaler":
        price = dataset.arr.price[np.asarray(indices, dtype=int)]
        mask = None
        if hasattr(dataset.arr, "resolved_price_mask"):
            mask = dataset.arr.resolved_price_mask()[np.asarray(indices, dtype=int)]
        return cls.fit(price, feature_names, mask)

    def _arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.mean, dtype=np.float32), np.asarray(self.scale, dtype=np.float32)

    def transform_np(
        self,
        price: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        mean, scale = self._arrays()
        if price.shape[-1] != len(mean):
            raise ValueError(f"feature count mismatch: expected {len(mean)}, got {price.shape[-1]}")
        transformed = ((price - mean) / scale).astype(np.float32)
        if mask is not None:
            if mask.shape != price.shape:
                raise ValueError("feature mask must have the same shape as price")
            transformed = np.where(mask, transformed, 0.0).astype(np.float32)
        return cast(np.ndarray, transformed)

    def transform_tensor(
        self,
        price: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mean = torch.tensor(self.mean, dtype=price.dtype, device=price.device)
        scale = torch.tensor(self.scale, dtype=price.dtype, device=price.device)
        if price.shape[-1] != mean.numel():
            raise ValueError(
                f"feature count mismatch: expected {mean.numel()}, got {price.shape[-1]}"
            )
        transformed = (price - mean) / scale
        if mask is not None:
            if mask.shape != price.shape:
                raise ValueError("feature mask must have the same shape as price")
            transformed = torch.where(mask.bool(), transformed, torch.zeros_like(transformed))
        return transformed

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PriceFeatureScaler":
        return cls(
            feature_names=list(payload["feature_names"]),
            mean=[float(v) for v in payload["mean"]],
            scale=[float(v) for v in payload["scale"]],
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PriceFeatureScaler":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
