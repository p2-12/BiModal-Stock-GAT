from __future__ import annotations

import subprocess
from pathlib import Path

import torch

from src.data.price_features import FEATURE_COLS
from src.models.corr_gat import CorrWeightedGAT
from src.models.encoders import PriceLSTMEncoder, TextProjector
from src.models.fusion import GatedFusion


def current_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def infer_price_feature_dim(dataset=None) -> int:
    if dataset is not None and hasattr(dataset, "arr"):
        return int(dataset.arr.price.shape[-1])
    return len(FEATURE_COLS)


def build_model(cfg, out_dim: int, dataset=None, price_feat_dim: int | None = None):
    in_dim = int(price_feat_dim or infer_price_feature_dim(dataset))
    price = PriceLSTMEncoder(in_dim, cfg.model.price_hidden, cfg.model.dropout)
    text = TextProjector(cfg.model.text_dim, cfg.model.fusion_dim, cfg.model.dropout)
    fusion = GatedFusion(cfg.model.fusion_dim, cfg.model.dropout)
    return CorrWeightedGAT(
        price_encoder=price,
        text_proj=text,
        fusion=fusion,
        fusion_dim=cfg.model.fusion_dim,
        gat_hidden=cfg.model.gat_hidden,
        gat_heads=cfg.model.gat_heads,
        gat_layers=cfg.model.gat_layers,
        edge_attr_dim=cfg.model.edge_attr_dim,
        dropout=cfg.model.dropout,
        out_dim=out_dim,
        dual_head=cfg.model.dual_head or cfg.train.task == "dual",
    )


def load_dataset(path: str | Path):
    try:
        return torch.load(Path(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(Path(path), map_location="cpu")
