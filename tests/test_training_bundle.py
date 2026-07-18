import sys

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.graph_dataset import GraphArrays, GraphSnapshotDataset
from src.data.price_features import FEATURE_COLS
from src.pipeline.train import main as train_main


def _write_config(config_dir, tracking_db):
    config_dir.mkdir()
    (config_dir / "data.yaml").write_text(
        "\n".join(
            [
                "lookback: 60",
                "horizon: 30",
                "forecast_horizon_days: 30",
                "embargo_days: 30",
                "stride: 5",
                "corr_window: 10",
                "topk: 2",
                "use_abs_corr: true",
                "min_history: 220",
                "price_source: stooq",
                "market_proxy_ticker: SPY",
                "context_universe: [SPY, QQQ, DIA]",
                "dataset_version: test",
                "feature_schema_version: test",
                "label_mode: std",
                "threshold_k: 0.5",
            ]
        ),
        encoding="utf-8",
    )
    (config_dir / "model.yaml").write_text(
        "\n".join(
            [
                f"price_feat_dim: {len(FEATURE_COLS)}",
                "price_hidden: 8",
                "text_dim: 768",
                "fusion_dim: 8",
                "gat_hidden: 8",
                "gat_heads: 2",
                "gat_layers: 1",
                "dropout: 0.0",
                "edge_attr_dim: 2",
                "dual_head: true",
            ]
        ),
        encoding="utf-8",
    )
    (config_dir / "train.yaml").write_text(
        "\n".join(
            [
                "seed: 42",
                "lr: 0.001",
                "weight_decay: 0.0",
                "batch_size: 4",
                "epochs: 1",
                "patience: 1",
                "task: dual",
                "regression_loss_weight: 0.2",
                "experiment_name: test-bundle",
                f"mlflow_tracking_uri: sqlite:///{tracking_db}",
                "run_name: test",
            ]
        ),
        encoding="utf-8",
    )


def test_training_pipeline_saves_complete_local_bundle(tmp_path, monkeypatch):
    rng = np.random.default_rng(123)
    arrays = GraphArrays(
        price=rng.normal(size=(80, 3, 60, len(FEATURE_COLS))).astype(np.float32),
        text=np.zeros((80, 3, 768), dtype=np.float32),
        text_mask=np.zeros((80, 3), dtype=bool),
        future_ret=rng.normal(scale=0.03, size=(80, 3)).astype(np.float32),
        dates=pd.date_range("2025-01-01", periods=80, freq="5D").strftime("%Y-%m-%d").tolist(),
        tickers=["AAPL", "MSFT", "NVDA"],
        label_dates=pd.date_range("2025-02-01", periods=80, freq="5D")
        .strftime("%Y-%m-%d")
        .tolist(),
    )
    config_dir = tmp_path / "configs"
    dataset_path = tmp_path / "graph_dataset.pt"
    output_dir = tmp_path / "bundle"
    _write_config(config_dir, tmp_path / "mlflow.db")
    dataset = GraphSnapshotDataset(arrays, topk=2, corr_window=10)
    torch.save(dataset, dataset_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--config-dir",
            str(config_dir),
            "--dataset",
            str(dataset_path),
            "--output-dir",
            str(output_dir),
        ],
    )
    train_main()

    required = [
        "model.pt",
        "scaler.json",
        "thresholds.json",
        "calibration.json",
        "splits.json",
        "test_indices.json",
        "artifact_manifest.json",
        "baseline_metrics.json",
    ]
    for name in required:
        assert (output_dir / name).exists()


def test_training_pipeline_rejects_direct_publication(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["train", "--dataset", "unused.pt", "--publish-current"],
    )

    with pytest.raises(SystemExit) as exc_info:
        train_main()

    assert exc_info.value.code == 2
    assert "direct publication from training is disabled by D-020" in capsys.readouterr().err
