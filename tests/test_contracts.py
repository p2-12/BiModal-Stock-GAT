import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.data import build_arrays
from src.data.graph_dataset import GraphArrays, GraphSnapshotDataset
from src.data.price_features import FEATURE_COLS
from src.data.scaling import PriceFeatureScaler
from src.pipeline.common import build_model
from src.train.trainer import make_time_splits


def _arrays():
    rng = np.random.default_rng(42)
    return GraphArrays(
        price=rng.normal(size=(12, 3, 10, len(FEATURE_COLS))).astype(np.float32),
        text=np.zeros((12, 3, 768), dtype=np.float32),
        text_mask=np.zeros((12, 3), dtype=bool),
        future_ret=rng.normal(scale=0.03, size=(12, 3)).astype(np.float32),
        dates=[f"2025-01-{i + 1:02d}" for i in range(12)],
        tickers=["AAPL", "MSFT", "NVDA"],
        label_dates=[f"2025-02-{i + 1:02d}" for i in range(12)],
    )


def test_model_price_dim_matches_feature_contract():
    cfg = load_config("configs")
    dataset = GraphSnapshotDataset(_arrays(), topk=2, corr_window=5)
    model = build_model(cfg, out_dim=3, dataset=dataset)
    data = dataset[0]
    out = model(data.price, data.text, data.text_mask, data.edge_index, data.edge_attr)
    assert data.price.shape[-1] == len(FEATURE_COLS)
    assert set(out) == {"logits", "pred_return"}
    assert out["logits"].shape == (3, 3)
    assert out["pred_return"].shape == (3,)


def test_scaler_roundtrip_preserves_feature_order(tmp_path):
    arrays = _arrays()
    scaler = PriceFeatureScaler.fit(arrays.price, FEATURE_COLS)
    path = tmp_path / "scaler.json"
    scaler.save(path)
    loaded = PriceFeatureScaler.load(path)
    transformed = loaded.transform_tensor(torch.tensor(arrays.price[0]))
    assert loaded.feature_names == FEATURE_COLS
    assert transformed.shape[-1] == len(FEATURE_COLS)


def test_embargo_splits_drop_boundary_windows():
    dates = [d.strftime("%Y-%m-%d") for d in pd.date_range("2025-01-01", periods=60)]
    train, val, test = make_time_splits(60, dates=dates, embargo_days=3)
    assert max(train) < min(val)
    assert max(val) < min(test)
    assert np.datetime64(dates[min(val)]) > np.datetime64(dates[max(train)]) + np.timedelta64(
        3, "D"
    )


def test_calendar_day_label_maps_to_first_available_trading_date(monkeypatch):
    dates = pd.date_range("2025-01-01", periods=80, freq="B")
    feature_frame = pd.DataFrame(index=dates)
    feature_frame["Close"] = np.linspace(100.0, 140.0, len(dates))
    for col in FEATURE_COLS:
        feature_frame[col] = 0.01

    def fake_panel(*_args, **_kwargs):
        return dates, {"AAPL": feature_frame}

    monkeypatch.setattr(build_arrays, "build_aligned_feature_panel", fake_panel)
    arrays = build_arrays.build_graph_arrays(
        tickers=["AAPL"],
        start="2025-01-01",
        end="2025-04-30",
        lookback=5,
        horizon=30,
        stride=10,
        use_text=False,
        forecast_horizon_days=30,
    )
    first_snapshot = pd.Timestamp(arrays.dates[0])
    target = pd.Timestamp(arrays.label_dates[0])
    assert target >= first_snapshot + pd.Timedelta(30, unit="D")
    assert arrays.future_ret.ndim == 2
