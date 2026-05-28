import numpy as np

from app.backend.service import AppService, AppSettings
from src.data.graph_dataset import GraphArrays, save_graph_arrays
from src.data.price_features import FEATURE_COLS


def test_portfolio_prediction_runs_from_cached_fixture(tmp_path):
    rng = np.random.default_rng(7)
    arrays = GraphArrays(
        price=rng.normal(size=(3, 2, 60, len(FEATURE_COLS))).astype(np.float32),
        text=np.zeros((3, 2, 768), dtype=np.float32),
        text_mask=np.zeros((3, 2), dtype=bool),
        future_ret=rng.normal(scale=0.03, size=(3, 2)).astype(np.float32),
        dates=["2025-01-03", "2025-01-10", "2025-01-17"],
        tickers=["AAPL", "MSFT"],
    )
    path = tmp_path / "graph_arrays.npz"
    save_graph_arrays(path, arrays)
    svc = AppService(
        AppSettings(
            dataset_path=str(path),
            model_path=str(tmp_path / "missing_model.pt"),
            scaler_path=str(tmp_path / "missing_scaler.json"),
            mlflow_tracking_uri=f"file:{tmp_path / 'mlruns'}",
        )
    )
    out = svc.predict_portfolio(
        "2025-01-17",
        portfolio_positions=[type("Position", (), {"ticker": "AAPL"})()],
        candidate_tickers=["MSFT"],
    )
    assert len(out["results"]) == 2
    for row in out["results"]:
        assert abs(sum(row["class_probs"].values()) - 1.0) < 1e-6
        assert row["uncertainty_interval"][0] < row["uncertainty_interval"][1]
