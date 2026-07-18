import numpy as np
import pandas as pd

from src.data import build_arrays
from src.data.price_features import FEATURE_COLS, compute_regime_features, engineer_features
from src.marketreason.data.sessions import label_session


def _ohlcv(index: pd.DatetimeIndex) -> pd.DataFrame:
    close = np.linspace(100.0, 180.0, len(index))
    return pd.DataFrame(
        {
            "Open": close - 0.5,
            "High": close + 1.0,
            "Low": close - 1.0,
            "Close": close,
            "Volume": np.linspace(1_000_000.0, 1_500_000.0, len(index)),
        },
        index=index,
    )


def test_leading_missing_prices_are_not_backfilled_from_future_sessions():
    dates = pd.date_range("2025-01-02", periods=220, freq="B")
    prices = _ohlcv(dates)
    prices.loc[dates[:5], ["Open", "High", "Low", "Close"]] = np.nan
    regime = pd.DataFrame(0.0, index=dates, columns=FEATURE_COLS[-4:])

    features = engineer_features(prices, regime_df=regime)
    complete_regime = compute_regime_features(prices).dropna()

    assert features.index.min() >= dates[65]
    assert complete_regime.index.min() >= dates[130]


def test_calendar_day_label_uses_exact_xnys_session(monkeypatch):
    dates = pd.date_range("2025-05-01", "2025-08-29", freq="B")
    feature_frame = pd.DataFrame(index=dates)
    feature_frame["Close"] = np.linspace(100.0, 140.0, len(dates))
    for column in FEATURE_COLS:
        feature_frame[column] = 0.01

    monkeypatch.setattr(
        build_arrays,
        "build_aligned_feature_panel",
        lambda *_args, **_kwargs: (dates, {"AAPL": feature_frame}),
    )
    arrays = build_arrays.build_graph_arrays(
        tickers=["AAPL"],
        start="2025-05-01",
        end="2025-08-29",
        lookback=5,
        horizon=30,
        stride=1,
        use_text=False,
        forecast_horizon_days=30,
    )

    position = arrays.dates.index("2025-06-04")
    assert label_session("2025-06-04", 30) == pd.Timestamp("2025-07-07")
    assert arrays.label_dates[position] == "2025-07-07"


def test_missing_expected_label_session_does_not_advance_to_later_data(monkeypatch):
    dates = pd.date_range("2025-05-01", "2025-08-29", freq="B").drop(pd.Timestamp("2025-07-07"))
    feature_frame = pd.DataFrame(index=dates)
    feature_frame["Close"] = np.linspace(100.0, 140.0, len(dates))
    for column in FEATURE_COLS:
        feature_frame[column] = 0.01

    monkeypatch.setattr(
        build_arrays,
        "build_aligned_feature_panel",
        lambda *_args, **_kwargs: (dates, {"AAPL": feature_frame}),
    )
    arrays = build_arrays.build_graph_arrays(
        tickers=["AAPL"],
        start="2025-05-01",
        end="2025-08-29",
        lookback=5,
        horizon=30,
        stride=1,
        use_text=False,
        forecast_horizon_days=30,
    )

    assert "2025-06-04" not in arrays.dates
