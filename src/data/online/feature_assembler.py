from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from ..graph_dataset import GraphArrays, GraphSnapshotDataset
from ..graph_utils import corr_graph_topk
from ..news import NewsAggregator
from ..price_features import FEATURE_COLS, compute_regime_features, engineer_features
from .filings import SecEdgarFilingProvider
from .market_data import MarketDataClient


class TrainingServingSkewError(RuntimeError):
    pass


class OnlineFeatureAssembler:
    def __init__(
        self,
        market_client: MarketDataClient,
        news_aggregator: NewsAggregator,
        filing_provider: SecEdgarFilingProvider | None = None,
    ):
        self.market_client = market_client
        self.news_aggregator = news_aggregator
        self.filing_provider = filing_provider

    def assemble(
        self, ticker: str, now_utc: dt.datetime, lookback_days: int = 200
    ) -> dict[str, float]:
        start_utc = now_utc - dt.timedelta(days=lookback_days)
        bars = self.market_client.fetch_with_failover(ticker, start_utc, now_utc)
        if not bars:
            raise RuntimeError(f"no market bars returned for {ticker}")

        df = (
            pd.DataFrame(
                [
                    {
                        "Date": b.timestamp_utc,
                        "Open": b.open,
                        "High": b.high,
                        "Low": b.low,
                        "Close": b.close,
                        "Volume": b.volume,
                    }
                    for b in bars
                ]
            )
            .set_index("Date")
            .sort_index()
        )

        feat = engineer_features(df)
        latest = feat.iloc[-1]
        self._enforce_parity(latest)

        news = self.news_aggregator.fetch_filtered(
            [ticker], now_utc - dt.timedelta(days=3), now_utc
        )
        return {
            **{k: float(latest[k]) for k in FEATURE_COLS if k in latest.index},
            "news_count_3d": float(len(news)),
        }

    def _enforce_parity(self, latest: pd.Series) -> None:
        missing = [col for col in FEATURE_COLS if col not in latest.index]
        if missing:
            raise TrainingServingSkewError(f"missing features at serving time: {missing}")
        vals = latest[FEATURE_COLS].astype(float).to_numpy()
        if np.isnan(vals).any() or np.isinf(vals).any():
            raise TrainingServingSkewError("serving features contain NaN/Inf")

    def assemble_graph(
        self,
        tickers: list[str],
        as_of_date: str | None,
        lookback: int,
        corr_window: int,
        topk: int,
        use_abs_corr: bool,
        market_proxy_ticker: str = "SPY",
        price_lookback_days: int = 220,
        news_lookback_days: int = 7,
        filings_lookback_days: int = 30,
    ) -> tuple[object, dict[str, dict[str, float]]]:
        as_of = (
            pd.Timestamp(as_of_date, tz="UTC").to_pydatetime()
            if as_of_date
            else dt.datetime.now(dt.timezone.utc)
        )
        start = as_of - dt.timedelta(days=price_lookback_days)
        unique_tickers = list(dict.fromkeys(tickers))
        price_frames = {}
        for ticker in [*unique_tickers, market_proxy_ticker]:
            bars = self.market_client.fetch_with_failover(ticker, start, as_of)
            if not bars:
                continue
            frame = pd.DataFrame(
                [
                    {
                        "Date": b.timestamp_utc,
                        "Open": b.open,
                        "High": b.high,
                        "Low": b.low,
                        "Close": b.close,
                        "Volume": b.volume,
                    }
                    for b in bars
                ]
            ).set_index("Date")
            frame.index = pd.to_datetime(frame.index).tz_localize(None)
            price_frames[ticker] = frame.sort_index()

        if market_proxy_ticker in price_frames:
            regime = compute_regime_features(price_frames[market_proxy_ticker])
        else:
            closes = [f["Close"].rename(t) for t, f in price_frames.items() if "Close" in f]
            if not closes:
                raise RuntimeError("no market data available for graph assembly")
            proxy_close = pd.concat(closes, axis=1).mean(axis=1)
            proxy = pd.DataFrame(
                {
                    "Open": proxy_close,
                    "High": proxy_close,
                    "Low": proxy_close,
                    "Close": proxy_close,
                    "Volume": 0.0,
                },
                index=proxy_close.index,
            )
            regime = compute_regime_features(proxy)

        feats = {}
        metadata = {}
        news_start = as_of - dt.timedelta(days=news_lookback_days)
        filing_start = as_of - dt.timedelta(days=filings_lookback_days)
        for ticker in unique_tickers:
            if ticker not in price_frames:
                continue
            feat = engineer_features(price_frames[ticker], regime_df=regime)
            if len(feat) < lookback:
                continue
            feats[ticker] = feat.iloc[-lookback:]
            news = self.news_aggregator.fetch_filtered([ticker], news_start, as_of)
            filings = (
                self.filing_provider.fetch_filings(ticker, filing_start, as_of)
                if self.filing_provider is not None
                else []
            )
            metadata[ticker] = {
                "news_event_count": float(len(news)),
                "filing_event_count": float(len(filings)),
                "price_bar_count": float(len(price_frames[ticker])),
            }

        if not feats:
            raise RuntimeError("no tickers had enough history for graph assembly")

        tickers_used = list(feats)
        price_arr = np.stack(
            [feats[t][FEATURE_COLS].to_numpy(np.float32) for t in tickers_used], axis=0
        )
        text_arr = np.zeros((len(tickers_used), 768), dtype=np.float32)
        mask = np.array(
            [metadata[t]["news_event_count"] > 0 for t in tickers_used], dtype=bool
        )
        returns_window = price_arr[:, -min(corr_window, lookback) :, 0]
        edge_index, edge_attr = corr_graph_topk(
            returns_window, topk=topk, use_abs=use_abs_corr
        )
        arrays = GraphArrays(
            price=price_arr[None, ...],
            text=text_arr[None, ...],
            text_mask=mask[None, ...],
            future_ret=np.zeros((1, len(tickers_used)), dtype=np.float32),
            dates=[pd.Timestamp(as_of).strftime("%Y-%m-%d")],
            tickers=tickers_used,
        )
        data = GraphSnapshotDataset(arrays, topk=topk, corr_window=corr_window)[0]
        data.edge_index = edge_index
        data.edge_attr = edge_attr
        return data, metadata
