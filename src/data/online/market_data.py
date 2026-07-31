from __future__ import annotations

import datetime as dt
import time
from io import StringIO
from typing import Iterable, Protocol

import pandas as pd
import requests

from marketreason.config import ConfigurationError, MarketReasonSettings

from ..contracts.schemas import OhlcvBar, QualityFlag
from ..contracts.validation import validate_ohlcv_bar


class MarketDataProvider(Protocol):
    name: str

    def fetch_bars(
        self, ticker: str, start_utc: dt.datetime, end_utc: dt.datetime
    ) -> list[OhlcvBar]: ...


class AlphaVantageDailyProvider:
    name = "alpha_vantage_daily"

    def __init__(self, api_key: str | None = None, outputsize: str = "compact"):
        self.api_key = api_key
        self.outputsize = outputsize

    def fetch_bars(
        self, ticker: str, start_utc: dt.datetime, end_utc: dt.datetime
    ) -> list[OhlcvBar]:
        if not self.api_key:
            raise ConfigurationError(
                "alpha-vantage-prices is not configured; missing ALPHA_VANTAGE_API_KEY"
            )
        resp = requests.get(
            "https://www.alphavantage.co/query",
            params={
                "function": "TIME_SERIES_DAILY",
                "symbol": ticker,
                "outputsize": self.outputsize,
                "apikey": self.api_key,
            },
            timeout=30,
        )
        resp.raise_for_status()
        return parse_alpha_vantage_daily_payload(
            ticker, resp.json(), start_utc, end_utc, source=self.name
        )


class StooqDailyProvider:
    name = "stooq_daily"

    def __init__(self, api_key: str | None = None):
        configured = MarketReasonSettings().stooq_api_key
        self.api_key = api_key or (
            configured.get_secret_value() if configured is not None else None
        )

    def fetch_bars(
        self, ticker: str, start_utc: dt.datetime, end_utc: dt.datetime
    ) -> list[OhlcvBar]:
        symbol = ticker.lower() if "." in ticker else f"{ticker.lower()}.us"
        params = {
            "s": symbol,
            "d1": pd.Timestamp(start_utc).strftime("%Y%m%d"),
            "d2": pd.Timestamp(end_utc).strftime("%Y%m%d"),
            "i": "d",
        }
        if self.api_key:
            params["apikey"] = self.api_key
        resp = requests.get(
            "https://stooq.com/q/d/l/",
            params=params,
            timeout=30,
        )
        resp.raise_for_status()
        if "Get your apikey" in resp.text:
            raise RuntimeError("Stooq CSV download requires STOOQ_API_KEY")
        df = pd.read_csv(StringIO(resp.text))
        if df.empty or "Date" not in df.columns:
            return []
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date").sort_index()
        return _frame_to_bars(ticker, df, self.name, confidence=0.8)


def parse_alpha_vantage_daily_payload(
    ticker: str,
    payload: dict,
    start_utc: dt.datetime,
    end_utc: dt.datetime,
    source: str = AlphaVantageDailyProvider.name,
) -> list[OhlcvBar]:
    rows = payload.get("Time Series (Daily)", {})
    df = pd.DataFrame.from_dict(rows, orient="index").rename(
        columns={
            "1. open": "Open",
            "2. high": "High",
            "3. low": "Low",
            "4. close": "Close",
            "5. volume": "Volume",
        }
    )
    if df.empty:
        return []
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    start = pd.Timestamp(start_utc).tz_localize(None)
    end = pd.Timestamp(end_utc).tz_localize(None)
    df = df[(df.index >= start) & (df.index <= end)]
    df = df.astype(float)
    return _frame_to_bars(ticker, df, source, confidence=0.9)


def _frame_to_bars(ticker: str, df: pd.DataFrame, source: str, confidence: float) -> list[OhlcvBar]:
    events: list[OhlcvBar] = []
    for idx, row in df.iterrows():
        bar = OhlcvBar(
            ticker=ticker,
            timestamp_utc=pd.Timestamp(idx).to_pydatetime(),
            open=float(row["Open"]),
            high=float(row["High"]),
            low=float(row["Low"]),
            close=float(row["Close"]),
            volume=float(row["Volume"]),
            source=source,
            ingestion_time_utc=dt.datetime.now(dt.timezone.utc),
            confidence=confidence,
            quality_flag=QualityFlag.VERIFIED,
        )
        events.append(validate_ohlcv_bar(bar))
    return events


class MarketDataClient:
    def __init__(
        self,
        providers: list[MarketDataProvider],
        max_retries: int = 3,
        rate_limit_seconds: float = 0.2,
    ):
        self.providers = providers
        self.max_retries = max_retries
        self.rate_limit_seconds = rate_limit_seconds

    def fetch_with_failover(
        self, ticker: str, start_utc: dt.datetime, end_utc: dt.datetime
    ) -> list[OhlcvBar]:
        last_error = None
        for provider in self.providers:
            for _ in range(self.max_retries):
                try:
                    out = provider.fetch_bars(ticker, start_utc, end_utc)
                    if out:
                        return out
                except Exception as exc:  # noqa: PERF203
                    last_error = exc
                time.sleep(self.rate_limit_seconds)
        if last_error:
            raise RuntimeError(f"all providers failed for {ticker}") from last_error
        return []

    def backfill(
        self, tickers: Iterable[str], start_utc: dt.datetime, end_utc: dt.datetime
    ) -> dict[str, list[OhlcvBar]]:
        return {ticker: self.fetch_with_failover(ticker, start_utc, end_utc) for ticker in tickers}
