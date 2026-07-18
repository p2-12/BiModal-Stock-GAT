from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, is_dataclass
from datetime import timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.data.news import parse_alpha_vantage_news_payload, parse_gdelt_doc_payload
from src.data.online.filings import parse_sec_submissions_payload
from src.data.online.market_data import parse_alpha_vantage_daily_payload


def _split_tickers(raw: str) -> list[str]:
    return list(dict.fromkeys(t.strip().upper() for t in raw.split(",") if t.strip()))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _json_default(value: Any) -> Any:
    if not isinstance(value, type) and is_dataclass(value):
        return asdict(value)
    if hasattr(value, "value"):
        return value.value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _get_json(
    url: str,
    *,
    params: dict[str, str | int | None] | None = None,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    resp = requests.get(url, params=params, headers=headers, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object from {url}, got {type(payload).__name__}")
    return payload


def _sec_company_tickers(user_agent: str) -> dict[str, Any]:
    return _get_json(
        "https://www.sec.gov/files/company_tickers.json",
        headers={"User-Agent": user_agent},
    )


def _ticker_to_cik(ticker: str, company_tickers: dict[str, Any]) -> int | None:
    ticker = ticker.upper()
    for row in company_tickers.values():
        if str(row.get("ticker", "")).upper() == ticker:
            return int(row["cik_str"])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch raw provider payloads and normalized replay fixtures."
    )
    parser.add_argument("--tickers", required=True)
    parser.add_argument("--as-of", required=True)
    parser.add_argument("--price-lookback-days", type=int, default=100)
    parser.add_argument("--news-lookback-days", type=int, default=7)
    parser.add_argument("--filing-lookback-days", type=int, default=30)
    parser.add_argument("--output-dir", default="artifacts/provider_cache")
    parser.add_argument("--skip-alpha", action="store_true")
    parser.add_argument("--skip-sec", action="store_true")
    parser.add_argument("--skip-gdelt", action="store_true")
    args = parser.parse_args()

    tickers = _split_tickers(args.tickers)
    if not tickers:
        raise SystemExit("--tickers must contain at least one ticker")

    alpha_key = os.getenv("ALPHA_VANTAGE_API_KEY")
    sec_user_agent = os.getenv("SEC_USER_AGENT")
    if not args.skip_alpha and not alpha_key:
        raise SystemExit("ALPHA_VANTAGE_API_KEY is required unless --skip-alpha is used")
    if not args.skip_sec and not sec_user_agent:
        raise SystemExit("SEC_USER_AGENT is required unless --skip-sec is used")

    as_of = pd.Timestamp(args.as_of, tz="UTC").to_pydatetime()
    price_start = as_of - pd.Timedelta(days=args.price_lookback_days).to_pytimedelta()
    news_start = as_of - pd.Timedelta(days=args.news_lookback_days).to_pytimedelta()
    filing_start = as_of - pd.Timedelta(days=args.filing_lookback_days).to_pytimedelta()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    company_tickers = None
    if not args.skip_sec:
        company_tickers = _sec_company_tickers(sec_user_agent or "")
        _write_json(output_dir / "raw_sec_company_tickers.json", company_tickers)

    manifest: dict[str, Any] = {
        "tickers": tickers,
        "as_of": args.as_of,
        "output_dir": str(output_dir),
        "providers": {
            "alpha_vantage": not args.skip_alpha,
            "sec_edgar": not args.skip_sec,
            "gdelt": not args.skip_gdelt,
        },
        "files": {},
    }

    for ticker in tickers:
        normalized: dict[str, Any] = {
            "ticker": ticker,
            "price_bars": [],
            "news_events": [],
            "filing_events": [],
        }

        if not args.skip_alpha:
            daily_payload = _get_json(
                "https://www.alphavantage.co/query",
                params={
                    "function": "TIME_SERIES_DAILY",
                    "symbol": ticker,
                    "outputsize": "compact",
                    "apikey": alpha_key,
                },
            )
            daily_path = output_dir / f"raw_alpha_vantage_daily_{ticker}.json"
            _write_json(daily_path, daily_payload)
            normalized["price_bars"] = parse_alpha_vantage_daily_payload(
                ticker, daily_payload, price_start, as_of
            )

            news_payload = _get_json(
                "https://www.alphavantage.co/query",
                params={
                    "function": "NEWS_SENTIMENT",
                    "tickers": ticker,
                    "time_from": pd.Timestamp(news_start).strftime("%Y%m%dT%H%M"),
                    "time_to": pd.Timestamp(as_of).strftime("%Y%m%dT%H%M"),
                    "limit": 200,
                    "apikey": alpha_key,
                },
            )
            news_path = output_dir / f"raw_alpha_vantage_news_{ticker}.json"
            _write_json(news_path, news_payload)
            normalized["news_events"].extend(parse_alpha_vantage_news_payload(ticker, news_payload))

        if not args.skip_sec and company_tickers is not None:
            cik = _ticker_to_cik(ticker, company_tickers)
            if cik is not None:
                sec_payload = _get_json(
                    f"https://data.sec.gov/submissions/CIK{cik:010d}.json",
                    headers={"User-Agent": sec_user_agent or ""},
                )
                sec_path = output_dir / f"raw_sec_submissions_{ticker}.json"
                _write_json(sec_path, sec_payload)
                normalized["filing_events"] = parse_sec_submissions_payload(
                    ticker, sec_payload, filing_start, as_of
                )

        if not args.skip_gdelt:
            gdelt_payload = _get_json(
                "https://api.gdeltproject.org/api/v2/doc/doc",
                params={
                    "query": f'"{ticker}" stock',
                    "mode": "artlist",
                    "format": "json",
                    "maxrecords": 75,
                    "startdatetime": pd.Timestamp(news_start).strftime("%Y%m%d%H%M%S"),
                    "enddatetime": pd.Timestamp(as_of).strftime("%Y%m%d%H%M%S"),
                },
            )
            gdelt_path = output_dir / f"raw_gdelt_{ticker}.json"
            _write_json(gdelt_path, gdelt_payload)
            normalized["news_events"].extend(parse_gdelt_doc_payload(ticker, gdelt_payload))

        normalized_path = output_dir / f"normalized_{ticker}.json"
        _write_json(normalized_path, normalized)
        manifest["files"][ticker] = str(normalized_path)

    manifest["generated_at_utc"] = pd.Timestamp.now(tz=timezone.utc).isoformat()
    _write_json(output_dir / "source_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
