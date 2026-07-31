from __future__ import annotations

import argparse
import json
from dataclasses import asdict, is_dataclass
from datetime import timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from marketreason.config import Capability, MarketReasonSettings, require_capability
from marketreason.providers.http import ProviderHttpPolicy, get_json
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
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, str | int | None] | None = None,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = get_json(
        client,
        url,
        params=params,
        headers=headers,
        policy=ProviderHttpPolicy(),
    )
    return payload


def _sec_company_tickers(client: httpx.Client, user_agent: str) -> dict[str, Any]:
    return _get_json(
        client,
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
    parser.add_argument("--filing-lookback-days", type=int, default=30)
    parser.add_argument("--output-dir", default="artifacts/provider_cache")
    parser.add_argument("--include-alpha-prices", action="store_true")
    parser.add_argument("--include-sec", action="store_true")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Explicitly permit price/SEC HTTP requests after configuration validation.",
    )
    args = parser.parse_args()

    tickers = _split_tickers(args.tickers)
    if not tickers:
        raise SystemExit("--tickers must contain at least one ticker")
    if not args.include_alpha_prices and not args.include_sec:
        raise SystemExit("select --include-alpha-prices and/or --include-sec")
    if not args.live:
        raise SystemExit("network access is disabled; rerun with --live after config_doctor passes")

    settings = MarketReasonSettings()
    if args.include_alpha_prices:
        require_capability(Capability.ALPHA_VANTAGE_PRICES, settings)
    if args.include_sec:
        require_capability(Capability.SEC_EDGAR, settings)
    alpha_key = (
        settings.alpha_vantage_api_key.get_secret_value()
        if settings.alpha_vantage_api_key is not None
        else None
    )
    sec_user_agent = settings.sec_user_agent

    as_of = pd.Timestamp(args.as_of, tz="UTC").to_pydatetime()
    price_start = as_of - timedelta(days=args.price_lookback_days)
    filing_start = as_of - timedelta(days=args.filing_lookback_days)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "tickers": tickers,
        "as_of": args.as_of,
        "output_dir": str(output_dir),
        "providers": {
            "alpha_vantage_prices": args.include_alpha_prices,
            "sec_edgar": args.include_sec,
            "news": False,
        },
        "decision_gates": {"news": "D-017"},
        "files": {},
    }

    with httpx.Client(follow_redirects=True) as client:
        company_tickers = None
        if args.include_sec:
            company_tickers = _sec_company_tickers(client, sec_user_agent or "")
            _write_json(output_dir / "raw_sec_company_tickers.json", company_tickers)

        for ticker in tickers:
            normalized: dict[str, Any] = {
                "ticker": ticker,
                "price_bars": [],
                "filing_events": [],
            }

            if args.include_alpha_prices:
                daily_payload = _get_json(
                    client,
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

            if args.include_sec and company_tickers is not None:
                cik = _ticker_to_cik(ticker, company_tickers)
                if cik is not None:
                    sec_payload = _get_json(
                        client,
                        f"https://data.sec.gov/submissions/CIK{cik:010d}.json",
                        headers={"User-Agent": sec_user_agent or ""},
                    )
                    sec_path = output_dir / f"raw_sec_submissions_{ticker}.json"
                    _write_json(sec_path, sec_payload)
                    normalized["filing_events"] = parse_sec_submissions_payload(
                        ticker, sec_payload, filing_start, as_of
                    )

            normalized_path = output_dir / f"normalized_{ticker}.json"
            _write_json(normalized_path, normalized)
            manifest["files"][ticker] = str(normalized_path)

    manifest["generated_at_utc"] = pd.Timestamp.now(tz=timezone.utc).isoformat()
    _write_json(output_dir / "source_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
