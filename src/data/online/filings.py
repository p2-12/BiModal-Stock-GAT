from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import pandas as pd
import requests

from marketreason.config import ConfigurationError


@dataclass(frozen=True)
class FilingEvent:
    ticker: str
    form: str
    filed_at: dt.datetime
    accession_number: str
    source: str = "sec_edgar"


class SecEdgarFilingProvider:
    name = "sec_edgar"

    def __init__(self, user_agent: str):
        self.user_agent = user_agent

    def fetch_filings(
        self, ticker: str, start_utc: dt.datetime, end_utc: dt.datetime
    ) -> list[FilingEvent]:
        if not self.user_agent:
            raise ConfigurationError("sec-edgar is not configured; missing SEC_USER_AGENT")
        cik = self._ticker_to_cik(ticker)
        if cik is None:
            return []
        resp = requests.get(
            f"https://data.sec.gov/submissions/CIK{cik:010d}.json",
            headers={"User-Agent": self.user_agent},
            timeout=30,
        )
        resp.raise_for_status()
        return parse_sec_submissions_payload(ticker, resp.json(), start_utc, end_utc)

    def _ticker_to_cik(self, ticker: str) -> int | None:
        resp = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers={"User-Agent": self.user_agent},
            timeout=30,
        )
        resp.raise_for_status()
        t = ticker.upper()
        for row in resp.json().values():
            if str(row.get("ticker", "")).upper() == t:
                return int(row["cik_str"])
        return None


def parse_sec_submissions_payload(
    ticker: str,
    payload: dict,
    start_utc: dt.datetime,
    end_utc: dt.datetime,
) -> list[FilingEvent]:
    recent = payload.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    accessions = recent.get("accessionNumber", [])
    events = []
    for form, filed, accession in zip(forms, dates, accessions, strict=False):
        filed_at = pd.Timestamp(filed, tz="UTC").to_pydatetime()
        if start_utc <= filed_at <= end_utc:
            events.append(
                FilingEvent(
                    ticker=ticker,
                    form=str(form),
                    filed_at=filed_at,
                    accession_number=str(accession),
                )
            )
    return events
