import datetime as dt
import json
from pathlib import Path

from src.data.news import parse_alpha_vantage_news_payload, parse_gdelt_doc_payload
from src.data.online.filings import parse_sec_submissions_payload
from src.data.online.market_data import parse_alpha_vantage_daily_payload

FIXTURES = Path(__file__).parent / "fixtures" / "providers"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_alpha_vantage_daily_fixture_normalizes_without_network():
    start = dt.datetime(2026, 5, 1, tzinfo=dt.timezone.utc)
    end = dt.datetime(2026, 5, 28, tzinfo=dt.timezone.utc)
    bars = parse_alpha_vantage_daily_payload(
        "AAPL", _load("alpha_vantage_daily_AAPL.json"), start, end
    )
    assert len(bars) == 2
    assert bars[-1].ticker == "AAPL"
    assert bars[-1].close == 104.25
    assert bars[-1].source == "alpha_vantage_daily"


def test_news_provider_fixtures_normalize_without_network():
    alpha_events = parse_alpha_vantage_news_payload("AAPL", _load("alpha_vantage_news_AAPL.json"))
    gdelt_events = parse_gdelt_doc_payload("AAPL", _load("gdelt_AAPL.json"))
    assert len(alpha_events) == 1
    assert len(gdelt_events) == 1
    assert alpha_events[0].source == "alpha_vantage_news_sentiment"
    assert gdelt_events[0].source == "gdelt_doc"
    assert alpha_events[0].ticker == gdelt_events[0].ticker == "AAPL"


def test_sec_fixture_normalizes_without_network():
    start = dt.datetime(2026, 5, 1, tzinfo=dt.timezone.utc)
    end = dt.datetime(2026, 5, 28, tzinfo=dt.timezone.utc)
    filings = parse_sec_submissions_payload("AAPL", _load("sec_submissions_AAPL.json"), start, end)
    assert len(filings) == 1
    assert filings[0].form == "10-Q"
    assert filings[0].source == "sec_edgar"
