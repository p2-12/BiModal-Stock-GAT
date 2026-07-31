import datetime as dt

import httpx
import pytest

from marketreason.config import ConfigurationError
from marketreason.providers.http import (
    ProviderFailureKind,
    ProviderHttpError,
    ProviderHttpPolicy,
    get_json,
)
from src.data.build_arrays import download_prices
from src.data.news import AlphaVantageNewsProvider, NewsRightsError
from src.data.online.market_data import AlphaVantageDailyProvider
from src.pipeline import fetch_provider_fixtures


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_provider_http_success_and_malformed_payload():
    with _client(lambda request: httpx.Response(200, json={"ok": True}, request=request)) as client:
        assert get_json(client, "https://provider.test/data") == {"ok": True}

    with _client(lambda request: httpx.Response(200, text="not-json", request=request)) as client:
        with pytest.raises(ProviderHttpError) as error:
            get_json(client, "https://provider.test/data")
    assert error.value.kind is ProviderFailureKind.MALFORMED_PAYLOAD


def test_provider_http_rate_limit_and_timeout_exhaust_retries():
    rate_attempts = 0

    def rate_limited(request):
        nonlocal rate_attempts
        rate_attempts += 1
        return httpx.Response(429, json={"message": "slow down"}, request=request)

    policy = ProviderHttpPolicy(
        max_attempts=3,
        initial_backoff_seconds=0,
        maximum_backoff_seconds=0,
    )
    with _client(rate_limited) as client:
        with pytest.raises(ProviderHttpError) as rate_error:
            get_json(client, "https://provider.test/data", policy=policy)

    timeout_attempts = 0

    def times_out(request):
        nonlocal timeout_attempts
        timeout_attempts += 1
        raise httpx.ReadTimeout("fixture timeout", request=request)

    with _client(times_out) as client:
        with pytest.raises(ProviderHttpError) as timeout_error:
            get_json(client, "https://provider.test/data", policy=policy)

    assert rate_attempts == timeout_attempts == 3
    assert rate_error.value.kind is ProviderFailureKind.RETRY_EXHAUSTED
    assert timeout_error.value.kind is ProviderFailureKind.RETRY_EXHAUSTED


def test_provider_http_non_retryable_status_fails_once():
    attempts = 0

    def forbidden(request):
        nonlocal attempts
        attempts += 1
        return httpx.Response(403, json={"message": "forbidden"}, request=request)

    with _client(forbidden) as client:
        with pytest.raises(ProviderHttpError) as error:
            get_json(client, "https://provider.test/data")

    assert attempts == 1
    assert error.value.kind is ProviderFailureKind.HTTP
    assert error.value.status_code == 403


def test_live_fixture_command_requires_flag_before_constructing_client(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "fetch_provider_fixtures",
            "--tickers",
            "AAPL",
            "--as-of",
            "2026-05-28",
            "--include-alpha-prices",
        ],
    )
    monkeypatch.setattr(
        fetch_provider_fixtures.httpx,
        "Client",
        lambda *_args, **_kwargs: pytest.fail("HTTP client must not be constructed"),
    )

    with pytest.raises(SystemExit, match="network access is disabled"):
        fetch_provider_fixtures.main()


def test_missing_live_configuration_fails_before_http_client(monkeypatch):
    monkeypatch.delenv("ALPHA_VANTAGE_API_KEY", raising=False)
    monkeypatch.setattr(
        "sys.argv",
        [
            "fetch_provider_fixtures",
            "--tickers",
            "AAPL",
            "--as-of",
            "2026-05-28",
            "--include-alpha-prices",
            "--live",
        ],
    )
    monkeypatch.setattr(
        fetch_provider_fixtures.httpx,
        "Client",
        lambda *_args, **_kwargs: pytest.fail("HTTP client must not be constructed"),
    )

    with pytest.raises(ConfigurationError, match="ALPHA_VANTAGE_API_KEY"):
        fetch_provider_fixtures.main()


def test_price_only_live_refresh_never_requests_news(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPHA_VANTAGE_API_KEY", "configured-test-key")
    monkeypatch.setattr(
        "sys.argv",
        [
            "fetch_provider_fixtures",
            "--tickers",
            "AAPL",
            "--as-of",
            "2026-05-28",
            "--include-alpha-prices",
            "--live",
            "--output-dir",
            str(tmp_path),
        ],
    )
    calls = []
    price_payload = {
        "Time Series (Daily)": {
            "2026-05-28": {
                "1. open": "100",
                "2. high": "101",
                "3. low": "99",
                "4. close": "100.5",
                "5. volume": "1000",
            }
        }
    }

    def fixture_response(_client, url, *, params=None, headers=None):
        calls.append((url, params, headers))
        return price_payload

    monkeypatch.setattr(fetch_provider_fixtures, "_get_json", fixture_response)

    fetch_provider_fixtures.main()

    assert len(calls) == 1
    assert calls[0][1]["function"] == "TIME_SERIES_DAILY"
    assert "NEWS" not in str(calls).upper()
    assert "configured-test-key" not in (tmp_path / "source_manifest.json").read_text(
        encoding="utf-8"
    )


def test_legacy_price_paths_do_not_silently_use_network_or_missing_credentials(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("ALPHA_VANTAGE_API_KEY", raising=False)
    monkeypatch.setattr(
        "src.data.build_arrays.requests.get",
        lambda *_args, **_kwargs: pytest.fail("network must remain disabled"),
    )

    with pytest.raises(RuntimeError, match="network access is disabled"):
        download_prices(
            ["AAPL"],
            "2026-01-01",
            "2026-01-31",
            cache_path=tmp_path / "prices.pkl",
            allow_network=False,
        )
    with pytest.raises(ConfigurationError, match="ALPHA_VANTAGE_API_KEY"):
        AlphaVantageDailyProvider().fetch_bars(
            "AAPL",
            dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc),
            dt.datetime(2026, 1, 31, tzinfo=dt.timezone.utc),
        )


def test_news_fetch_is_blocked_before_provider_access():
    with pytest.raises(NewsRightsError, match="D-017"):
        AlphaVantageNewsProvider("configured-but-not-authorized").fetch(
            ["AAPL"],
            dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc),
            dt.datetime(2026, 1, 2, tzinfo=dt.timezone.utc),
        )
