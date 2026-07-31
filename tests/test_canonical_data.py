import datetime as dt
import json
from dataclasses import replace

import pyarrow.parquet as parquet
import pytest
from pydantic import ValidationError

from marketreason.data.canonical.contracts import EvidenceTimes, RightsClass, SecurityIdentity
from marketreason.data.canonical.storage import (
    BAR_ARROW_SCHEMA,
    canonicalize_ohlcv,
    query_silver_bars,
    write_bronze_payload,
    write_silver_bars,
)
from src.data.online.market_data import parse_alpha_vantage_daily_payload


def _identity() -> SecurityIdentity:
    return SecurityIdentity(
        issuer_id="issuer:apple",
        listing_id="listing:xnas:aapl",
        ticker="AAPL",
        mic="XNAS",
        currency="USD",
        cik="0000320193",
        figi="BBG000B9XRY4",
        valid_from=dt.date(1980, 12, 12),
    )


def test_bronze_and_silver_eod_slice_is_immutable_typed_and_queryable(tmp_path):
    payload = {
        "Time Series (Daily)": {
            "2026-05-27": {
                "1. open": "101.0",
                "2. high": "105.0",
                "3. low": "100.0",
                "4. close": "104.0",
                "5. volume": "1200000",
            },
            "2026-05-28": {
                "1. open": "104.0",
                "2. high": "106.0",
                "3. low": "103.0",
                "4. close": "105.0",
                "5. volume": "1300000",
            },
        }
    }
    raw_bytes = json.dumps(payload, sort_keys=True).encode()
    retrieved_at = dt.datetime(2026, 5, 29, 2, tzinfo=dt.timezone.utc)
    raw = write_bronze_payload(
        raw_bytes,
        root=tmp_path,
        provider="alpha_vantage",
        domain="eod_prices",
        retrieved_at_utc=retrieved_at,
        request_parameters={"symbol": "AAPL", "apikey": "must-not-persist"},
        rights_class=RightsClass.UNKNOWN,
    )
    duplicate = write_bronze_payload(
        raw_bytes,
        root=tmp_path,
        provider="alpha_vantage",
        domain="eod_prices",
        retrieved_at_utc=retrieved_at,
        request_parameters={"symbol": "AAPL", "apikey": "must-not-persist"},
    )
    assert raw.object_sha256 == duplicate.object_sha256
    assert raw.object_path == duplicate.object_path
    assert raw.request_parameters["apikey"] == "<redacted>"

    start = dt.datetime(2026, 5, 1, tzinfo=dt.timezone.utc)
    end = dt.datetime(2026, 5, 29, tzinfo=dt.timezone.utc)
    legacy_bars = parse_alpha_vantage_daily_payload("AAPL", payload, start, end)
    bars = [
        canonicalize_ohlcv(
            replace(bar, ingestion_time_utc=retrieved_at),
            identity=_identity(),
            available_at_utc=dt.datetime.combine(
                bar.timestamp_utc.date(), dt.time(21), tzinfo=dt.timezone.utc
            ),
            raw_object=raw,
        )
        for bar in legacy_bars
    ]
    manifest = write_silver_bars(bars, root=tmp_path, dataset_version="fixture-v1")
    output = manifest.output_objects[0]
    physical_schema = parquet.ParquetFile(output.path).schema_arrow
    queried = query_silver_bars(output.path, available_at_or_before=retrieved_at)

    assert physical_schema == BAR_ARROW_SCHEMA
    assert output.row_count == 2
    assert queried["listing_id"].tolist() == ["listing:xnas:aapl"] * 2
    assert queried["close"].tolist() == [104.0, 105.0]
    assert manifest.rights_classes == [RightsClass.UNKNOWN]


def test_dual_time_contract_rejects_future_retrieval_inversion():
    with pytest.raises(ValidationError, match="retrieved_at_utc must not precede"):
        EvidenceTimes(
            effective_at_utc=dt.datetime(2026, 5, 28, 20, tzinfo=dt.timezone.utc),
            available_at_utc=dt.datetime(2026, 5, 28, 21, tzinfo=dt.timezone.utc),
            retrieved_at_utc=dt.datetime(2026, 5, 28, 20, 30, tzinfo=dt.timezone.utc),
        )
