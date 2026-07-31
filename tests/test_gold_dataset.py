import datetime as dt

import pandas as pd
import pyarrow.parquet as parquet
import pytest

from marketreason.contracts.data import (
    CanonicalBar,
    EvidenceTimes,
    ListingRecord,
    PriceAdjustment,
    ProviderIdentifierMapping,
    QualityFlag,
    RightsClass,
)
from marketreason.data.canonical.storage import write_silver_bars
from marketreason.data.gold import (
    GOLD_ARROW_SCHEMA,
    GoldSnapshotError,
    materialize_eod_gold_snapshot,
)
from marketreason.data.security_master import write_security_master_snapshot
from marketreason.data.sessions import sessions_in_range

RAW_SHA = "b" * 64


def _listing(
    listing_id: str,
    valid_from: dt.date,
    valid_to: dt.date | None = None,
) -> ListingRecord:
    known = dt.datetime(2025, 6, 1, tzinfo=dt.timezone.utc)
    return ListingRecord(
        record_id=f"record:{listing_id}",
        issuer_id=f"issuer:{listing_id}",
        listing_id=listing_id,
        mic="XNAS",
        currency="USD",
        valid_from=valid_from,
        valid_to=valid_to,
        available_at_utc=known,
        retrieved_at_utc=known,
        source="fixture",
        raw_object_sha256=RAW_SHA,
    )


def _mapping(listing_id: str, symbol: str, valid_from: dt.date) -> ProviderIdentifierMapping:
    known = dt.datetime(2025, 6, 1, tzinfo=dt.timezone.utc)
    return ProviderIdentifierMapping(
        record_id=f"mapping:{listing_id}",
        provider="fixture",
        identifier_type="ticker",
        provider_identifier=symbol,
        listing_id=listing_id,
        valid_from=valid_from,
        available_at_utc=known,
        retrieved_at_utc=known,
        raw_object_sha256=RAW_SHA,
    )


def _bar(
    listing_id: str,
    symbol: str,
    session: pd.Timestamp,
    *,
    available_at: dt.datetime,
) -> CanonicalBar:
    close = 100.0 + session.day
    return CanonicalBar(
        issuer_id=f"issuer:{listing_id}",
        listing_id=listing_id,
        ticker=symbol,
        mic="XNAS",
        currency="USD",
        session_date=session.date(),
        times=EvidenceTimes(
            effective_at_utc=dt.datetime.combine(
                session.date(), dt.time(20), tzinfo=dt.timezone.utc
            ),
            available_at_utc=available_at,
            retrieved_at_utc=max(
                available_at,
                dt.datetime(2025, 7, 12, tzinfo=dt.timezone.utc),
            ),
        ),
        open=close - 1,
        high=close + 1,
        low=close - 2,
        close=close,
        volume=1_000_000,
        adjustment=PriceAdjustment.RAW,
        provider="fixture",
        raw_object_sha256=RAW_SHA,
        quality_flag=QualityFlag.VERIFIED,
        rights_class=RightsClass.UNKNOWN,
    )


def test_gold_snapshot_is_causal_manifest_backed_and_idempotent(tmp_path):
    listings = [
        _listing("listing:always", dt.date(2025, 7, 1)),
        _listing("listing:short", dt.date(2025, 7, 3), dt.date(2025, 7, 8)),
    ]
    mappings = [
        _mapping("listing:always", "AAA", dt.date(2025, 7, 1)),
        _mapping("listing:short", "BBB", dt.date(2025, 7, 3)),
    ]
    security = write_security_master_snapshot(
        listings,
        mappings,
        root=tmp_path,
        dataset_version="security-v1",
        available_cutoff_utc=dt.datetime(2025, 7, 11, tzinfo=dt.timezone.utc),
    )
    security_manifest_path = (
        tmp_path
        / "silver"
        / "security_master"
        / "dataset_version=security-v1"
        / f"build_id={security.build_id}"
        / "manifest.json"
    )

    sessions = sessions_in_range("2025-07-01", "2025-07-10")
    bars = []
    for session in sessions:
        bars.append(
            _bar(
                "listing:always",
                "AAA",
                session,
                available_at=(
                    dt.datetime(2025, 7, 12, tzinfo=dt.timezone.utc)
                    if session == pd.Timestamp("2025-07-10")
                    else dt.datetime.combine(session.date(), dt.time(22), tzinfo=dt.timezone.utc)
                ),
            )
        )
        if pd.Timestamp("2025-07-03") <= session <= pd.Timestamp(
            "2025-07-08"
        ) and session != pd.Timestamp("2025-07-07"):
            bars.append(
                _bar(
                    "listing:short",
                    "BBB",
                    session,
                    available_at=dt.datetime.combine(
                        session.date(), dt.time(22), tzinfo=dt.timezone.utc
                    ),
                )
            )
    silver = write_silver_bars(bars, root=tmp_path, dataset_version="silver-v1")
    silver_manifest_path = (
        tmp_path
        / "silver"
        / "bars"
        / "dataset_version=silver-v1"
        / f"manifest-{silver.build_id}.json"
    )

    kwargs = {
        "silver_manifest_path": silver_manifest_path,
        "security_master_manifest_path": security_manifest_path,
        "root": tmp_path,
        "dataset_version": "gold-v1",
        "start_session": "2025-07-01",
        "end_session": "2025-07-10",
        "available_cutoff_utc": dt.datetime(2025, 7, 11, tzinfo=dt.timezone.utc),
        "environment_lock_path": "uv.lock",
        "code_commit": "fixture-commit",
    }
    first = materialize_eod_gold_snapshot(**kwargs)
    second = materialize_eod_gold_snapshot(**kwargs)
    frame = parquet.read_table(first.output_objects[0].path).to_pandas()

    assert first == second
    assert parquet.ParquetFile(first.output_objects[0].path).schema_arrow == GOLD_ARROW_SCHEMA
    assert first.completeness.expected_rows == 10
    assert first.completeness.missing_rows == 2
    assert dt.date(2025, 7, 4) not in frame["session_date"].tolist()
    missing = frame.loc[~frame["observed"]]
    assert missing[["open", "high", "low", "close", "volume"]].isna().all().all()
    assert set(missing["session_date"]) == {dt.date(2025, 7, 7), dt.date(2025, 7, 10)}
    assert first.environment_lock_sha256

    with pytest.raises(GoldSnapshotError, match="contains no split_adjusted bars"):
        materialize_eod_gold_snapshot(**{**kwargs, "adjustment": PriceAdjustment.SPLIT_ADJUSTED})
