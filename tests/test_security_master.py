import datetime as dt

import pandas as pd
import pytest

from marketreason.contracts.data import (
    ListingRecord,
    ProviderIdentifierMapping,
    RightsClass,
)
from marketreason.data.security_master import (
    SecurityMasterError,
    build_expected_eod_observations,
    read_security_master,
    resolve_security_master_records,
    write_security_master_snapshot,
)

RAW_SHA = "a" * 64
KNOWN_AT = dt.datetime(2025, 1, 2, tzinfo=dt.timezone.utc)


def _listing(
    record_id: str,
    listing_id: str,
    *,
    valid_from: dt.date,
    valid_to: dt.date | None = None,
    version: int = 1,
    available_at: dt.datetime = KNOWN_AT,
    mic: str = "XNAS",
) -> ListingRecord:
    return ListingRecord(
        record_id=record_id,
        record_version=version,
        issuer_id=f"issuer:{listing_id}",
        listing_id=listing_id,
        mic=mic,
        currency="USD",
        valid_from=valid_from,
        valid_to=valid_to,
        available_at_utc=available_at,
        retrieved_at_utc=available_at,
        source="fixture",
        raw_object_sha256=RAW_SHA,
        rights_class=RightsClass.UNKNOWN,
    )


def _mapping(
    record_id: str,
    listing_id: str,
    symbol: str,
    *,
    valid_from: dt.date,
    valid_to: dt.date | None = None,
    version: int = 1,
    available_at: dt.datetime = KNOWN_AT,
) -> ProviderIdentifierMapping:
    return ProviderIdentifierMapping(
        record_id=record_id,
        record_version=version,
        provider="fixture",
        identifier_type="ticker",
        provider_identifier=symbol,
        listing_id=listing_id,
        valid_from=valid_from,
        valid_to=valid_to,
        available_at_utc=available_at,
        retrieved_at_utc=available_at,
        raw_object_sha256=RAW_SHA,
    )


def test_cutoff_resolution_supports_revisions_ticker_reuse_and_symbol_change(tmp_path):
    first = _listing(
        "listing:first",
        "listing:first",
        valid_from=dt.date(2020, 1, 1),
        valid_to=dt.date(2024, 12, 31),
    )
    second_v1 = _listing(
        "listing:second-record",
        "listing:second",
        valid_from=dt.date(2025, 1, 2),
        mic="XNYS",
    )
    second_v2 = second_v1.model_copy(update={"record_version": 2, "figi": "BBG000FIXTURE"})
    mappings = [
        _mapping(
            "map:first-old",
            "listing:first",
            "OLD",
            valid_from=dt.date(2020, 1, 1),
            valid_to=dt.date(2022, 12, 31),
        ),
        _mapping(
            "map:first-new",
            "listing:first",
            "RUSE",
            valid_from=dt.date(2023, 1, 1),
            valid_to=dt.date(2024, 12, 31),
        ),
        _mapping(
            "map:second",
            "listing:second",
            "RUSE",
            valid_from=dt.date(2025, 1, 2),
        ),
        _mapping(
            "map:late",
            "listing:second",
            "LATE",
            valid_from=dt.date(2025, 1, 2),
            available_at=dt.datetime(2025, 2, 1, tzinfo=dt.timezone.utc),
        ),
    ]

    manifest = write_security_master_snapshot(
        [first, second_v1, second_v2],
        mappings,
        root=tmp_path,
        dataset_version="security-v1",
        available_cutoff_utc=dt.datetime(2025, 1, 15, tzinfo=dt.timezone.utc),
    )
    listings, visible_mappings = read_security_master(manifest)

    assert listings.loc[listings["listing_id"] == "listing:second", "record_version"].item() == 2
    assert "LATE" not in visible_mappings["provider_identifier"].tolist()
    assert visible_mappings["provider_identifier"].tolist().count("RUSE") == 2
    assert manifest.listing_object.row_count == 2


def test_overlapping_and_ambiguous_mapping_revisions_are_rejected():
    listings = [
        _listing("listing:a", "listing:a", valid_from=dt.date(2020, 1, 1)),
        _listing("listing:b", "listing:b", valid_from=dt.date(2020, 1, 1)),
    ]
    overlapping = [
        _mapping("map:a", "listing:a", "SAME", valid_from=dt.date(2020, 1, 1)),
        _mapping("map:b", "listing:b", "SAME", valid_from=dt.date(2021, 1, 1)),
    ]
    with pytest.raises(SecurityMasterError, match="overlapping provider identifier"):
        resolve_security_master_records(
            listings,
            overlapping,
            available_cutoff_utc=KNOWN_AT,
        )

    ambiguous = [
        _mapping("map:revision", "listing:a", "AAA", valid_from=dt.date(2020, 1, 1)),
        _mapping("map:revision", "listing:a", "DIFFERENT", valid_from=dt.date(2020, 1, 1)),
    ]
    with pytest.raises(SecurityMasterError, match="ambiguous revision"):
        resolve_security_master_records(
            listings[:1],
            ambiguous,
            available_cutoff_utc=KNOWN_AT,
        )


def test_expected_observations_follow_ipo_and_delisting_sessions():
    listings = pd.DataFrame(
        [
            {
                "listing_id": "listing:always",
                "issuer_id": "issuer:always",
                "mic": "XNAS",
                "currency": "USD",
                "valid_from": dt.date(2025, 7, 1),
                "valid_to": None,
                "available_at_utc": KNOWN_AT,
            },
            {
                "listing_id": "listing:short",
                "issuer_id": "issuer:short",
                "mic": "XNYS",
                "currency": "USD",
                "valid_from": dt.date(2025, 7, 3),
                "valid_to": dt.date(2025, 7, 8),
                "available_at_utc": KNOWN_AT,
            },
        ]
    )
    expected = build_expected_eod_observations(
        listings,
        start_session="2025-07-01",
        end_session="2025-07-10",
        available_cutoff_utc=dt.datetime(2025, 7, 11, tzinfo=dt.timezone.utc),
    )

    short_dates = expected.loc[
        expected["listing_id"] == "listing:short", "session_date"
    ].dt.date.tolist()
    assert short_dates == [dt.date(2025, 7, 3), dt.date(2025, 7, 7), dt.date(2025, 7, 8)]
    assert dt.date(2025, 7, 4) not in expected["session_date"].dt.date.tolist()
