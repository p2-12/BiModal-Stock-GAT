"""Compatibility exports for the legacy ``src.data.canonical`` package."""

from marketreason.data.canonical import (
    CanonicalBar,
    DataBuildManifest,
    GoldSnapshotManifest,
    ListingRecord,
    ProviderIdentifierMapping,
    RawObjectRef,
    SecurityIdentity,
    SecurityMasterManifest,
    canonicalize_ohlcv,
    query_silver_bars,
    write_bronze_payload,
    write_silver_bars,
)

__all__ = [
    "CanonicalBar",
    "DataBuildManifest",
    "GoldSnapshotManifest",
    "ListingRecord",
    "ProviderIdentifierMapping",
    "RawObjectRef",
    "SecurityIdentity",
    "SecurityMasterManifest",
    "canonicalize_ohlcv",
    "query_silver_bars",
    "write_bronze_payload",
    "write_silver_bars",
]
