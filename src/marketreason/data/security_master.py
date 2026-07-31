"""Immutable security-master snapshots and point-in-time universe resolution."""

from __future__ import annotations

import hashlib
import os
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable, TypeVar

import pandas as pd
import pyarrow as arrow
import pyarrow.parquet as parquet

from marketreason.contracts.data import (
    ListingRecord,
    ObjectDigest,
    ProviderIdentifierMapping,
    SecurityMasterManifest,
)

from .sessions import sessions_in_range

LISTING_ARROW_SCHEMA = arrow.schema(
    [
        arrow.field("schema_version", arrow.int16(), nullable=False),
        arrow.field("record_id", arrow.string(), nullable=False),
        arrow.field("record_version", arrow.int32(), nullable=False),
        arrow.field("issuer_id", arrow.string(), nullable=False),
        arrow.field("listing_id", arrow.string(), nullable=False),
        arrow.field("mic", arrow.string(), nullable=False),
        arrow.field("currency", arrow.string(), nullable=False),
        arrow.field("valid_from", arrow.date32(), nullable=False),
        arrow.field("valid_to", arrow.date32(), nullable=True),
        arrow.field("available_at_utc", arrow.timestamp("us", tz="UTC"), nullable=False),
        arrow.field("retrieved_at_utc", arrow.timestamp("us", tz="UTC"), nullable=False),
        arrow.field("source", arrow.string(), nullable=False),
        arrow.field("raw_object_sha256", arrow.string(), nullable=False),
        arrow.field("cik", arrow.string(), nullable=True),
        arrow.field("figi", arrow.string(), nullable=True),
        arrow.field("rights_class", arrow.string(), nullable=False),
    ]
)

MAPPING_ARROW_SCHEMA = arrow.schema(
    [
        arrow.field("schema_version", arrow.int16(), nullable=False),
        arrow.field("record_id", arrow.string(), nullable=False),
        arrow.field("record_version", arrow.int32(), nullable=False),
        arrow.field("provider", arrow.string(), nullable=False),
        arrow.field("identifier_type", arrow.string(), nullable=False),
        arrow.field("provider_identifier", arrow.string(), nullable=False),
        arrow.field("listing_id", arrow.string(), nullable=False),
        arrow.field("valid_from", arrow.date32(), nullable=False),
        arrow.field("valid_to", arrow.date32(), nullable=True),
        arrow.field("available_at_utc", arrow.timestamp("us", tz="UTC"), nullable=False),
        arrow.field("retrieved_at_utc", arrow.timestamp("us", tz="UTC"), nullable=False),
        arrow.field("raw_object_sha256", arrow.string(), nullable=False),
        arrow.field("rights_class", arrow.string(), nullable=False),
    ]
)

RecordT = TypeVar("RecordT", ListingRecord, ProviderIdentifierMapping)


class SecurityMasterError(ValueError):
    """Raised when security-master evidence is ambiguous or cannot be persisted safely."""


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise SecurityMasterError("available cutoff must be timezone-aware")
    return value.astimezone(timezone.utc)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as stream:
            temp_name = stream.name
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except OSError as exc:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
        raise SecurityMasterError(f"cannot write security-master artifact {path}: {exc}") from exc


def _latest_visible(records: Iterable[RecordT], cutoff: datetime) -> list[RecordT]:
    visible = [record for record in records if record.available_at_utc <= cutoff]
    grouped: dict[str, list[RecordT]] = {}
    for record in visible:
        grouped.setdefault(record.record_id, []).append(record)

    selected: list[RecordT] = []
    for record_id, revisions in grouped.items():
        latest_version = max(record.record_version for record in revisions)
        latest = [record for record in revisions if record.record_version == latest_version]
        unique_payloads = {record.model_dump_json() for record in latest}
        if len(unique_payloads) != 1:
            raise SecurityMasterError(
                f"ambiguous revision {latest_version} for security-master record {record_id}"
            )
        selected.append(latest[0])
    return selected


def _overlaps(
    left_from: date,
    left_to: date | None,
    right_from: date,
    right_to: date | None,
) -> bool:
    left_end = left_to or date.max
    right_end = right_to or date.max
    return left_from <= right_end and right_from <= left_end


def _reject_overlaps(
    rows: list[ProviderIdentifierMapping],
    *,
    key_name: str,
    key,
) -> None:
    grouped: dict[tuple[str, ...], list[ProviderIdentifierMapping]] = {}
    for row in rows:
        grouped.setdefault(key(row), []).append(row)
    for group_key, values in grouped.items():
        ordered = sorted(values, key=lambda value: (value.valid_from, value.record_id))
        for index, left in enumerate(ordered):
            for right in ordered[index + 1 :]:
                if _overlaps(left.valid_from, left.valid_to, right.valid_from, right.valid_to):
                    raise SecurityMasterError(
                        f"overlapping {key_name} mappings for {group_key}: "
                        f"{left.record_id}, {right.record_id}"
                    )


def resolve_security_master_records(
    listings: Iterable[ListingRecord],
    mappings: Iterable[ProviderIdentifierMapping],
    *,
    available_cutoff_utc: datetime,
) -> tuple[list[ListingRecord], list[ProviderIdentifierMapping]]:
    """Resolve latest unambiguous records visible at the declared cutoff."""

    cutoff = _aware_utc(available_cutoff_utc)
    visible_listings = _latest_visible(listings, cutoff)
    visible_mappings = _latest_visible(mappings, cutoff)
    listing_ids = {record.listing_id for record in visible_listings}
    missing_listing_ids = sorted(
        {mapping.listing_id for mapping in visible_mappings}.difference(listing_ids)
    )
    if missing_listing_ids:
        raise SecurityMasterError(
            f"provider mappings reference unknown cutoff-visible listings: {missing_listing_ids}"
        )

    _reject_overlaps(
        visible_mappings,
        key_name="provider identifier",
        key=lambda row: (row.provider, row.identifier_type, row.provider_identifier),
    )
    _reject_overlaps(
        visible_mappings,
        key_name="listing identifier",
        key=lambda row: (row.provider, row.identifier_type, row.listing_id),
    )

    listing_by_id: dict[str, ListingRecord] = {}
    for record in sorted(visible_listings, key=lambda value: (value.listing_id, value.record_id)):
        previous = listing_by_id.get(record.listing_id)
        if previous is not None and _overlaps(
            previous.valid_from, previous.valid_to, record.valid_from, record.valid_to
        ):
            raise SecurityMasterError(
                f"overlapping listing validity for {record.listing_id}: "
                f"{previous.record_id}, {record.record_id}"
            )
        listing_by_id[record.listing_id] = record

    return (
        sorted(visible_listings, key=lambda value: (value.listing_id, value.valid_from)),
        sorted(
            visible_mappings,
            key=lambda value: (
                value.provider,
                value.identifier_type,
                value.provider_identifier,
                value.valid_from,
            ),
        ),
    )


def _listing_row(record: ListingRecord) -> dict[str, object]:
    return {
        **record.model_dump(mode="python"),
        "rights_class": record.rights_class.value,
    }


def _mapping_row(record: ProviderIdentifierMapping) -> dict[str, object]:
    return {
        **record.model_dump(mode="python"),
        "rights_class": record.rights_class.value,
    }


def _write_parquet(table: arrow.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as stream:
            temp_name = stream.name
        parquet.write_table(table, temp_name, compression="zstd", write_statistics=True)
        os.replace(temp_name, path)
    except OSError as exc:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
        raise SecurityMasterError(f"cannot write security-master parquet {path}: {exc}") from exc


def write_security_master_snapshot(
    listings: Iterable[ListingRecord],
    mappings: Iterable[ProviderIdentifierMapping],
    *,
    root: str | Path,
    dataset_version: str,
    available_cutoff_utc: datetime,
    source_objects: list[ObjectDigest] | None = None,
) -> SecurityMasterManifest:
    """Persist a deterministic, cutoff-visible security-master snapshot."""

    cutoff = _aware_utc(available_cutoff_utc)
    visible_listings, visible_mappings = resolve_security_master_records(
        listings,
        mappings,
        available_cutoff_utc=cutoff,
    )
    if not visible_listings:
        raise SecurityMasterError("at least one cutoff-visible listing is required")
    if not visible_mappings:
        raise SecurityMasterError("at least one cutoff-visible provider mapping is required")

    build_seed = hashlib.sha256(f"{dataset_version}:{cutoff.isoformat()}".encode())
    for record in [*visible_listings, *visible_mappings]:
        build_seed.update(record.model_dump_json().encode())
        build_seed.update(b"\n")
    for source in sorted(source_objects or [], key=lambda value: (value.path, value.sha256)):
        build_seed.update(source.model_dump_json().encode())
    build_id = build_seed.hexdigest()[:24]

    output_dir = (
        Path(root)
        / "silver"
        / "security_master"
        / f"dataset_version={dataset_version}"
        / f"build_id={build_id}"
    )
    listing_path = output_dir / "listings.parquet"
    mapping_path = output_dir / "provider_mappings.parquet"
    listing_table = arrow.Table.from_pylist(
        [_listing_row(record) for record in visible_listings],
        schema=LISTING_ARROW_SCHEMA,
    )
    mapping_table = arrow.Table.from_pylist(
        [_mapping_row(record) for record in visible_mappings],
        schema=MAPPING_ARROW_SCHEMA,
    )
    if not listing_path.exists():
        _write_parquet(listing_table, listing_path)
    if not mapping_path.exists():
        _write_parquet(mapping_table, mapping_path)

    rights = sorted(
        {record.rights_class for record in [*visible_listings, *visible_mappings]},
        key=lambda value: value.value,
    )
    generated_at = max(record.retrieved_at_utc for record in [*visible_listings, *visible_mappings])
    manifest = SecurityMasterManifest(
        build_id=build_id,
        dataset_version=dataset_version,
        generated_at_utc=generated_at,
        available_cutoff_utc=cutoff,
        source_objects=source_objects or [],
        listing_object=ObjectDigest(
            path=str(listing_path.resolve()),
            sha256=_sha256_file(listing_path),
            row_count=len(visible_listings),
        ),
        mapping_object=ObjectDigest(
            path=str(mapping_path.resolve()),
            sha256=_sha256_file(mapping_path),
            row_count=len(visible_mappings),
        ),
        validation_status="passed",
        validation_messages=[
            "latest cutoff-visible revisions selected",
            "provider/listing mapping intervals are unambiguous",
            "inclusive listing validity recorded",
        ],
        rights_classes=rights,
    )
    _atomic_write(
        output_dir / "manifest.json",
        (manifest.model_dump_json(indent=2) + "\n").encode(),
    )
    return manifest


def load_security_master_manifest(path: str | Path) -> SecurityMasterManifest:
    try:
        return SecurityMasterManifest.model_validate_json(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SecurityMasterError(f"cannot load security-master manifest {path}: {exc}") from exc


def read_security_master(
    manifest: SecurityMasterManifest,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    listing_path = Path(manifest.listing_object.path)
    mapping_path = Path(manifest.mapping_object.path)
    if _sha256_file(listing_path) != manifest.listing_object.sha256:
        raise SecurityMasterError("security-master listing object digest mismatch")
    if _sha256_file(mapping_path) != manifest.mapping_object.sha256:
        raise SecurityMasterError("security-master mapping object digest mismatch")
    return (
        parquet.read_table(listing_path).to_pandas(),
        parquet.read_table(mapping_path).to_pandas(),
    )


def build_expected_eod_observations(
    listings: pd.DataFrame,
    *,
    start_session: str | pd.Timestamp,
    end_session: str | pd.Timestamp,
    available_cutoff_utc: datetime,
    calendar_name: str = "XNYS",
) -> pd.DataFrame:
    """Expand cutoff-visible listing validity into expected session/listing rows."""

    cutoff = _aware_utc(available_cutoff_utc)
    required = {
        "listing_id",
        "issuer_id",
        "mic",
        "currency",
        "valid_from",
        "valid_to",
        "available_at_utc",
    }
    missing = required.difference(listings.columns)
    if missing:
        raise SecurityMasterError(f"listing table missing required columns: {sorted(missing)}")
    visible = listings.copy()
    visible["available_at_utc"] = pd.to_datetime(visible["available_at_utc"], utc=True)
    visible = visible[visible["available_at_utc"] <= cutoff].copy()
    if visible.empty:
        raise SecurityMasterError("no listing records are visible at the requested cutoff")
    sessions = sessions_in_range(start_session, end_session, calendar_name=calendar_name)
    rows: list[dict[str, object]] = []
    for record in visible.to_dict(orient="records"):
        valid_from = pd.Timestamp(record["valid_from"]).normalize()
        valid_to_value = record["valid_to"]
        valid_to = (
            pd.Timestamp.max.normalize()
            if pd.isna(valid_to_value)
            else pd.Timestamp(valid_to_value).normalize()
        )
        for session in sessions[(sessions >= valid_from) & (sessions <= valid_to)]:
            rows.append(
                {
                    "session_date": session,
                    "listing_id": str(record["listing_id"]),
                    "issuer_id": str(record["issuer_id"]),
                    "mic": str(record["mic"]),
                    "currency": str(record["currency"]),
                    "listing_valid_from": valid_from,
                    "listing_valid_to": None if pd.isna(valid_to_value) else valid_to,
                }
            )
    if not rows:
        raise SecurityMasterError("no active listings overlap the requested session range")
    result = pd.DataFrame(rows).sort_values(["session_date", "listing_id"], kind="stable")
    duplicated = result.duplicated(["session_date", "listing_id"], keep=False)
    if duplicated.any():
        keys = (
            result.loc[duplicated, ["session_date", "listing_id"]]
            .drop_duplicates()
            .astype(str)
            .to_dict(orient="records")
        )
        raise SecurityMasterError(f"ambiguous active listing rows: {keys}")
    return result.reset_index(drop=True)
