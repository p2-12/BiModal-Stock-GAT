from __future__ import annotations

import hashlib
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import duckdb
import pandas as pd
import pandera.pandas as pandera
import pyarrow as arrow
import pyarrow.parquet as parquet
from pandera.errors import SchemaErrors
from pydantic import AwareDatetime

from marketreason.contracts.data import (
    CanonicalBar,
    DataBuildManifest,
    EvidenceTimes,
    ObjectDigest,
    PriceAdjustment,
    RawObjectRef,
    RightsClass,
    SecurityIdentity,
)


class OhlcvBarLike(Protocol):
    ticker: str
    timestamp_utc: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    source: str
    ingestion_time_utc: datetime
    quality_flag: Any


BAR_ARROW_SCHEMA = arrow.schema(
    [
        arrow.field("schema_version", arrow.int16(), nullable=False),
        arrow.field("issuer_id", arrow.string(), nullable=False),
        arrow.field("listing_id", arrow.string(), nullable=False),
        arrow.field("ticker", arrow.string(), nullable=False),
        arrow.field("mic", arrow.string(), nullable=False),
        arrow.field("currency", arrow.string(), nullable=False),
        arrow.field("session_date", arrow.date32(), nullable=False),
        arrow.field("effective_at_utc", arrow.timestamp("us", tz="UTC"), nullable=False),
        arrow.field("available_at_utc", arrow.timestamp("us", tz="UTC"), nullable=False),
        arrow.field("retrieved_at_utc", arrow.timestamp("us", tz="UTC"), nullable=False),
        arrow.field("open", arrow.float64(), nullable=False),
        arrow.field("high", arrow.float64(), nullable=False),
        arrow.field("low", arrow.float64(), nullable=False),
        arrow.field("close", arrow.float64(), nullable=False),
        arrow.field("volume", arrow.float64(), nullable=False),
        arrow.field("adjustment", arrow.string(), nullable=False),
        arrow.field("adjustment_version", arrow.string(), nullable=False),
        arrow.field("provider", arrow.string(), nullable=False),
        arrow.field("provider_record_id", arrow.string(), nullable=True),
        arrow.field("raw_object_sha256", arrow.string(), nullable=False),
        arrow.field("quality_flag", arrow.string(), nullable=False),
        arrow.field("rights_class", arrow.string(), nullable=False),
    ]
)

BAR_FRAME_SCHEMA = pandera.DataFrameSchema(
    {
        "listing_id": pandera.Column(str, nullable=False),
        "session_date": pandera.Column(nullable=False),
        "open": pandera.Column(float, pandera.Check.gt(0), nullable=False),
        "high": pandera.Column(float, pandera.Check.gt(0), nullable=False),
        "low": pandera.Column(float, pandera.Check.gt(0), nullable=False),
        "close": pandera.Column(float, pandera.Check.gt(0), nullable=False),
        "volume": pandera.Column(float, pandera.Check.ge(0), nullable=False),
        "raw_object_sha256": pandera.Column(str, pandera.Check.str_matches(r"^[a-f0-9]{64}$")),
    },
    checks=[
        pandera.Check(lambda frame: frame["high"] >= frame[["open", "close", "low"]].max(axis=1)),
        pandera.Check(lambda frame: frame["low"] <= frame[["open", "close", "high"]].min(axis=1)),
    ],
    unique=["listing_id", "session_date", "provider", "adjustment"],
    strict=False,
    coerce=False,
)


class CanonicalStorageError(RuntimeError):
    """Raised when canonical artifacts fail validation or atomic persistence."""


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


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
        raise CanonicalStorageError(f"cannot write canonical artifact {path}: {exc}") from exc


def _redact_parameters(
    parameters: dict[str, str | int | float | bool | None],
) -> dict[str, str | int | float | bool | None]:
    sensitive_fragments = ("key", "token", "secret", "password")
    return {
        key: (
            "<redacted>"
            if any(fragment in key.lower() for fragment in sensitive_fragments)
            else value
        )
        for key, value in parameters.items()
    }


def write_bronze_payload(
    payload: bytes,
    *,
    root: str | Path,
    provider: str,
    domain: str,
    retrieved_at_utc: AwareDatetime,
    request_parameters: dict[str, str | int | float | bool | None],
    media_type: str = "application/json",
    suffix: str = "json",
    rights_class: RightsClass = RightsClass.UNKNOWN,
) -> RawObjectRef:
    digest = _sha256_bytes(payload)
    retrieved = retrieved_at_utc
    partition = Path(root) / "bronze" / provider / domain / f"retrieved_date={retrieved.date()}"
    object_path = partition / f"{digest}.{suffix.lstrip('.')}"
    if object_path.exists() and _sha256_file(object_path) != digest:
        raise CanonicalStorageError(f"existing bronze object has unexpected content: {object_path}")
    if not object_path.exists():
        _atomic_write(object_path, payload)
    reference = RawObjectRef(
        provider=provider,
        domain=domain,
        retrieved_at_utc=retrieved,
        object_path=str(object_path.resolve()),
        object_sha256=digest,
        media_type=media_type,
        request_parameters=_redact_parameters(request_parameters),
        rights_class=rights_class,
    )
    manifest_path = object_path.with_suffix(object_path.suffix + ".manifest.json")
    _atomic_write(manifest_path, (reference.model_dump_json(indent=2) + "\n").encode())
    return reference


def canonicalize_ohlcv(
    bar: OhlcvBarLike,
    *,
    identity: SecurityIdentity,
    available_at_utc: AwareDatetime,
    raw_object: RawObjectRef,
    adjustment: PriceAdjustment = PriceAdjustment.RAW,
) -> CanonicalBar:
    if bar.ticker.upper() != identity.ticker.upper():
        raise CanonicalStorageError("bar ticker does not match the dated identity mapping")
    session_date = bar.timestamp_utc.date()
    if session_date < identity.valid_from or (
        identity.valid_to is not None and session_date > identity.valid_to
    ):
        raise CanonicalStorageError("identity mapping is not valid on the bar session date")
    return CanonicalBar(
        issuer_id=identity.issuer_id,
        listing_id=identity.listing_id,
        ticker=identity.ticker,
        mic=identity.mic,
        currency=identity.currency,
        session_date=session_date,
        times=EvidenceTimes(
            effective_at_utc=bar.timestamp_utc,
            available_at_utc=available_at_utc,
            retrieved_at_utc=bar.ingestion_time_utc,
        ),
        open=bar.open,
        high=bar.high,
        low=bar.low,
        close=bar.close,
        volume=bar.volume,
        adjustment=adjustment,
        provider=bar.source,
        raw_object_sha256=raw_object.object_sha256,
        quality_flag=getattr(bar.quality_flag, "value", bar.quality_flag),
        rights_class=raw_object.rights_class,
    )


def _bar_record(bar: CanonicalBar) -> dict[str, Any]:
    return {
        "schema_version": bar.schema_version,
        "issuer_id": bar.issuer_id,
        "listing_id": bar.listing_id,
        "ticker": bar.ticker,
        "mic": bar.mic,
        "currency": bar.currency,
        "session_date": bar.session_date,
        "effective_at_utc": bar.times.effective_at_utc,
        "available_at_utc": bar.times.available_at_utc,
        "retrieved_at_utc": bar.times.retrieved_at_utc,
        "open": bar.open,
        "high": bar.high,
        "low": bar.low,
        "close": bar.close,
        "volume": bar.volume,
        "adjustment": bar.adjustment.value,
        "adjustment_version": bar.adjustment_version,
        "provider": bar.provider,
        "provider_record_id": bar.provider_record_id,
        "raw_object_sha256": bar.raw_object_sha256,
        "quality_flag": bar.quality_flag.value,
        "rights_class": bar.rights_class.value,
    }


def _build_id(bars: list[CanonicalBar], dataset_version: str) -> str:
    digest = hashlib.sha256(dataset_version.encode())
    for payload in sorted(bar.model_dump_json() for bar in bars):
        digest.update(payload.encode())
        digest.update(b"\n")
    return digest.hexdigest()[:24]


def write_silver_bars(
    bars: list[CanonicalBar], *, root: str | Path, dataset_version: str
) -> DataBuildManifest:
    if not bars:
        raise CanonicalStorageError("at least one canonical bar is required")
    records = [_bar_record(bar) for bar in bars]
    table = arrow.Table.from_pylist(records, schema=BAR_ARROW_SCHEMA)
    frame = table.to_pandas()
    try:
        BAR_FRAME_SCHEMA.validate(frame, lazy=True)
    except SchemaErrors as exc:
        raise CanonicalStorageError(f"silver bar validation failed: {exc.failure_cases}") from exc

    build_id = _build_id(bars, dataset_version)
    output_dir = Path(root) / "silver" / "bars" / f"dataset_version={dataset_version}"
    output_path = output_dir / f"bars-{build_id}.parquet"
    if not output_path.exists():
        output_dir.mkdir(parents=True, exist_ok=True)
        temp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "wb", dir=output_dir, prefix=f".{output_path.name}.", delete=False
            ) as stream:
                temp_name = stream.name
            parquet.write_table(table, temp_name, compression="zstd")
            os.replace(temp_name, output_path)
        except OSError as exc:
            if temp_name is not None:
                Path(temp_name).unlink(missing_ok=True)
            raise CanonicalStorageError(
                f"cannot write silver Parquet {output_path}: {exc}"
            ) from exc

    source_hashes = sorted({bar.raw_object_sha256 for bar in bars})
    rights = sorted({bar.rights_class for bar in bars}, key=lambda value: value.value)
    manifest = DataBuildManifest(
        build_id=build_id,
        layer="silver",
        dataset_name="us_equity_eod_bars",
        dataset_version=dataset_version,
        schema_name="canonical_bar",
        schema_revision="1",
        generated_at_utc=max(bar.times.retrieved_at_utc for bar in bars),
        available_cutoff_utc=max(bar.times.available_at_utc for bar in bars),
        source_objects=[
            ObjectDigest(path="bronze:sha256", sha256=value) for value in source_hashes
        ],
        output_objects=[
            ObjectDigest(
                path=str(output_path.resolve()),
                sha256=_sha256_file(output_path),
                row_count=len(bars),
            )
        ],
        validation_status="passed",
        validation_messages=["Pydantic records", "Pandera table checks", "explicit Arrow schema"],
        rights_classes=rights,
    )
    manifest_path = output_dir / f"manifest-{build_id}.json"
    _atomic_write(manifest_path, (manifest.model_dump_json(indent=2) + "\n").encode())
    return manifest


def query_silver_bars(
    parquet_path: str | Path,
    *,
    available_at_or_before: datetime | None = None,
) -> pd.DataFrame:
    query = "SELECT * FROM read_parquet(?)"
    parameters: list[Any] = [str(Path(parquet_path))]
    if available_at_or_before is not None:
        query += " WHERE available_at_utc <= ?"
        parameters.append(available_at_or_before)
    query += " ORDER BY session_date, listing_id"
    with duckdb.connect() as connection:
        return connection.execute(query, parameters).fetchdf()
