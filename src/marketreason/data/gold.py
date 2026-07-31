"""Deterministic point-in-time EOD gold snapshot materialization."""

from __future__ import annotations

import hashlib
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pandera.pandas as pandera
import pyarrow as arrow
import pyarrow.parquet as parquet
from pandera.errors import SchemaErrors

from marketreason.contracts.data import (
    DataBuildManifest,
    GoldSnapshotManifest,
    GoldSnapshotReference,
    ObjectDigest,
    PriceAdjustment,
    RightsClass,
)

from .observations import build_eod_observation_grid, eod_completeness_report
from .security_master import (
    build_expected_eod_observations,
    load_security_master_manifest,
    read_security_master,
)
from .sessions import DEFAULT_MARKET_CALENDAR, XNYS_LABEL_RULE_V1

GOLD_ARROW_SCHEMA = arrow.schema(
    [
        arrow.field("schema_version", arrow.int16(), nullable=False),
        arrow.field("session_date", arrow.date32(), nullable=False),
        arrow.field("listing_id", arrow.string(), nullable=False),
        arrow.field("issuer_id", arrow.string(), nullable=False),
        arrow.field("mic", arrow.string(), nullable=False),
        arrow.field("currency", arrow.string(), nullable=False),
        arrow.field("listing_valid_from", arrow.date32(), nullable=False),
        arrow.field("listing_valid_to", arrow.date32(), nullable=True),
        arrow.field("observed", arrow.bool_(), nullable=False),
        arrow.field("available_cutoff_utc", arrow.timestamp("us", tz="UTC"), nullable=False),
        arrow.field("bar_available_at_utc", arrow.timestamp("us", tz="UTC"), nullable=True),
        arrow.field("bar_retrieved_at_utc", arrow.timestamp("us", tz="UTC"), nullable=True),
        arrow.field("ticker", arrow.string(), nullable=True),
        arrow.field("open", arrow.float64(), nullable=True),
        arrow.field("high", arrow.float64(), nullable=True),
        arrow.field("low", arrow.float64(), nullable=True),
        arrow.field("close", arrow.float64(), nullable=True),
        arrow.field("volume", arrow.float64(), nullable=True),
        arrow.field("adjustment", arrow.string(), nullable=False),
        arrow.field("adjustment_version", arrow.string(), nullable=True),
        arrow.field("provider", arrow.string(), nullable=True),
        arrow.field("provider_record_id", arrow.string(), nullable=True),
        arrow.field("raw_object_sha256", arrow.string(), nullable=True),
        arrow.field("quality_flag", arrow.string(), nullable=True),
        arrow.field("rights_class", arrow.string(), nullable=True),
    ]
)

GOLD_FRAME_SCHEMA = pandera.DataFrameSchema(
    {
        "session_date": pandera.Column(nullable=False),
        "listing_id": pandera.Column(str, nullable=False),
        "observed": pandera.Column(bool, nullable=False),
        "open": pandera.Column(float, nullable=True),
        "high": pandera.Column(float, nullable=True),
        "low": pandera.Column(float, nullable=True),
        "close": pandera.Column(float, nullable=True),
        "volume": pandera.Column(float, nullable=True),
        "adjustment": pandera.Column(str, nullable=False),
    },
    unique=["session_date", "listing_id"],
    strict=False,
    coerce=False,
)


class GoldSnapshotError(ValueError):
    """Raised when a gold snapshot would be non-causal, ambiguous, or non-reproducible."""


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise GoldSnapshotError("available cutoff must be timezone-aware")
    return value.astimezone(timezone.utc)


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
        raise GoldSnapshotError(f"cannot write gold artifact {path}: {exc}") from exc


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
        raise GoldSnapshotError(f"cannot write gold parquet {path}: {exc}") from exc


def _load_silver_manifest(path: str | Path) -> DataBuildManifest:
    try:
        manifest = DataBuildManifest.model_validate_json(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GoldSnapshotError(f"cannot load silver manifest {path}: {exc}") from exc
    if manifest.layer != "silver" or manifest.validation_status != "passed":
        raise GoldSnapshotError("gold input must be a validated silver manifest")
    if len(manifest.output_objects) != 1:
        raise GoldSnapshotError("silver manifest must identify exactly one bar parquet")
    output = manifest.output_objects[0]
    if sha256_file(output.path) != output.sha256:
        raise GoldSnapshotError("silver bar parquet digest mismatch")
    return manifest


def _prepare_gold_frame(
    bars: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    available_cutoff_utc: datetime,
    adjustment: PriceAdjustment,
    start_session: str,
    end_session: str,
    calendar_name: str,
) -> pd.DataFrame:
    filtered = bars.copy()
    filtered = filtered[filtered["adjustment"].astype(str) == adjustment.value].copy()
    if filtered.empty:
        raise GoldSnapshotError(f"silver input contains no {adjustment.value} bars")
    duplicate = filtered.duplicated(["session_date", "listing_id"], keep=False)
    if duplicate.any():
        keys = (
            filtered.loc[duplicate, ["session_date", "listing_id"]]
            .drop_duplicates()
            .astype(str)
            .to_dict(orient="records")
        )
        raise GoldSnapshotError(f"multiple silver bars for gold session/listing: {keys}")

    bar_columns = [
        "session_date",
        "listing_id",
        "available_at_utc",
        "retrieved_at_utc",
        "ticker",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adjustment_version",
        "provider",
        "provider_record_id",
        "raw_object_sha256",
        "quality_flag",
        "rights_class",
    ]
    grid = build_eod_observation_grid(
        filtered[bar_columns],
        expected_observations=expected,
        start_session=start_session,
        end_session=end_session,
        available_cutoff_utc=available_cutoff_utc,
        calendar_name=calendar_name,
    )
    grid = grid.rename(
        columns={
            "available_at_utc": "bar_available_at_utc",
            "retrieved_at_utc": "bar_retrieved_at_utc",
        }
    )
    grid["schema_version"] = 1
    grid["adjustment"] = adjustment.value
    grid["available_cutoff_utc"] = pd.Timestamp(available_cutoff_utc)
    ordered = [field.name for field in GOLD_ARROW_SCHEMA]
    frame = grid.reindex(columns=ordered)

    observed = frame["observed"].astype(bool)
    required_values = frame.loc[observed, ["open", "high", "low", "close", "volume"]]
    if required_values.isna().any().any():
        raise GoldSnapshotError("observed gold rows must contain complete OHLCV values")
    if frame.loc[~observed, ["open", "high", "low", "close", "volume"]].notna().any().any():
        raise GoldSnapshotError("missing gold rows must not contain market values")
    try:
        GOLD_FRAME_SCHEMA.validate(frame, lazy=True)
    except SchemaErrors as exc:
        raise GoldSnapshotError(f"gold table validation failed: {exc.failure_cases}") from exc
    return frame


def materialize_eod_gold_snapshot(
    *,
    silver_manifest_path: str | Path,
    security_master_manifest_path: str | Path,
    root: str | Path,
    dataset_version: str,
    start_session: str,
    end_session: str,
    available_cutoff_utc: datetime,
    label_horizon_calendar_days: int = 30,
    calendar_name: str = DEFAULT_MARKET_CALENDAR,
    adjustment: PriceAdjustment = PriceAdjustment.RAW,
    environment_lock_path: str | Path = "uv.lock",
    code_commit: str | None = None,
) -> GoldSnapshotManifest:
    """Build one immutable, manifest-backed EOD gold observation snapshot."""

    cutoff = _aware_utc(available_cutoff_utc)
    silver_manifest_file = Path(silver_manifest_path)
    security_manifest_file = Path(security_master_manifest_path)
    silver = _load_silver_manifest(silver_manifest_file)
    security = load_security_master_manifest(security_manifest_file)
    if security.validation_status != "passed":
        raise GoldSnapshotError("security-master input must be validated")
    if security.available_cutoff_utc > cutoff:
        raise GoldSnapshotError("security-master cutoff exceeds the gold snapshot cutoff")

    listings, _ = read_security_master(security)
    expected = build_expected_eod_observations(
        listings,
        start_session=start_session,
        end_session=end_session,
        available_cutoff_utc=cutoff,
        calendar_name=calendar_name,
    )
    bars = parquet.read_table(silver.output_objects[0].path).to_pandas()
    frame = _prepare_gold_frame(
        bars,
        expected,
        available_cutoff_utc=cutoff,
        adjustment=adjustment,
        start_session=start_session,
        end_session=end_session,
        calendar_name=calendar_name,
    )
    completeness = eod_completeness_report(
        frame.assign(calendar_name=calendar_name),
        label_horizon_calendar_days=label_horizon_calendar_days,
    )

    silver_manifest_sha = sha256_file(silver_manifest_file)
    security_manifest_sha = sha256_file(security_manifest_file)
    lock_sha = sha256_file(environment_lock_path)
    seed = hashlib.sha256()
    for value in (
        dataset_version,
        start_session,
        end_session,
        cutoff.isoformat(),
        calendar_name,
        str(label_horizon_calendar_days),
        adjustment.value,
        silver_manifest_sha,
        security_manifest_sha,
        lock_sha,
        code_commit or "",
    ):
        seed.update(value.encode())
        seed.update(b"\n")
    snapshot_id = seed.hexdigest()[:24]
    output_dir = (
        Path(root)
        / "gold"
        / "eod_observations"
        / f"dataset_version={dataset_version}"
        / f"snapshot_id={snapshot_id}"
    )
    parquet_path = output_dir / "observations.parquet"
    completeness_path = output_dir / "completeness.json"
    table = arrow.Table.from_pandas(frame, schema=GOLD_ARROW_SCHEMA, preserve_index=False)
    if not parquet_path.exists():
        _write_parquet(table, parquet_path)
    completeness_payload = completeness.model_dump_json(indent=2) + "\n"
    if not completeness_path.exists():
        _atomic_write(completeness_path, completeness_payload.encode())

    rights_values = {
        RightsClass(value)
        for value in frame.loc[frame["rights_class"].notna(), "rights_class"].astype(str).tolist()
    }
    rights_values.update(security.rights_classes)
    generated_at = max(silver.generated_at_utc, security.generated_at_utc)
    manifest = GoldSnapshotManifest(
        snapshot_id=snapshot_id,
        dataset_version=dataset_version,
        generated_at_utc=generated_at,
        available_cutoff_utc=cutoff,
        start_session=completeness.start_session,
        end_session=completeness.end_session,
        calendar_name=calendar_name,
        label_rule=XNYS_LABEL_RULE_V1,
        label_horizon_calendar_days=label_horizon_calendar_days,
        adjustment=adjustment,
        security_master_build_id=security.build_id,
        source_objects=[
            ObjectDigest(
                path=str(silver_manifest_file.resolve()),
                sha256=silver_manifest_sha,
            ),
            ObjectDigest(
                path=str(security_manifest_file.resolve()),
                sha256=security_manifest_sha,
            ),
        ],
        output_objects=[
            ObjectDigest(
                path=str(parquet_path.resolve()),
                sha256=sha256_file(parquet_path),
                row_count=len(frame),
            ),
            ObjectDigest(
                path=str(completeness_path.resolve()),
                sha256=sha256_file(completeness_path),
            ),
        ],
        completeness=completeness,
        validation_status="passed",
        validation_messages=[
            "cutoff-visible security-master universe",
            "explicit expected session/listing observations",
            "no forward or backward market-value fill",
            f"single {adjustment.value} adjustment policy",
        ],
        rights_classes=sorted(rights_values, key=lambda value: value.value),
        code_commit=code_commit,
        environment_lock_sha256=lock_sha,
    )
    manifest_path = output_dir / "manifest.json"
    payload = manifest.model_dump_json(indent=2) + "\n"
    if manifest_path.exists():
        existing = GoldSnapshotManifest.model_validate_json(
            manifest_path.read_text(encoding="utf-8")
        )
        if existing != manifest:
            raise GoldSnapshotError(
                "existing gold manifest conflicts with deterministic snapshot ID"
            )
    else:
        _atomic_write(manifest_path, payload.encode())
    return manifest


def load_gold_snapshot_manifest(path: str | Path) -> GoldSnapshotManifest:
    try:
        manifest = GoldSnapshotManifest.model_validate_json(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise GoldSnapshotError(f"cannot load gold snapshot manifest {path}: {exc}") from exc
    for output in manifest.output_objects:
        if sha256_file(output.path) != output.sha256:
            raise GoldSnapshotError(f"gold output digest mismatch: {output.path}")
    return manifest


def gold_snapshot_reference(path: str | Path) -> GoldSnapshotReference:
    manifest_path = Path(path)
    manifest = load_gold_snapshot_manifest(manifest_path)
    return GoldSnapshotReference(
        manifest_path=str(manifest_path.resolve()),
        manifest_sha256=sha256_file(manifest_path),
        snapshot_id=manifest.snapshot_id,
        dataset_version=manifest.dataset_version,
        available_cutoff_utc=manifest.available_cutoff_utc,
        security_master_build_id=manifest.security_master_build_id,
        validation_status=manifest.validation_status,
        completeness=manifest.completeness,
    )
