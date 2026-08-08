import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from marketreason.contracts.data import (
    CanonicalBar,
    EvidenceTimes,
    ListingRecord,
    PriceAdjustment,
    ProviderIdentifierMapping,
    QualityFlag,
)
from marketreason.data.canonical.storage import write_silver_bars
from marketreason.data.gold import materialize_eod_gold_snapshot
from marketreason.data.graph_tensors import (
    GraphArrays as CanonicalGraphArrays,
)
from marketreason.data.graph_tensors import (
    build_gold_graph_arrays,
    graph_arrays_bytes,
    load_graph_arrays,
    save_graph_arrays,
)
from marketreason.data.security_master import write_security_master_snapshot
from marketreason.data.sessions import sessions_in_range
from src.config import AppConfig, DataConfig, ModelConfig, TrainConfig
from src.data.graph_dataset import GraphArrays as LegacyGraphArrays
from src.data.graph_dataset import GraphSnapshotDataset
from src.data.scaling import PriceFeatureScaler
from src.pipeline.build_graph_tensors import materialize_graph_tensor_dataset

RAW_SHA = "b" * 64


def test_legacy_graph_array_contract_reexports_canonical_type():
    assert LegacyGraphArrays is CanonicalGraphArrays


def _listing(
    listing_id: str,
    valid_from: dt.date,
    valid_to: dt.date | None = None,
) -> ListingRecord:
    known = dt.datetime(2024, 10, 1, tzinfo=dt.timezone.utc)
    return ListingRecord(
        record_id=f"listing-record:{listing_id}",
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


def _mapping(
    listing_id: str,
    ticker: str,
    valid_from: dt.date,
    valid_to: dt.date | None = None,
    *,
    suffix: str = "v1",
) -> ProviderIdentifierMapping:
    known = dt.datetime(2024, 10, 1, tzinfo=dt.timezone.utc)
    return ProviderIdentifierMapping(
        record_id=f"mapping:{listing_id}:{suffix}",
        provider="fixture",
        identifier_type="ticker",
        provider_identifier=ticker,
        listing_id=listing_id,
        valid_from=valid_from,
        valid_to=valid_to,
        available_at_utc=known,
        retrieved_at_utc=known,
        raw_object_sha256=RAW_SHA,
    )


def _bar(
    listing_id: str,
    ticker: str,
    session: pd.Timestamp,
    *,
    ordinal: int,
    retrieved_at: dt.datetime,
) -> CanonicalBar:
    close = 80.0 + ordinal * 0.08 + (sum(ticker.encode()) % 17)
    available_at = dt.datetime.combine(
        session.date(),
        dt.time(22),
        tzinfo=dt.timezone.utc,
    )
    return CanonicalBar(
        issuer_id=f"issuer:{listing_id}",
        listing_id=listing_id,
        ticker=ticker,
        mic="XNAS",
        currency="USD",
        session_date=session.date(),
        times=EvidenceTimes(
            effective_at_utc=dt.datetime.combine(
                session.date(),
                dt.time(20),
                tzinfo=dt.timezone.utc,
            ),
            available_at_utc=available_at,
            retrieved_at_utc=max(retrieved_at, available_at),
        ),
        open=close - 0.4,
        high=close + 0.8,
        low=close - 0.9,
        close=close,
        volume=1_000_000 + ordinal * 1_000,
        adjustment=PriceAdjustment.RAW,
        provider="fixture",
        raw_object_sha256=RAW_SHA,
        quality_flag=QualityFlag.VERIFIED,
    )


def _gold_fixture(tmp_path: Path):
    start = dt.date(2024, 11, 1)
    end = dt.date(2025, 10, 31)
    cutoff = dt.datetime(2025, 11, 2, tzinfo=dt.timezone.utc)
    listings = [
        _listing("listing:proxy", start),
        _listing("listing:change", start),
        _listing("listing:reuse-old", start, dt.date(2025, 5, 30)),
        _listing("listing:reuse-new", dt.date(2025, 6, 2)),
        _listing("listing:ipo", dt.date(2025, 4, 1)),
    ]
    mappings = [
        _mapping("listing:proxy", "SPY", start),
        _mapping(
            "listing:change",
            "OLD",
            start,
            dt.date(2025, 6, 30),
            suffix="old",
        ),
        _mapping(
            "listing:change",
            "NEW",
            dt.date(2025, 7, 1),
            suffix="new",
        ),
        _mapping(
            "listing:reuse-old",
            "RRR",
            start,
            dt.date(2025, 5, 30),
        ),
        _mapping("listing:reuse-new", "RRR", dt.date(2025, 6, 2)),
        _mapping("listing:ipo", "IPO", dt.date(2025, 4, 1)),
    ]
    security = write_security_master_snapshot(
        listings,
        mappings,
        root=tmp_path,
        dataset_version="security-v1",
        available_cutoff_utc=cutoff,
    )
    security_manifest = (
        tmp_path
        / "silver"
        / "security_master"
        / "dataset_version=security-v1"
        / f"build_id={security.build_id}"
        / "manifest.json"
    )

    sessions = sessions_in_range(start.isoformat(), end.isoformat())
    bars = []
    for ordinal, session in enumerate(sessions):
        active = {
            "listing:proxy": "SPY",
            "listing:change": "OLD" if session.date() <= dt.date(2025, 6, 30) else "NEW",
        }
        if session.date() <= dt.date(2025, 5, 30):
            active["listing:reuse-old"] = "RRR"
        if session.date() >= dt.date(2025, 6, 2):
            active["listing:reuse-new"] = "RRR"
        if session.date() >= dt.date(2025, 4, 1):
            active["listing:ipo"] = "IPO"
        for listing_id, ticker in active.items():
            if listing_id == "listing:change" and session in {
                pd.Timestamp("2025-05-15"),
                pd.Timestamp("2025-07-07"),
            }:
                continue
            bars.append(
                _bar(
                    listing_id,
                    ticker,
                    session,
                    ordinal=ordinal,
                    retrieved_at=cutoff,
                )
            )
    silver = write_silver_bars(bars, root=tmp_path, dataset_version="silver-v1")
    silver_manifest = (
        tmp_path
        / "silver"
        / "bars"
        / "dataset_version=silver-v1"
        / f"manifest-{silver.build_id}.json"
    )
    lock_path = tmp_path / "uv.lock"
    lock_path.write_text("fixture-lock\n", encoding="utf-8")
    gold = materialize_eod_gold_snapshot(
        silver_manifest_path=silver_manifest,
        security_master_manifest_path=security_manifest,
        root=tmp_path,
        dataset_version="fixture-v1",
        start_session=start.isoformat(),
        end_session=end.isoformat(),
        available_cutoff_utc=cutoff,
        environment_lock_path=lock_path,
        code_commit="fixture",
    )
    gold_manifest = Path(gold.output_objects[0].path).parent / "manifest.json"
    return gold, gold_manifest, lock_path


def _config() -> AppConfig:
    return AppConfig(
        data=DataConfig(
            lookback=5,
            horizon=30,
            forecast_horizon_days=30,
            embargo_days=30,
            stride=1,
            corr_window=5,
            topk=2,
            dataset_version="fixture-v1",
            feature_schema_version="fixture-features-v1",
        ),
        model=ModelConfig(
            price_hidden=8,
            text_dim=8,
            fusion_dim=8,
            gat_hidden=8,
            gat_heads=2,
            gat_layers=1,
        ),
        train=TrainConfig(epochs=1, patience=1),
    )


def test_gold_graph_arrays_preserve_masks_identity_and_exact_labels(tmp_path):
    _gold, gold_manifest, _lock = _gold_fixture(tmp_path)
    arrays, _manifest, _observations, _excluded = build_gold_graph_arrays(
        gold_manifest,
        lookback=5,
        stride=1,
        market_proxy_listing_id="listing:proxy",
    )
    change = arrays.resolved_listing_ids().index("listing:change")
    old_reuse = arrays.resolved_listing_ids().index("listing:reuse-old")
    new_reuse = arrays.resolved_listing_ids().index("listing:reuse-new")

    missing_snapshot = arrays.dates.index("2025-05-15")
    assert arrays.node_mask[missing_snapshot, change]
    assert not arrays.price_mask[missing_snapshot, change, -1].any()
    assert not arrays.price[missing_snapshot, change, -1].any()
    following_snapshot = arrays.dates.index("2025-05-16")
    assert not arrays.price_mask[following_snapshot, change, -1, 0]

    holiday_snapshot = arrays.dates.index("2025-06-04")
    assert arrays.label_dates[holiday_snapshot] == "2025-07-07"
    assert not arrays.label_mask[holiday_snapshot, change]
    assert arrays.label_mask[holiday_snapshot, arrays.resolved_listing_ids().index("listing:proxy")]

    before_reuse = arrays.dates.index("2025-05-30")
    after_reuse = arrays.dates.index("2025-06-02")
    assert arrays.node_mask[before_reuse, old_reuse]
    assert not arrays.node_mask[before_reuse, new_reuse]
    assert not arrays.node_mask[after_reuse, old_reuse]
    assert arrays.node_mask[after_reuse, new_reuse]
    assert arrays.tickers[old_reuse] == arrays.tickers[new_reuse] == "RRR"
    assert arrays.tickers[change] == "NEW"

    dataset = GraphSnapshotDataset(
        arrays,
        topk=2,
        corr_window=5,
        text_dim=8,
    )
    missing_item = dataset[missing_snapshot]
    assert tuple(missing_item.text.shape) == (len(arrays.tickers), 8)
    assert change not in missing_item.edge_index.detach().cpu().numpy()
    assert not bool(missing_item.price_mask[change, -1].any())

    payload = graph_arrays_bytes(arrays)
    assert payload == graph_arrays_bytes(arrays)
    arrays_path = tmp_path / "graph_arrays.npz"
    save_graph_arrays(arrays_path, arrays)
    loaded = load_graph_arrays(arrays_path)
    assert arrays_path.read_bytes() == payload
    assert loaded.resolved_listing_ids() == arrays.resolved_listing_ids()
    assert np.array_equal(loaded.price_mask, arrays.price_mask)
    assert np.array_equal(loaded.node_mask, arrays.node_mask)
    assert np.array_equal(loaded.label_mask, arrays.label_mask)

    scaler = PriceFeatureScaler.fit_dataset(
        dataset,
        np.arange(len(dataset)),
        list(_manifest_feature_names()),
    )
    raw = arrays.price.astype(float)
    mask = arrays.price_mask
    expected_mean = np.nanmean(np.where(mask, raw, np.nan).reshape(-1, raw.shape[-1]), axis=0)
    assert np.allclose(scaler.mean, expected_mean)


def _manifest_feature_names() -> tuple[str, ...]:
    from marketreason.data.features import PRICE_FEATURE_NAMES

    return tuple(PRICE_FEATURE_NAMES)


def test_graph_tensor_manifest_is_idempotent_and_hash_binds_gold(tmp_path):
    gold, gold_manifest, lock_path = _gold_fixture(tmp_path)
    config = _config()
    first, first_path = materialize_graph_tensor_dataset(
        gold_manifest_path=gold_manifest,
        config=config,
        market_proxy_listing_id="listing:proxy",
        output_root=tmp_path / "artifacts-one",
        environment_lock_path=lock_path,
        code_commit="a" * 40,
    )
    repeated, repeated_path = materialize_graph_tensor_dataset(
        gold_manifest_path=gold_manifest,
        config=config,
        market_proxy_listing_id="listing:proxy",
        output_root=tmp_path / "artifacts-one",
        environment_lock_path=lock_path,
        code_commit="a" * 40,
    )
    rebuilt, _ = materialize_graph_tensor_dataset(
        gold_manifest_path=gold_manifest,
        config=config,
        market_proxy_listing_id="listing:proxy",
        output_root=tmp_path / "artifacts-two",
        environment_lock_path=lock_path,
        code_commit="a" * 40,
    )

    assert first == repeated
    assert first_path == repeated_path
    assert first.build_id == rebuilt.build_id
    assert first.gold_snapshot_id == gold.snapshot_id
    assert first.gold_to_tensor_lineage_verified is True
    assert first.output_sha256["arrays"] == rebuilt.output_sha256["arrays"]
    assert first.output_sha256["dataset"] == rebuilt.output_sha256["dataset"]
    assert first.mask_semantics["masked_value"].startswith("numeric cache stores zero")

    dataset_path = Path(first.versioned_outputs["dataset"])
    dataset = torch.load(dataset_path, map_location="cpu", weights_only=False)
    assert isinstance(dataset, GraphSnapshotDataset)
    assert dataset.arr.resolved_listing_ids() == first.listing_ids
    assert int(dataset.arr.resolved_label_mask().sum()) == first.shape_summary["valid_label_count"]
