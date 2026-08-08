from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import torch

from marketreason.config import Capability, MarketReasonSettings, require_capability
from marketreason.data.sessions import XNYS_LABEL_RULE_V1
from src.config import load_config
from src.data.build_arrays import build_graph_arrays
from src.data.graph_dataset import GraphSnapshotDataset, save_graph_arrays
from src.data.price_features import FEATURE_COLS


def _split_tickers(raw: str) -> list[str]:
    tickers = [part.strip().upper() for part in raw.split(",") if part.strip()]
    return list(dict.fromkeys(tickers))


def _copy_if_distinct(src: Path, dst: Path) -> None:
    src = src.resolve()
    dst = dst.resolve()
    if src == dst:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _shape_summary(arrays) -> dict[str, object]:
    return {
        "price": list(arrays.price.shape),
        "price_mask": list(arrays.resolved_price_mask().shape),
        "node_mask": list(arrays.resolved_node_mask().shape),
        "label_mask": list(arrays.resolved_label_mask().shape),
        "text": list(arrays.text.shape),
        "text_mask": list(arrays.text_mask.shape),
        "future_ret": list(arrays.future_ret.shape),
        "snapshot_count": len(arrays.dates),
        "ticker_count": len(arrays.tickers),
        "first_snapshot_date": arrays.dates[0] if arrays.dates else None,
        "latest_snapshot_date": arrays.dates[-1] if arrays.dates else None,
        "first_label_date": arrays.label_dates[0] if arrays.label_dates else None,
        "latest_label_date": arrays.label_dates[-1] if arrays.label_dates else None,
        "label_dates_present": arrays.label_dates is not None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a 30-calendar-day graph dataset.")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--tickers", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--cache-prices", default="artifacts/stooq_prices_cache.pkl")
    parser.add_argument("--output-arrays", default="artifacts/graph_arrays.npz")
    parser.add_argument("--output-dataset", default="artifacts/graph_dataset.pt")
    parser.add_argument("--version-dir", required=True)
    parser.add_argument(
        "--no-text",
        action="store_true",
        help="Compatibility flag; news is disabled while D-017 remains unresolved.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Permit an explicit provider request when the local price cache is incomplete.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config_dir)
    if args.live:
        if cfg.data.price_source != "stooq":
            raise SystemExit(
                "explicit live dataset builds are supported only for the stooq-prices capability"
            )
        require_capability(Capability.STOOQ_PRICES, MarketReasonSettings())
    tickers = _split_tickers(args.tickers)
    if not tickers:
        raise SystemExit("--tickers must contain at least one ticker")

    arrays = build_graph_arrays(
        tickers=tickers,
        start=args.start,
        end=args.end,
        lookback=cfg.data.lookback,
        horizon=cfg.data.horizon,
        stride=cfg.data.stride,
        use_text=False,
        forecast_horizon_days=cfg.data.forecast_horizon_days,
        cache_prices=args.cache_prices,
        price_source=cfg.data.price_source,
        market_proxy_ticker=cfg.data.market_proxy_ticker,
        allow_network=args.live,
    )
    if arrays.future_ret.ndim != 2:
        raise RuntimeError("30-calendar-day dataset must write scalar future_ret [T,S]")
    if arrays.label_dates is None:
        raise RuntimeError("30-calendar-day dataset must include label_dates")
    if arrays.price.shape[-1] != len(FEATURE_COLS):
        raise RuntimeError(
            f"feature count mismatch: arrays have {arrays.price.shape[-1]}, "
            f"FEATURE_COLS has {len(FEATURE_COLS)}"
        )

    output_arrays = Path(args.output_arrays)
    output_dataset = Path(args.output_dataset)
    version_dir = Path(args.version_dir)
    output_arrays.parent.mkdir(parents=True, exist_ok=True)
    output_dataset.parent.mkdir(parents=True, exist_ok=True)
    version_dir.mkdir(parents=True, exist_ok=True)

    save_graph_arrays(output_arrays, arrays)
    dataset = GraphSnapshotDataset(
        arrays=arrays,
        topk=cfg.data.topk,
        corr_window=cfg.data.corr_window,
        use_abs_corr=cfg.data.use_abs_corr,
        text_dim=cfg.model.text_dim,
    )
    torch.save(dataset, output_dataset)

    version_arrays = version_dir / "graph_arrays.npz"
    version_dataset = version_dir / "graph_dataset.pt"
    _copy_if_distinct(output_arrays, version_arrays)
    _copy_if_distinct(output_dataset, version_dataset)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": cfg.data.dataset_version,
        "feature_schema_version": cfg.data.feature_schema_version,
        "feature_names": list(FEATURE_COLS),
        "ticker_universe_requested": tickers,
        "ticker_universe_kept": arrays.tickers,
        "start": args.start,
        "end": args.end,
        "lookback": cfg.data.lookback,
        "forecast_horizon_days": cfg.data.forecast_horizon_days,
        "label_rule": XNYS_LABEL_RULE_V1,
        "stride": cfg.data.stride,
        "topk": cfg.data.topk,
        "corr_window": cfg.data.corr_window,
        "use_abs_corr": cfg.data.use_abs_corr,
        "use_text": False,
        "news_decision_gate": "D-017",
        "network_enabled": args.live,
        "price_source": cfg.data.price_source,
        "market_proxy_ticker": cfg.data.market_proxy_ticker,
        "cache_prices": str(Path(args.cache_prices)),
        "stable_outputs": {
            "arrays": str(output_arrays),
            "dataset": str(output_dataset),
        },
        "versioned_outputs": {
            "arrays": str(version_arrays),
            "dataset": str(version_dataset),
        },
        "shape_summary": _shape_summary(arrays),
    }
    manifest_path = version_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), **_shape_summary(arrays)}, indent=2))


if __name__ == "__main__":
    main()
