"""Causal, mask-aware graph-tensor materialization from immutable gold observations."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as parquet

from marketreason.contracts.data import GoldSnapshotManifest, ObjectDigest

from .features import PRICE_FEATURE_NAMES
from .gold import load_gold_snapshot_manifest, sha256_file
from .sessions import label_session, sessions_in_range

GRAPH_TENSOR_SCHEMA_REVISION = "gold_graph_tensor_v1"
FEATURE_WINDOW_RULE_V1 = "inclusive_snapshot_session_no_imputation_v1"


class GraphTensorError(ValueError):
    """Raised when gold observations cannot produce causal graph tensors."""


@dataclass(frozen=True)
class GraphArrays:
    """Model-array contract with explicit price, node, and target masks."""

    price: np.ndarray  # [T, S, L, F], zero where price_mask is false
    text: np.ndarray  # [T, S, D], D may be zero while D-017 blocks news
    text_mask: np.ndarray  # [T, S] bool
    future_ret: np.ndarray  # [T, S] or [T, S, H], zero where label_mask is false
    dates: list[str]
    tickers: list[str]
    label_dates: list[str] | None = None
    price_mask: np.ndarray | None = None  # [T, S, L, F] bool
    node_mask: np.ndarray | None = None  # [T, S] bool; listing active at snapshot
    label_mask: np.ndarray | None = None  # [T, S] bool
    listing_ids: list[str] | None = None

    def __post_init__(self) -> None:
        if self.price.ndim != 4:
            raise GraphTensorError("price must be [T,S,L,F]")
        if self.text.ndim != 3:
            raise GraphTensorError("text must be [T,S,D]")
        if self.future_ret.ndim not in (2, 3):
            raise GraphTensorError("future_ret must be [T,S] or [T,S,H]")
        snapshots, nodes = self.price.shape[:2]
        if self.text.shape[:2] != (snapshots, nodes):
            raise GraphTensorError("text must align with price snapshots and nodes")
        if self.text_mask.shape != (snapshots, nodes):
            raise GraphTensorError("text_mask must be [T,S]")
        if self.future_ret.shape[:2] != (snapshots, nodes):
            raise GraphTensorError("future_ret must align with price snapshots and nodes")
        if len(self.dates) != snapshots:
            raise GraphTensorError("dates must align with snapshots")
        if len(self.tickers) != nodes:
            raise GraphTensorError("tickers must align with nodes")
        if self.label_dates is not None and len(self.label_dates) != snapshots:
            raise GraphTensorError("label_dates must align with snapshots")
        if self.price_mask is not None and self.price_mask.shape != self.price.shape:
            raise GraphTensorError("price_mask must have the same shape as price")
        if self.node_mask is not None and self.node_mask.shape != (snapshots, nodes):
            raise GraphTensorError("node_mask must be [T,S]")
        if self.label_mask is not None and self.label_mask.shape != (snapshots, nodes):
            raise GraphTensorError("label_mask must be [T,S]")
        if self.listing_ids is not None and len(self.listing_ids) != nodes:
            raise GraphTensorError("listing_ids must align with nodes")

    def resolved_price_mask(self) -> np.ndarray:
        if self.price_mask is None:
            return np.ones_like(self.price, dtype=bool)
        return self.price_mask.astype(bool, copy=False)

    def resolved_node_mask(self) -> np.ndarray:
        if self.node_mask is None:
            return np.ones(self.price.shape[:2], dtype=bool)
        return self.node_mask.astype(bool, copy=False)

    def resolved_label_mask(self) -> np.ndarray:
        if self.label_mask is None:
            return np.ones(self.future_ret.shape[:2], dtype=bool)
        return self.label_mask.astype(bool, copy=False)

    def resolved_listing_ids(self) -> list[str]:
        return list(self.listing_ids) if self.listing_ids is not None else list(self.tickers)


def _npy_bytes(value: np.ndarray) -> bytes:
    stream = io.BytesIO()
    np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)
    return stream.getvalue()


def graph_arrays_bytes(arrays: GraphArrays) -> bytes:
    """Serialize arrays into a deterministic, pickle-free NPZ payload."""

    payload = {
        "dates": np.asarray(arrays.dates, dtype=np.str_),
        "future_ret": arrays.future_ret.astype(np.float32),
        "label_mask": arrays.resolved_label_mask().astype(bool),
        "listing_ids": np.asarray(arrays.resolved_listing_ids(), dtype=np.str_),
        "mask": arrays.text_mask.astype(bool),
        "node_mask": arrays.resolved_node_mask().astype(bool),
        "price": arrays.price.astype(np.float32),
        "price_mask": arrays.resolved_price_mask().astype(bool),
        "text": arrays.text.astype(np.float32),
        "tickers": np.asarray(arrays.tickers, dtype=np.str_),
    }
    if arrays.label_dates is not None:
        payload["label_dates"] = np.asarray(arrays.label_dates, dtype=np.str_)

    stream = io.BytesIO()
    with zipfile.ZipFile(
        stream,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        for name in sorted(payload):
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, _npy_bytes(payload[name]), compress_type=zipfile.ZIP_DEFLATED)
    return stream.getvalue()


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as stream:
            temp_name = stream.name
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except OSError as exc:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
        raise GraphTensorError(f"cannot persist graph tensor artifact {path}: {exc}") from exc


def save_graph_arrays(path: str | Path, arrays: GraphArrays) -> None:
    path = Path(path)
    payload = graph_arrays_bytes(arrays)
    if path.exists():
        if path.read_bytes() != payload:
            raise GraphTensorError(
                f"existing graph arrays conflict with deterministic output: {path}"
            )
        return
    _atomic_write(path, payload)


def load_graph_arrays(path: str | Path) -> GraphArrays:
    """Load canonical arrays and legacy object-string NPZ artifacts."""

    try:
        with np.load(path, allow_pickle=True) as npz:
            label_dates = (
                [str(value) for value in npz["label_dates"].tolist()]
                if "label_dates" in npz.files
                else None
            )
            price = npz["price"].astype(np.float32)
            future_ret = npz["future_ret"].astype(np.float32)
            snapshots, nodes = price.shape[:2]
            return GraphArrays(
                price=price,
                text=npz["text"].astype(np.float32),
                text_mask=npz["mask"].astype(bool),
                future_ret=future_ret,
                dates=[str(value) for value in npz["dates"].tolist()],
                tickers=[str(value) for value in npz["tickers"].tolist()],
                label_dates=label_dates,
                price_mask=(
                    npz["price_mask"].astype(bool)
                    if "price_mask" in npz.files
                    else np.ones_like(price, dtype=bool)
                ),
                node_mask=(
                    npz["node_mask"].astype(bool)
                    if "node_mask" in npz.files
                    else np.ones((snapshots, nodes), dtype=bool)
                ),
                label_mask=(
                    npz["label_mask"].astype(bool)
                    if "label_mask" in npz.files
                    else np.ones(future_ret.shape[:2], dtype=bool)
                ),
                listing_ids=(
                    [str(value) for value in npz["listing_ids"].tolist()]
                    if "listing_ids" in npz.files
                    else [str(value) for value in npz["tickers"].tolist()]
                ),
            )
    except (OSError, ValueError, KeyError) as exc:
        raise GraphTensorError(f"cannot load graph arrays {path}: {exc}") from exc


def feature_schema_sha256(
    *,
    feature_schema_version: str,
    feature_names: list[str] | tuple[str, ...] = tuple(PRICE_FEATURE_NAMES),
) -> str:
    payload = json.dumps(
        {
            "schema_revision": GRAPH_TENSOR_SCHEMA_REVISION,
            "feature_schema_version": feature_schema_version,
            "feature_names": list(feature_names),
            "window_rule": FEATURE_WINDOW_RULE_V1,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def graph_tensor_build_id(
    *,
    gold_manifest_sha256: str,
    dataset_version: str,
    feature_schema_version: str,
    lookback: int,
    stride: int,
    topk: int,
    corr_window: int,
    use_abs_corr: bool,
    market_proxy_listing_id: str,
    environment_lock_sha256: str,
    code_commit: str,
) -> str:
    payload = {
        "schema_revision": GRAPH_TENSOR_SCHEMA_REVISION,
        "gold_manifest_sha256": gold_manifest_sha256,
        "dataset_version": dataset_version,
        "feature_schema_version": feature_schema_version,
        "feature_schema_sha256": feature_schema_sha256(
            feature_schema_version=feature_schema_version
        ),
        "lookback": lookback,
        "stride": stride,
        "topk": topk,
        "corr_window": corr_window,
        "use_abs_corr": use_abs_corr,
        "market_proxy_listing_id": market_proxy_listing_id,
        "environment_lock_sha256": environment_lock_sha256,
        "code_commit": code_commit,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()[:24]


def _gold_observation_digest(manifest: GoldSnapshotManifest) -> ObjectDigest:
    parquet_outputs = [
        output for output in manifest.output_objects if Path(output.path).suffix == ".parquet"
    ]
    if len(parquet_outputs) != 1:
        raise GraphTensorError("gold manifest must contain exactly one observation parquet")
    return parquet_outputs[0]


def _market_regime_features(frame: pd.DataFrame, observed: pd.Series) -> pd.DataFrame:
    close = frame["close"].astype(float)
    returns = np.log(close / close.shift(1))
    rv_20 = returns.rolling(20).std()
    mean_60 = close.rolling(60).mean()
    std_60 = close.rolling(60).std()
    rv_126 = returns.rolling(126).std()
    output = pd.DataFrame(
        {
            "MKT_RV_20": rv_20,
            "MKT_Trend_60": (close - mean_60) / (std_60 + 1e-12),
            "MKT_Drawdown_126": close / (close.rolling(126).max() + 1e-12) - 1.0,
            "MKT_RelVol_20_126": rv_20 / (rv_126 + 1e-12),
        },
        index=frame.index,
    ).replace([np.inf, -np.inf], np.nan)
    output.loc[~observed.astype(bool), :] = np.nan
    return output


def _listing_features(
    frame: pd.DataFrame,
    observed: pd.Series,
    regime: pd.DataFrame,
) -> pd.DataFrame:
    open_ = frame["open"].astype(float)
    high = frame["high"].astype(float)
    low = frame["low"].astype(float)
    close = frame["close"].astype(float)
    volume = frame["volume"].astype(float)
    returns = np.log(close / close.shift(1))
    mean_20 = close.rolling(20).mean()
    std_20 = close.rolling(20).std()
    mean_60 = close.rolling(60).mean()
    std_60 = close.rolling(60).std()
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low).abs(),
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    volume_positive = volume.where(volume > 0.0)
    delta = close.diff()
    gain = delta.where(delta.isna() | (delta > 0.0), 0.0).rolling(14).mean()
    loss = (-delta.where(delta.isna() | (delta < 0.0), 0.0)).rolling(14).mean()
    low_14 = low.rolling(14).min()
    high_14 = high.rolling(14).max()
    stochastic_k = 100.0 * (close - low_14) / (high_14 - low_14 + 1e-12)
    downside = returns.where(returns.isna() | (returns < 0.0), 0.0)

    output = pd.DataFrame(
        {
            "Log_Ret_1": returns,
            "Log_Ret_5": np.log(close / close.shift(5)),
            "Log_Ret_10": np.log(close / close.shift(10)),
            "Mom_20": close / close.shift(20) - 1.0,
            "Mom_60": close / close.shift(60) - 1.0,
            "RV_10": returns.rolling(10).std(),
            "RV_20": returns.rolling(20).std(),
            "RV_60": returns.rolling(60).std(),
            "Downside_RV_20": downside.rolling(20).std(),
            "Z_Close_20": (close - mean_20) / (std_20 + 1e-12),
            "Z_Close_60": (close - mean_60) / (std_60 + 1e-12),
            "EMA_Ratio_12_26": ema_12 / (ema_26 + 1e-12) - 1.0,
            "MACD": macd,
            "MACD_Signal": macd_signal,
            "MACD_Hist": macd - macd_signal,
            "TrueRange": true_range,
            "ATR_14": true_range.rolling(14).mean(),
            "HL_Range": (high - low) / (close + 1e-12),
            "OC_Range": (close - open_) / (open_ + 1e-12),
            "Log_Vol_Change": np.log(volume_positive / volume_positive.shift(1)),
            "Vol_Z_20": (
                (volume_positive - volume_positive.rolling(20).mean())
                / (volume_positive.rolling(20).std() + 1e-12)
            ),
            "RSI_14": 100.0 - (100.0 / (1.0 + gain / (loss + 1e-12))),
            "StochK_14": stochastic_k,
            "StochD_14": stochastic_k.rolling(3).mean(),
            "BB_Pos_20": (close - (mean_20 - 2.0 * std_20)) / (4.0 * std_20 + 1e-12),
        },
        index=frame.index,
    )
    output = output.join(regime, how="left")
    output = output.reindex(columns=PRICE_FEATURE_NAMES).replace([np.inf, -np.inf], np.nan)
    output.loc[~observed.astype(bool), :] = np.nan
    return output


def _listing_panel(
    frame: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    listing_id: str,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    rows = frame.loc[frame["listing_id"].astype(str) == listing_id].copy()
    rows["session_date"] = pd.to_datetime(rows["session_date"]).dt.tz_localize(None).dt.normalize()
    rows = rows.set_index("session_date").sort_index()
    active = pd.Series(False, index=sessions, dtype=bool)
    active.loc[active.index.intersection(rows.index)] = True
    rows = rows.reindex(sessions)
    observed = pd.Series(
        [bool(value) if pd.notna(value) else False for value in rows["observed"]],
        index=sessions,
        dtype=bool,
    )
    values = rows.reindex(columns=["open", "high", "low", "close", "volume"])
    values.loc[~observed, :] = np.nan
    return values, active, observed


def _ticker_labels(frame: pd.DataFrame, listing_ids: list[str]) -> list[str]:
    labels: list[str] = []
    ordered = frame.assign(
        session_date=pd.to_datetime(frame["session_date"]).dt.tz_localize(None).dt.normalize()
    ).sort_values("session_date")
    for listing_id in listing_ids:
        values = ordered.loc[
            (ordered["listing_id"].astype(str) == listing_id) & ordered["ticker"].notna(),
            "ticker",
        ].astype(str)
        labels.append(values.iloc[-1] if not values.empty else listing_id)
    return labels


def build_gold_graph_arrays(
    gold_manifest_path: str | Path,
    *,
    lookback: int,
    stride: int,
    market_proxy_listing_id: str,
) -> tuple[GraphArrays, GoldSnapshotManifest, ObjectDigest, int]:
    """Build masked arrays without writing or imputing any market value."""

    if lookback < 1 or stride < 1:
        raise GraphTensorError("lookback and stride must be positive")
    gold_manifest = load_gold_snapshot_manifest(gold_manifest_path)
    if gold_manifest.validation_status != "passed":
        raise GraphTensorError("gold snapshot must pass validation")
    observation_digest = _gold_observation_digest(gold_manifest)
    if sha256_file(observation_digest.path) != observation_digest.sha256:
        raise GraphTensorError("gold observation parquet digest mismatch")

    frame = parquet.read_table(observation_digest.path).to_pandas()
    required_columns = {
        "session_date",
        "listing_id",
        "ticker",
        "observed",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adjustment",
    }
    missing_columns = sorted(required_columns.difference(frame.columns))
    if missing_columns:
        raise GraphTensorError(f"gold observations are missing columns: {missing_columns}")
    if frame.duplicated(["session_date", "listing_id"]).any():
        raise GraphTensorError("gold observations contain duplicate session/listing rows")
    if set(frame["adjustment"].astype(str)) != {gold_manifest.adjustment.value}:
        raise GraphTensorError("gold observations mix or mismatch adjustment policies")

    sessions = sessions_in_range(
        gold_manifest.start_session.isoformat(),
        gold_manifest.end_session.isoformat(),
        calendar_name=gold_manifest.calendar_name,
    )
    sessions = sessions.tz_localize(None).normalize()
    listing_ids = sorted(frame["listing_id"].astype(str).unique().tolist())
    if market_proxy_listing_id not in listing_ids:
        raise GraphTensorError("market proxy listing is absent from the gold snapshot")

    values_by_listing: dict[str, pd.DataFrame] = {}
    observed_by_listing: dict[str, pd.Series] = {}
    active_by_listing: dict[str, pd.Series] = {}
    for listing_id in listing_ids:
        values, active, observed = _listing_panel(frame, sessions, listing_id)
        values_by_listing[listing_id] = values
        active_by_listing[listing_id] = active
        observed_by_listing[listing_id] = observed

    proxy_values = values_by_listing[market_proxy_listing_id]
    proxy_observed = observed_by_listing[market_proxy_listing_id]
    if not proxy_observed.any():
        raise GraphTensorError("market proxy has no observed gold bars")
    regime = _market_regime_features(proxy_values, proxy_observed)
    features_by_listing = {
        listing_id: _listing_features(
            values_by_listing[listing_id],
            observed_by_listing[listing_id],
            regime,
        )
        for listing_id in listing_ids
    }

    session_count = len(sessions)
    node_count = len(listing_ids)
    feature_count = len(PRICE_FEATURE_NAMES)
    feature_panel = np.full(
        (session_count, node_count, feature_count),
        np.nan,
        dtype=np.float64,
    )
    close_panel = np.full((session_count, node_count), np.nan, dtype=np.float64)
    active_panel = np.zeros((session_count, node_count), dtype=bool)
    for node_index, listing_id in enumerate(listing_ids):
        feature_panel[:, node_index, :] = features_by_listing[listing_id].to_numpy(dtype=float)
        close_panel[:, node_index] = values_by_listing[listing_id]["close"].to_numpy(dtype=float)
        active_panel[:, node_index] = active_by_listing[listing_id].to_numpy(dtype=bool)

    session_positions = {
        pd.Timestamp(session).normalize(): index for index, session in enumerate(sessions)
    }
    price_values: list[np.ndarray] = []
    price_masks: list[np.ndarray] = []
    node_masks: list[np.ndarray] = []
    future_returns: list[np.ndarray] = []
    label_masks: list[np.ndarray] = []
    snapshot_dates: list[str] = []
    label_dates: list[str] = []
    excluded_snapshot_count = 0
    for snapshot_index in range(lookback - 1, session_count, stride):
        snapshot_session = pd.Timestamp(sessions[snapshot_index]).normalize()
        target_session = label_session(
            snapshot_session,
            gold_manifest.label_horizon_calendar_days,
            calendar_name=gold_manifest.calendar_name,
        ).normalize()
        target_index = session_positions.get(target_session)
        if target_index is None:
            excluded_snapshot_count += 1
            continue
        base_close = close_panel[snapshot_index]
        target_close = close_panel[target_index]
        target_mask = (
            active_panel[snapshot_index]
            & np.isfinite(base_close)
            & np.isfinite(target_close)
            & (base_close > 0.0)
            & (target_close > 0.0)
        )
        if not target_mask.any():
            excluded_snapshot_count += 1
            continue
        window = feature_panel[snapshot_index - lookback + 1 : snapshot_index + 1]
        window = np.transpose(window, (1, 0, 2))
        window_mask = np.isfinite(window)
        price_values.append(np.where(window_mask, window, 0.0).astype(np.float32))
        price_masks.append(window_mask)
        node_masks.append(active_panel[snapshot_index].copy())
        returns = np.zeros(node_count, dtype=np.float32)
        returns[target_mask] = np.log(target_close[target_mask] / base_close[target_mask]).astype(
            np.float32
        )
        future_returns.append(returns)
        label_masks.append(target_mask)
        snapshot_dates.append(snapshot_session.strftime("%Y-%m-%d"))
        label_dates.append(target_session.strftime("%Y-%m-%d"))

    if not price_values:
        raise GraphTensorError(
            "gold snapshot has no trainable snapshots with exact-session labels; "
            "extend the range or reduce lookback/stride"
        )
    arrays = GraphArrays(
        price=np.stack(price_values),
        text=np.zeros((len(price_values), node_count, 0), dtype=np.float32),
        text_mask=np.zeros((len(price_values), node_count), dtype=bool),
        future_ret=np.stack(future_returns),
        dates=snapshot_dates,
        tickers=_ticker_labels(frame, listing_ids),
        label_dates=label_dates,
        price_mask=np.stack(price_masks),
        node_mask=np.stack(node_masks),
        label_mask=np.stack(label_masks),
        listing_ids=listing_ids,
    )
    if not np.isfinite(arrays.price).all() or not np.isfinite(arrays.future_ret).all():
        raise GraphTensorError("materialized graph values must be finite after explicit masking")
    return arrays, gold_manifest, observation_digest, excluded_snapshot_count


__all__ = [
    "FEATURE_WINDOW_RULE_V1",
    "GRAPH_TENSOR_SCHEMA_REVISION",
    "GraphArrays",
    "GraphTensorError",
    "build_gold_graph_arrays",
    "feature_schema_sha256",
    "graph_arrays_bytes",
    "graph_tensor_build_id",
    "load_graph_arrays",
    "save_graph_arrays",
]
