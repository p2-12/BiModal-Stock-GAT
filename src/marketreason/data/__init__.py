"""Point-in-time data primitives for MarketReason."""

from .features import PRICE_FEATURE_NAMES
from .gold import (
    GOLD_ARROW_SCHEMA,
    GoldSnapshotError,
    gold_snapshot_reference,
    load_gold_snapshot_manifest,
    materialize_eod_gold_snapshot,
)
from .graph_tensors import (
    FEATURE_WINDOW_RULE_V1,
    GRAPH_TENSOR_SCHEMA_REVISION,
    GraphArrays,
    GraphTensorError,
    build_gold_graph_arrays,
    feature_schema_sha256,
    graph_arrays_bytes,
    graph_tensor_build_id,
    load_graph_arrays,
    save_graph_arrays,
)
from .observations import (
    ObservationGridError,
    build_eod_observation_grid,
    eod_completeness_report,
)
from .security_master import (
    LISTING_ARROW_SCHEMA,
    MAPPING_ARROW_SCHEMA,
    SecurityMasterError,
    build_expected_eod_observations,
    load_security_master_manifest,
    read_security_master,
    resolve_security_master_records,
    write_security_master_snapshot,
)
from .sessions import (
    DEFAULT_MARKET_CALENDAR,
    XNYS_LABEL_RULE_V1,
    MarketCalendarError,
    label_session,
    sessions_in_range,
)

__all__ = [
    "DEFAULT_MARKET_CALENDAR",
    "GOLD_ARROW_SCHEMA",
    "GRAPH_TENSOR_SCHEMA_REVISION",
    "FEATURE_WINDOW_RULE_V1",
    "GraphArrays",
    "GoldSnapshotError",
    "GraphTensorError",
    "LISTING_ARROW_SCHEMA",
    "MAPPING_ARROW_SCHEMA",
    "ObservationGridError",
    "PRICE_FEATURE_NAMES",
    "SecurityMasterError",
    "XNYS_LABEL_RULE_V1",
    "MarketCalendarError",
    "build_eod_observation_grid",
    "build_expected_eod_observations",
    "build_gold_graph_arrays",
    "eod_completeness_report",
    "gold_snapshot_reference",
    "feature_schema_sha256",
    "graph_arrays_bytes",
    "graph_tensor_build_id",
    "label_session",
    "load_gold_snapshot_manifest",
    "load_graph_arrays",
    "load_security_master_manifest",
    "materialize_eod_gold_snapshot",
    "read_security_master",
    "resolve_security_master_records",
    "sessions_in_range",
    "save_graph_arrays",
    "write_security_master_snapshot",
]
