# Repository Audit

Audit date: 2026-07-17
Commit inspected: `bc4a947` on `main`

## Current system

The repository is a Python stock-research application with four main flows:

1. Market/news/filing providers build aligned price features, fixed text embeddings, temporal
   snapshots, and top-k correlation graphs.
2. An LSTM price encoder and projected FinBERT-style text vector are fused through a learned gate.
3. GATv2 layers propagate over correlation edges and produce 3-class plus return heads.
4. Training/MLflow pipelines create a serving bundle consumed by FastAPI and a four-tab Streamlit
   dashboard.

The current 30-calendar-day overhaul adds chronological embargoes, artifact manifests, calibration,
threshold/split files, strict serving, provider fixtures, and portfolio predictions.

## Assets worth preserving

- GATv2 quantitative baseline with signed/absolute correlation edge attributes.
- Provider protocols, offline parsing fixtures, source confidence, and ingestion timestamps.
- Feature-parity checks and artifact compatibility validation.
- Chronological splits and 30-day embargo support.
- Model bundle, calibration, thresholds, baseline metrics, and MLflow integration.
- FastAPI/Streamlit vertical slice and graph/source exploration concepts.

## Gaps relevant to the reframe

- This is not currently an LLM/SLM or MoE. Fusion is a scalar text gate followed by graph attention.
- Online graph assembly allocates zero-valued text embeddings while setting a news-presence mask, so
  news presence and news semantic content can diverge.
- The single-ticker `predict` method returns a historical target-label view; portfolio prediction is
  the path that can perform model inference.
- `app/backend/service.py` is a 419-line composition root that also owns data loading, MLflow,
  inference, monitoring, bundle validation, heuristic fallback, and response shaping.
- Contracts and settings mix dataclasses, manual validators, and Pydantic API schemas. Pydantic v2
  can unify boundaries without requiring tensors/internal training objects to become BaseModels.
- Provider HTTP calls are mostly synchronous and each module owns retry/error behavior differently.
- `requirements.txt` is unpinned; `pyproject.toml` has tool settings but no PEP 621 project/dependency
  metadata or lock file.
- CI uses Python 3.10, the Docker image uses 3.11, and the active shell had no test/lint/type-check
  commands installed.
- Generated artifacts/caches and tracked `.DS_Store` files obscure source state; there was no local
  `.gitignore` before the audit.
- Data/build and service modules are large enough that a big-bang rename would be risky.

## Dirty-tree warning

Before workspace files were added, Git reported 21 tracked files modified/deleted plus untracked
pipeline modules, provider fixtures/tests, caches, artifacts, and `mlflow.db`. These changes belong to
the existing workstream. Any cleanup or branch operation must preserve them.

## Migration leverage points

- Turn existing `NewsProvider`, `MarketDataProvider`, and service methods into typed tool adapters.
- Wrap `CorrWeightedGAT` behind a quantitative `Expert` interface instead of deleting it.
- Convert `DataConfig`, `ModelConfig`, `TrainConfig`, API schemas, provider records, and
  `ArtifactManifest` incrementally to Pydantic.
- Split backend composition into model runtime, artifact repository, expert orchestrator, trace
  repository, and transport mapper.
- Reuse provider fixtures as the first offline tool-evaluation corpus.
- Reuse the UI's four concepts, then add routing, tool, evidence, attention, replay, and comparison
  views.

## Baseline verification status

Attempted on 2026-07-17:

```text
pytest -q                 -> command not found
ruff check src app tests  -> command not found
mypy src app              -> command not found
```

This is an environment result, not a code failure or pass. The first approved implementation step
must create a reproducible environment and rerun the checks before structural moves.
