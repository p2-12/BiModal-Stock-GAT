# MarketReason Proposed Architecture

Status: staged system-MoE/adapter-MoE direction accepted; detailed contracts and experiments remain
subject to the gates in `DECISIONS.md` and `WORKPLAN.md`.

## Design stance

Build two related mixtures of experts rather than conflating them:

1. **System-level MoE:** an observable router chooses typed specialist experts and tools. This is the
   first vertical slice because it is debuggable, testable, and can reuse the current GAT.
2. **Model-level MoE:** a shared open-weight SLM uses routed specialist LoRA adapters after the
   tasks, datasets, tools, and evals are stable.

The language model explains, plans, retrieves, and calls tools. Deterministic code performs market
calculations, point-in-time retrieval, graph construction, and backtests. The existing GAT becomes a
quantitative expert and comparison baseline.

```mermaid
flowchart LR
    U["Web/API query"] --> C["Typed request + as-of cutoff"]
    C --> R["Budgeted expert router"]
    R --> Q["Quantitative / graph expert"]
    R --> N["News / event expert"]
    R --> F["Filings / fundamentals expert"]
    R --> K["Risk / regime expert"]
    Q --> T["Typed read-only tools"]
    N --> T
    F --> T
    K --> T
    T --> E["Point-in-time evidence store"]
    Q --> S["Synthesis + calibrated abstention"]
    N --> S
    F --> S
    K --> S
    S --> O["Forecast/explanation + trace"]
    O --> X["Exploration UI"]
    O --> V["Offline eval and replay"]
```

## Expert contracts

Every expert receives the same typed envelope: user intent, as-of time, entity set, evidence budget,
tool permissions, runtime constraints, and trace context. It returns:

- task-specific structured findings;
- evidence identifiers and source timestamps;
- confidence/calibration fields and uncertainty;
- assumptions, missing evidence, and abstention reason;
- tool calls and model/adapter version;
- router feedback signals suitable for offline evaluation.

Initial expert roles are deliberately heterogeneous:

- **Quantitative/graph:** current price features, correlation graph, GAT baseline, deterministic
  statistics, and forecast distributions.
- **News/event:** event extraction, entity linking, novelty, sentiment as one feature rather than a
  conclusion, and source disagreement.
- **Filings/fundamentals:** SEC retrieval, section comparison, financial tables, and point-in-time
  changes.
- **Risk/regime:** market regime, exposure, liquidity/volatility, concentration, scenario and
  uncertainty checks.
- **Synthesis:** reconcile opinions and conflicts, cite evidence, refuse unsupported precision, and
  produce the user-facing answer.

## Router

Start with rules/logistic baselines before an LLM router. Candidate router features include request
intent, asset/entity coverage, market regime, source availability/freshness, expert uncertainty,
historical expert performance for the task slice, latency/cost budget, and tool health.

The router must have a maximum expert/tool budget, an always-available safe fallback, explicit
abstention, load-balance metrics, and a replayable `RouteDecision`. Compare hard top-k, soft weighted
combination, and manager-style tool calling instead of assuming one is best.

## PRTGA attention hypothesis

**Provenance-Routed Temporal Graph Attention (PRTGA)** is a working name, not an established novelty
claim. It proposes sparse, causal attention across price patches, events, entities, and expert state.
For a permitted source token/node `j` and query `i`, a conceptual attention logit is:

```text
score(i,j) = q_i k_j / sqrt(d)
           + relation_bias(edge_type, signed_strength)
           + time_decay(event_time_i - event_time_j)
           + provenance_bias(source_quality, freshness)
           + regime_bias(current_regime)
```

A causal mask prevents future information, while a dynamic graph mask restricts cross-entity
attention to learned or point-in-time relations. Each bias must be independently switchable for
ablation. The mechanism should output compact relation/provenance summaries for exploration, with a
warning that attention weights alone are not causal explanations.

Closest themes already found include GATv2, temporal graph networks, dynamic/differential financial
graph transformers, attention routers, and mixture-of-depths. `WORKPLAN.md` therefore requires a
broader prior-art pass and measurable deltas before using the word novel.

## Tool boundary

Proposed read-only tool groups:

- market history/corporate actions and graph-neighbor lookup;
- SEC filing search, retrieval, section/table extraction, and comparison;
- news/event search with entity/time/source filters;
- deterministic calculator, portfolio exposure, and risk/scenario functions;
- leakage-safe historical replay/backtest;
- local evidence retrieval and artifact/model registry inspection.

Each tool result must carry `observed_at`, `effective_at`, `retrieved_at`, provider, request identity,
cache status, freshness, quality flags, and a structured error/degraded state.

## Package recommendations to validate

Core candidates:

- Pydantic v2 and `pydantic-settings` for contracts/configuration.
- Pydantic AI for model-neutral typed agents, tools, structured outputs, graphs, and evals; OpenAI
  Agents SDK is the strongest narrow alternative if the project becomes OpenAI-first.
- `httpx` and `tenacity` for async clients and bounded retry policies.
- DuckDB, PyArrow, and optionally Polars for point-in-time local analytics.
- PyTorch, PyTorch Geometric, Transformers, PEFT, TRL, Accelerate, and Safetensors for training.
- MLflow initially; OpenTelemetry-compatible traces for agent/tool runs.
- FastAPI plus Streamlit for the first slice; revisit the frontend when trace interactions are known.
- `uv`, Ruff, mypy, pytest, pytest-asyncio, Hypothesis, and response mocking/recording in development.

Optional runtime groups should isolate CUDA-only packages (`bitsandbytes`, `flash-attn`, vLLM) from
Apple/local options (MLX or llama.cpp bindings). Do not install all runtimes into one environment.

## Evaluation contract

Measure four layers separately:

- **Forecast:** MAE/RMSE, directional and class metrics, Brier score/ECE, uncertainty coverage, and
  walk-forward stability.
- **Financial simulation:** return relative to simple baselines, turnover/cost assumptions, maximum
  drawdown, Sortino/Sharpe with confidence intervals, and failure by market regime.
- **Agent/tool:** task correctness, evidence/citation support, stale-data rate, invalid arguments,
  retries/failures, latency, cost, and abstention quality.
- **Router/attention:** oracle regret, routing entropy and stability, expert utilization/load balance,
  specialization, compute, and component ablations.

Profitability is not the only gate, and backtest performance is not a safety or deployment claim.
