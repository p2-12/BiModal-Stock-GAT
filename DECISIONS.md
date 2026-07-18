# Project Decision Register

The project owner makes project-level decisions. Agents may research, recommend, and record
tradeoffs, but must not convert a proposal into a decision without explicit owner approval.

## Status definitions

- `proposed`: researched recommendation awaiting discussion.
- `owner-input-needed`: work is gated on the owner's choice.
- `accepted`: explicitly approved by the owner.
- `rejected`: explicitly declined by the owner.
- `superseded`: replaced by a later decision.

## Decision summary

Owner selections recorded on 2026-07-17 are shown in bold and marked `accepted`. D-017 was
intentionally left unresolved and remains `owner-input-needed`. D-022 supersedes the temporary
project label in D-006. D-023 asks the owner to select the package build backend; it does not block
source migration or RT-2/RT-3 work.

| ID | Decision | Recommendation | Alternatives | Status |
| --- | --- | --- | --- | --- |
| D-001 | Product boundary | **Research and portfolio decision-support workbench; no trade execution** | Paper-only model research; autonomous trading agent | accepted |
| D-002 | Rebuild strategy | **Stage 1: observable system-level MoE; Stage 2: LoRA-adapter MoE; do not pretrain an MoE from scratch** | Immediate adapter MoE; from-scratch sparse model | accepted |
| D-003 | Agent orchestration | **Pydantic AI because the project is Python-first, provider-neutral, typed, and evaluation-heavy** | OpenAI Agents SDK; custom Responses loop; LangGraph | accepted |
| D-004 | Base model/runtime | **Keep a provider-neutral interface and begin with one small open-weight instruct model plus one API reference model** | Local-only; API-only; multi-provider from day one | accepted |
| D-005 | Model size/hardware budget | **Choose only after target hardware, latency, privacy, and spend are known** | 3B-8B local SLM; 20B-class local/server model; hosted LLM | accepted |
| D-006 | Project/package name | Use `bimodal_moe` as a temporary planning label; choose a durable name before the module migration | Retain `BiModal-Stock-GAT`; new branded name | superseded |
| D-007 | Web application | **Preserve Streamlit for the first vertical slice, then decide whether richer trace exploration justifies a React/Next frontend** | Rebuild frontend immediately; Streamlit permanently | accepted |
| D-008 | Attention research | **Prototype Provenance-Routed Temporal Graph Attention (PRTGA) as a hypothesis and require prior-art/ablation evidence** | GATv2 baseline only; graph transformer; standard cross-attention | accepted |
| D-009 | Experiment tracking | **Retain MLflow initially and add agent/tool traces through OpenTelemetry-compatible instrumentation** | Replace with W&B; use Pydantic Logfire only | accepted |
| D-010 | Repository skill location | **Check the continuity skill into `.agents/skills/maintain-project-context`** | Personal skill under `~/.agents/skills` | accepted |
| D-011 | Environment/package manager | **Use `uv` with a PEP 621 `pyproject.toml`, lock file, and optional dependency groups** | Poetry; pip-tools; plain pip | accepted |
| D-012 | Professional data-source portfolio | **Run a U.S. EOD bakeoff with good free sources first; evaluate Tiingo next and Massive + Intrinio only for a later production-oriented tier while retaining SEC/FRED primary sources** | Alternative U.S. EOD vendor; paid-first portfolio | accepted |
| D-013 | Canonical analytical data layer | **Immutable raw payloads plus versioned Arrow/Parquet bronze-silver-gold datasets, DuckDB locally, and build manifests** | Postgres-only; warehouse-first; current pickle/NPZ artifacts | accepted |
| D-014 | Security identity and time model | **Internal issuer/listing IDs with dated provider mappings, CIK/FIGI/MIC enrichment, and `effective_at`/`available_at`/`retrieved_at` on evidence** | Ticker primary key; provider-specific identity only | accepted |
| D-015 | Data package baseline | **Pydantic boundaries, Pandera tables, pandas compatibility, HTTPX/Tenacity I/O, and exchange-aware calendars; benchmark Polars rather than mandate it** | pandas/requests only; immediate Polars rewrite; Spark | accepted |
| D-016 | Data orchestration | **Add Dagster after the first stable price/filing vertical slice; do not require Feast until online feature serving exists** | Prefect; custom CLI/cron; immediate Feast | accepted |
| D-017 | News rights and provider tier | Treat licensing, retention, display, redistribution, and model-training rights as a release gate; bake off Tiingo/Massive and Benzinga tiers | GDELT/Hugging Face only; other enterprise news RFP | owner-input-needed |
| D-018 | Initial market scope and cadence | **U.S. equities using end-of-day batch data first** | Global; intraday/real-time | accepted |
| D-019 | First implementation milestone | **Build the monitored retraining control loop before MoE, adapter, or attention implementation** | MoE vertical slice first; attention prototype first | accepted |
| D-020 | Retraining trigger and promotion governance | **Automate monitoring/eligibility; require owner action for challenger launch and champion promotion** | Fully manual loop; automated retraining/promotion | accepted |
| D-021 | Python runtime baseline | **Move the locked environment, CI, and containers to Python 3.12 with current mutually compatible package versions and preserve compatibility through the lock file and verification suite** | Retain Python 3.10; use Python 3.11 first | accepted |
| D-022 | Durable project/package identity | **Use `MarketReason` as the project name and `marketreason` as the distribution/import package** | Market Evidence Lab; Market Expert Mesh; retain the temporary label | accepted |
| D-023 | Python build backend | Use `uv_build` for the pure-Python `marketreason` distribution and revisit if native extensions or custom build hooks become necessary | Hatchling for flexible build hooks; Setuptools for the broadest legacy ecosystem | owner-input-needed |

## Accepted decisions

### D-018: Initial market scope and cadence

- Status: accepted
- Date: 2026-07-17
- Owner statement: “US only, lets keep it simple and keep it EOD.”
- Context: The first data and model loop needs a bounded market/session/delivery scope.
- Decision: The first build covers U.S. equities using end-of-day batch data. Global, intraday, and
  real-time data are out of scope.
- Consequences: Narrow provider evaluation to U.S. EOD coverage; use U.S. exchange sessions and a
  batch monitoring/retraining design. Provider budget remains open.
- Revisit when: The validated EOD system has a documented requirement that cannot be satisfied
  without another geography or cadence.

### D-019: First implementation milestone

- Status: accepted
- Date: 2026-07-17
- Owner statement: Focus first on a good retraining loop after initial training and validation, then
  monitor and retrain as needed when model drift appears.
- Context: The existing repository has training commands but lacks a complete monitoring,
  challenger-validation, promotion, and rollback control loop.
- Decision: Build and validate the U.S. EOD retraining control loop before MoE, adapter, or novel
  attention implementation.
- Consequences: Phase RT becomes the first build milestone. Drift is evidence for challenger
  evaluation, not automatic proof that promotion is beneficial.
- Revisit when: The loop completes its exit criteria and can reproduce training, drift decisions,
  champion/challenger evaluation, promotion, and rollback.

### D-020: Retraining trigger and promotion governance

- Status: accepted
- Date: 2026-07-17
- Owner statement: “I approve D-020.”
- Context: Monitoring, challenger creation, and champion promotion have different cost and risk, so
  they require separate automation boundaries.
- Decision: Automate U.S. EOD monitoring and retraining-eligibility decisions. Initially require an
  owner action to launch a challenger training run and always require owner approval before moving
  the `champion` alias.
- Consequences: Drift can create an auditable eligibility alert but cannot spend training resources
  or change the served model by itself. Promotion remains gated by the full validation report,
  atomic publication, smoke tests, and rollback readiness.
- Revisit when: Several shadow retraining cycles and rollback drills demonstrate reliable triggers,
  bounded cost, reproducible gates, and safe failure handling.

### D-021: Python runtime baseline

- Status: accepted
- Date: 2026-07-17
- Owner statement: Move to a newer Python/package environment while maintaining compatibility; the
  selected alternative specifies moving directly to Python 3.12.
- Context: The repository previously mixed Python 3.10 CI, a Python 3.11 container, and incomplete
  local environments.
- Decision: Use Python 3.12 for the first uv-locked environment and align CI and containers to it.
  Resolve current mutually compatible dependency versions into `uv.lock` and verify behavior rather
  than preserving old versions by default.
- Consequences: Update `requires-python`, CI, and Docker together. Package upgrades must pass the
  baseline suite and compatibility failures must be fixed or explicitly documented.
- Revisit when: A required GNN/LLM dependency cannot support Python 3.12 or a later runtime offers a
  measured benefit with a passing compatibility matrix.

### D-022: Durable project and package identity

- Status: accepted
- Date: 2026-07-17
- Owner statement: “Feel free to make it something more correct based on the reframe.”
- Context: D-006 deliberately made `bimodal_moe` temporary and required a durable identity before
  the module migration. The project now spans evidence provenance, system- and adapter-level expert
  routing, typed tools, graph/model research, retraining operations, and a web exploration surface.
- Decision: Use **MarketReason** as the user-facing project name. Use `marketreason` for the Python
  distribution and eventual top-level import package. Describe it as an evidence-routed market
  intelligence research workbench.
- Consequences: New modules migrate under `src/marketreason/`; project-facing API/UI/package
  metadata adopts MarketReason. Keep `bimodal-stock-gat` only where it identifies the recoverable
  legacy experiment/model registry baseline until a compatibility migration is implemented.
- Revisit when: A public release requires formal trademark/legal clearance, or the product leaves
  market research and decision support for a materially different domain.

## Owner input needed

### D-023: Python package build backend

- Status: owner-input-needed
- Date proposed: 2026-07-17
- Context: The first modules now live under `src/marketreason/`, but `[tool.uv] package = false`
  intentionally prevents editable installation and the final top-level `marketreason` import. A
  PEP 517 backend is required to build and install the distribution from the approved src layout.
- Recommendation: Select `uv_build`. MarketReason is currently pure Python, the repository already
  standardizes on uv, and uv's backend defaults to the exact `src/marketreason/` layout while
  validating that only the intended module is packaged.
- Alternatives: Select Hatchling if custom build hooks or a more flexible file layout are expected
  soon. Select Setuptools if maximum compatibility with legacy packaging extensions is more
  important than the narrower validated build.
- Consequences: Approval enables build-backend configuration and canonical `marketreason.*` imports
  for dependency-clean modules. A clean wheel remains gated until shipped modules no longer import
  transitional `src.*` code. The decision does not add runtime dependencies or publish to PyPI.
- Revisit when: The project adds compiled extension modules, custom build steps, or a workspace
  layout the selected backend cannot express cleanly.

## Decision record template

Copy this section when a decision is accepted.

```markdown
## D-NNN: Title

- Status: accepted
- Date: YYYY-MM-DD
- Owner statement: <short quote or faithful summary of approval>
- Context: <why the decision is needed>
- Decision: <what is now authoritative>
- Consequences: <tradeoffs and follow-up work>
- Revisit when: <trigger, not an arbitrary date>
```
