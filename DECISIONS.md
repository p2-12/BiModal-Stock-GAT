# Project Decision Register

The project owner makes project-level decisions. Agents may research, recommend, and record
tradeoffs, but must not convert a proposal into a decision without explicit owner approval.
Commit-level implementation evidence is indexed in `docs/implementation-history.md`; a commit never
constitutes approval by itself.

## Status definitions

- `proposed`: researched recommendation awaiting discussion.
- `owner-input-needed`: work is gated on the owner's choice.
- `accepted`: explicitly approved by the owner.
- `rejected`: explicitly declined by the owner.
- `superseded`: replaced by a later decision.

## Decision summary

Owner selections recorded on 2026-07-17 are shown in bold and marked `accepted`. D-017 was
intentionally left unresolved and remains `owner-input-needed`. D-022 supersedes the temporary
project label in D-006. On 2026-07-30 the owner approved the RT-2 implementation plan, including
`uv_build` as the package backend in D-023, then approved the local-first configuration and
connection lifecycle in D-024.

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
| D-023 | Python build backend | **Use `uv_build` for the pure-Python `marketreason` distribution and revisit if native extensions or custom build hooks become necessary** | Hatchling for flexible build hooks; Setuptools for the broadest legacy ecosystem | accepted |
| D-024 | Configuration and connection lifecycle | **Run locally with optional Docker; use ignored `.env.local` plus environment overrides and capability gates before live connections** | Shell-only local configuration; shared/remote deployment now | accepted |

## Detailed decision records

Records D-001 through D-016 below were reconstructed on 2026-07-30 from the accepted summary,
contemporaneous repository notes, and implementation evidence. This improves traceability without
inventing owner language or creating a new approval. Where the exact owner statement was not
preserved, the approval-evidence field says so explicitly.

### D-001: Product boundary

- Status: accepted
- Date: 2026-07-17
- Approval evidence: The owner selected the research and portfolio decision-support boundary; the
  exact statement is not preserved in the repository.
- Context: The reframe needed a firm product and risk boundary before agent and model work.
- Decision: Build a research and portfolio decision-support workbench with no trade execution.
- Rationale: A bounded research surface supports evidence exploration without silently introducing
  execution, advisory, or brokerage responsibilities.
- Alternatives: Paper-only model research; autonomous trading agent.
- Consequences: Outputs must be framed as research decision support, not financial advice, and no
  autonomous trade execution may be added without a new owner decision.
- Evidence: `README.md`, `AGENTS.md`, and `docs/knowledge/research-notes.md`.
- Implementation evidence: The README, repository contract, API copy, and governance skills preserve
  the research-only boundary.
- Revisit when: The owner proposes a materially different product or execution scope.
- History: Accepted on 2026-07-17; rationale record reconstructed on 2026-07-30.

### D-002: Rebuild strategy

- Status: accepted
- Date: 2026-07-17
- Approval evidence: The owner selected the staged system-MoE then adapter-MoE direction; the exact
  statement is not preserved in the repository.
- Context: The existing GAT baseline must remain useful while an observable MoE system is built.
- Decision: Build an observable system-level MoE first, then a LoRA-adapter MoE; do not pretrain an
  MoE from scratch.
- Rationale: Staging exposes expert, tool, routing, and evaluation contracts before committing to
  adapter training, while preserving the current model as a measurable baseline.
- Alternatives: Immediate adapter MoE; from-scratch sparse model.
- Consequences: System contracts, traces, and baselines precede adapter work; from-scratch pretraining
  remains out of scope.
- Evidence: `docs/proposed-architecture.md` and `docs/knowledge/research-notes.md`.
- Implementation evidence: `WORKPLAN.md` sequences the system-level MoE before adapter work.
- Revisit when: The system-level slice passes its evaluation gates and measured adapter requirements
  are available.
- History: Accepted on 2026-07-17; rationale record reconstructed on 2026-07-30.

### D-003: Agent orchestration

- Status: accepted
- Date: 2026-07-17
- Approval evidence: The owner selected Pydantic AI; the exact statement is not preserved in the
  repository.
- Context: The Python-first system requires typed, provider-neutral agent and tool boundaries.
- Decision: Use Pydantic AI for orchestration.
- Rationale: Its typed Python contracts and provider-neutral design fit the evaluation-heavy target
  better than adding a second stateful orchestration layer at this stage.
- Alternatives: OpenAI Agents SDK; custom Responses loop; LangGraph.
- Consequences: Orchestration code must remain behind project ports, and another framework requires a
  recorded reason.
- Evidence: `docs/knowledge/research-notes.md` and `docs/proposed-architecture.md`.
- Implementation evidence: The `agents` dependency group contains Pydantic AI; orchestration code has
  not yet been implemented.
- Revisit when: A required workflow cannot be expressed or evaluated through the approved boundary.
- History: Accepted on 2026-07-17; rationale record reconstructed on 2026-07-30.

### D-004: Base model and runtime

- Status: accepted
- Date: 2026-07-17
- Approval evidence: The owner selected a provider-neutral runtime with one local and one API
  reference model; the exact statement is not preserved in the repository.
- Context: Model quality, privacy, cost, and latency need comparison without vendor lock-in.
- Decision: Keep a provider-neutral interface and begin with one small open-weight instruct model
  plus one API reference model.
- Rationale: Two bounded references permit empirical quality/cost comparison while keeping the
  application contract independent of either runtime.
- Alternatives: Local-only; API-only; multi-provider from day one.
- Consequences: Runtime-specific details stay behind ports; model identities remain unselected until
  D-005 inputs are known.
- Evidence: `docs/knowledge/research-notes.md` and `docs/proposed-architecture.md`.
- Implementation evidence: Provider-neutral runtime ports remain a Phase 1 work item.
- Revisit when: Target hardware, privacy, latency, and spend constraints are measured.
- History: Accepted on 2026-07-17; rationale record reconstructed on 2026-07-30.

### D-005: Model size and hardware budget

- Status: accepted
- Date: 2026-07-17
- Approval evidence: The owner accepted deferring model size until operating constraints are known;
  the exact statement is not preserved in the repository.
- Context: No target hardware, latency, privacy, or spend envelope was established.
- Decision: Select model size only after those constraints are measured.
- Rationale: Choosing a parameter class without an operating envelope would turn an unknown into a
  costly architecture assumption.
- Alternatives: 3B-8B local SLM; 20B-class local/server model; hosted LLM.
- Consequences: The runtime interface may proceed, but a concrete base model selection remains
  intentionally open.
- Evidence: `docs/knowledge/research-notes.md` and `HANDOFF.md`.
- Implementation evidence: No base-model dependency or serving runtime has been selected.
- Revisit when: Hardware, latency, privacy, and spend requirements are available.
- History: Accepted as an explicit deferral on 2026-07-17; rationale record reconstructed on
  2026-07-30.

### D-006: Temporary project/package name

- Status: superseded
- Date: 2026-07-17
- Approval evidence: The temporary `bimodal_moe` label was recorded pending a durable identity; the
  exact owner statement is not preserved.
- Context: Planning needed a temporary module label before the reframe had a durable name.
- Decision: Use `bimodal_moe` only as a temporary planning label.
- Rationale: A temporary name allowed architecture planning without forcing a premature public or
  package identity.
- Alternatives: Retain `BiModal-Stock-GAT`; choose a new branded name immediately.
- Consequences: D-022 replaces this label with MarketReason/`marketreason`.
- Evidence: D-022, `README.md`, and `docs/proposed-architecture.md`.
- Implementation evidence: Project-facing metadata now uses MarketReason; legacy names remain only
  for compatibility.
- Revisit when: Not applicable; D-022 is authoritative unless it is superseded.
- History: Accepted as temporary on 2026-07-17 and superseded by D-022 on 2026-07-17; rationale
  record reconstructed on 2026-07-30.

### D-007: Web application

- Status: accepted
- Date: 2026-07-17
- Approval evidence: The owner selected Streamlit for the first vertical slice; the exact statement
  is not preserved in the repository.
- Context: The current application already provides a Streamlit exploration surface.
- Decision: Preserve Streamlit for the first vertical slice, then evaluate a React/Next frontend
  only if richer trace exploration justifies it.
- Rationale: Preserving the working surface keeps the first slice focused on evidence and contracts
  while leaving a measured upgrade path.
- Alternatives: Rebuild the frontend immediately; retain Streamlit permanently.
- Consequences: UI migration is not part of the current foundation; a richer frontend requires
  evidence and owner approval.
- Evidence: `docs/proposed-architecture.md`, `README.md`, and `app/`.
- Implementation evidence: The Streamlit application remains the active web surface.
- Revisit when: Trace exploration requirements exceed the retained UI and a prototype demonstrates
  the benefit.
- History: Accepted on 2026-07-17; rationale record reconstructed on 2026-07-30.

### D-008: Attention research

- Status: accepted
- Date: 2026-07-17
- Approval evidence: The owner selected PRTGA as an evidence-gated hypothesis; the exact statement
  is not preserved in the repository.
- Context: The reframe proposes an attention mechanism but lacks completed prior-art and ablation
  evidence.
- Decision: Prototype Provenance-Routed Temporal Graph Attention as a research hypothesis and
  require prior-art and ablation gates before any novelty claim.
- Rationale: Explicit baselines and falsifiable ablations prevent architecture preference from being
  presented as research evidence.
- Alternatives: GATv2 baseline only; graph transformer; standard cross-attention.
- Consequences: Documentation must use “research hypothesis,” preserve simpler baselines, and record
  negative results.
- Evidence: `docs/knowledge/research-notes.md`, `docs/proposed-architecture.md`, and `WORKPLAN.md`.
- Implementation evidence: The work plan contains prior-art and ablation gates; no novelty claim is
  made.
- Revisit when: The prior-art review and planned ablations are complete.
- History: Accepted on 2026-07-17; rationale record reconstructed on 2026-07-30.

### D-009: Experiment tracking

- Status: accepted
- Date: 2026-07-17
- Approval evidence: The owner selected MLflow plus OpenTelemetry-compatible traces; the exact
  statement is not preserved in the repository.
- Context: Model artifacts and metrics already use MLflow, while agent/tool activity needs richer
  traces.
- Decision: Retain MLflow initially and add OpenTelemetry-compatible instrumentation for agent and
  tool traces.
- Rationale: This preserves working model lineage while adding interoperable operational evidence
  rather than replacing one concern with another product.
- Alternatives: Replace with W&B; use Pydantic Logfire only.
- Consequences: Model and agent traces need shared run/decision identifiers and documented local
  storage behavior.
- Evidence: `docs/knowledge/research-notes.md`, `docs/knowledge/repository-audit.md`, and
  `docs/proposed-architecture.md`.
- Implementation evidence: MLflow remains in the model dependency group; agent tracing is not yet
  implemented.
- Revisit when: Integrated trace requirements or operating evidence show the pair is insufficient.
- History: Accepted on 2026-07-17; rationale record reconstructed on 2026-07-30.

### D-010: Repository skill location

- Status: accepted
- Date: 2026-07-17
- Approval evidence: The owner selected a repository-local continuity skill; the exact statement is
  not preserved in the repository.
- Context: Long-running repository work needs versioned, shareable operating context.
- Decision: Store the continuity skill at `.agents/skills/maintain-project-context`.
- Rationale: A repo-local skill travels with the project, can be reviewed with code, and avoids
  relying on one workstation.
- Alternatives: Personal skill under `~/.agents/skills`.
- Consequences: Project-specific workflow belongs in the repository; personal generic skills remain
  workstation-local.
- Evidence: `AGENTS.md` and `.agents/skills/maintain-project-context/`.
- Implementation evidence: The continuity skill and read-only checker are present in the repository.
- Revisit when: The project adopts a different versioned agent-skill distribution mechanism.
- History: Accepted and implemented on 2026-07-17; rationale record reconstructed on 2026-07-30.

### D-011: Environment and package manager

- Status: accepted
- Date: 2026-07-17
- Approval evidence: The owner selected uv with PEP 621 and a lock file; the exact statement is not
  preserved in the repository.
- Context: The previous environment declarations were incomplete and inconsistent.
- Decision: Use uv, a PEP 621 `pyproject.toml`, `uv.lock`, and optional dependency groups.
- Rationale: One locked declaration gives local, CI, and container workflows a reproducible
  dependency contract.
- Alternatives: Poetry; pip-tools; plain pip.
- Consequences: Runtime dependencies belong in `pyproject.toml`; `requirements.txt` is legacy only.
- Evidence: `docs/knowledge/python-packaging.md`, `pyproject.toml`, and `uv.lock`.
- Implementation evidence: Python 3.12 uv sync, tests, lint, type checks, and lock validation pass.
- Revisit when: uv cannot support a required packaging or workspace constraint.
- History: Accepted on 2026-07-17; rationale record reconstructed on 2026-07-30.

### D-012: Professional data-source portfolio

- Status: accepted
- Date: 2026-07-17
- Approval evidence: The owner selected a free-first U.S. EOD bakeoff and staged paid evaluation;
  the exact statement is not preserved in the repository.
- Context: The project needs reproducible market, filing, macro, and later news evidence without
  silently committing to a vendor.
- Decision: Run a free-source U.S. EOD bakeoff first, evaluate Tiingo next, reserve
  Massive/Intrinio for a later production tier, and retain SEC/FRED primary sources.
- Rationale: Measured samples establish quality and engineering fit before cost or provider lock-in,
  while primary public sources preserve authoritative filing and macro evidence.
- Alternatives: Alternative U.S. EOD vendor; paid-first portfolio.
- Consequences: Adapters stay provider-neutral; selection requires scored fixtures and applicable
  rights review.
- Evidence: `docs/knowledge/professional-data-stack.md`.
- Implementation evidence: The canonical data slice is provider-shaped but explicitly does not
  select its fixture source.
- Revisit when: Bakeoff evidence, business-use terms, and operating requirements are available.
- History: Accepted on 2026-07-17; rationale record reconstructed on 2026-07-30.

### D-013: Canonical analytical data layer

- Status: accepted
- Date: 2026-07-17
- Approval evidence: The owner selected immutable raw plus versioned Arrow/Parquet layers and
  DuckDB; the exact statement is not preserved in the repository.
- Context: Pickle/NPZ artifacts do not provide sufficient provenance, schema, or point-in-time
  reproducibility.
- Decision: Use immutable raw payloads, versioned bronze/silver/gold Arrow/Parquet datasets, DuckDB
  locally, and build manifests.
- Rationale: Content-addressed raw evidence and schema-bearing analytical layers make each dataset
  reconstructible and inspectable.
- Alternatives: Postgres-only; warehouse-first; current pickle/NPZ artifacts.
- Consequences: Every build records source and schema identity; generated data remains outside Git.
- Evidence: `docs/knowledge/professional-data-stack.md`.
- Implementation evidence: The RT-2 slice writes immutable bronze data, Parquet silver/gold data,
  manifests, and DuckDB cutoff queries. The gold-to-tensor bridge adds deterministic, explicit-mask
  numerical caches whose manifest binds the canonical gold inputs and output hashes.
- Revisit when: Scale or multi-user operation demonstrates a warehouse requirement.
- History: Accepted on 2026-07-17; rationale record reconstructed on 2026-07-30.

### D-014: Security identity and time model

- Status: accepted
- Date: 2026-07-17
- Approval evidence: The owner selected stable internal identity and three evidence time axes; the
  exact statement is not preserved in the repository.
- Context: Tickers change and vendor facts can be revised or arrive after their effective date.
- Decision: Use internal issuer/listing IDs, dated provider mappings, CIK/FIGI/MIC enrichment, and
  `effective_at`/`available_at`/`retrieved_at`.
- Rationale: Stable identity and availability time are required to prevent ticker ambiguity and
  future-information leakage.
- Alternatives: Ticker primary key; provider-specific identity only.
- Consequences: Historical joins must honor listing validity and `available_at`; provider mappings
  are dated evidence.
- Evidence: `docs/knowledge/professional-data-stack.md`.
- Implementation evidence: Canonical Pydantic records and cutoff-aware DuckDB queries implement the
  first portion of this model.
- Revisit when: A broader asset-class or symbology requirement cannot fit the approved identifiers.
- History: Accepted on 2026-07-17; rationale record reconstructed on 2026-07-30.

### D-015: Data package baseline

- Status: accepted
- Date: 2026-07-17
- Approval evidence: The owner selected the typed Python data package baseline; the exact statement
  is not preserved in the repository.
- Context: Provider boundaries, analytical tables, HTTP behavior, and market sessions need explicit
  contracts.
- Decision: Use Pydantic, Pandera, pandas compatibility, HTTPX/Tenacity, and exchange-aware
  calendars; benchmark Polars rather than mandate it.
- Rationale: The selected tools cover typed boundaries, table validation, resilient I/O, and causal
  sessions while avoiding an unmeasured rewrite.
- Alternatives: pandas/requests only; immediate Polars rewrite; Spark.
- Consequences: Polars adoption requires benchmark evidence; provider I/O stays behind adapters.
- Evidence: `docs/knowledge/professional-data-stack.md` and `pyproject.toml`.
- Implementation evidence: The locked environment and RT-2 canonical slice use the approved
  packages.
- Revisit when: Measured performance or scale requires another execution engine.
- History: Accepted on 2026-07-17; rationale record reconstructed on 2026-07-30.

### D-016: Data orchestration

- Status: accepted
- Date: 2026-07-17
- Approval evidence: The owner selected deferred Dagster adoption and no immediate Feast; the exact
  statement is not preserved in the repository.
- Context: Orchestration before stable asset and provider contracts would encode churn.
- Decision: Add Dagster after the first stable price/filing vertical slice; defer Feast until online
  feature serving exists.
- Rationale: A stable slice provides real partitions, retries, freshness, and backfill semantics for
  orchestration to manage.
- Alternatives: Prefect; custom CLI/cron; immediate Feast.
- Consequences: Current commands remain explicit and idempotent; a second orchestrator requires a
  recorded reason.
- Evidence: `docs/knowledge/professional-data-stack.md` and `WORKPLAN.md`.
- Implementation evidence: Dagster and Feast have not been added; Phase RT defines the prerequisite
  slice.
- Revisit when: The stable price/filing slice meets its exit criteria or online serving is required.
- History: Accepted on 2026-07-17; rationale record reconstructed on 2026-07-30.

### D-018: Initial market scope and cadence

- Status: accepted
- Date: 2026-07-17
- Owner statement: “US only, lets keep it simple and keep it EOD.”
- Context: The first data and model loop needs a bounded market/session/delivery scope.
- Decision: The first build covers U.S. equities using end-of-day batch data. Global, intraday, and
  real-time data are out of scope.
- Rationale: A single market and daily cadence keeps calendar, provider, monitoring, and retraining
  behavior measurable during the first control-loop slice.
- Alternatives: Global markets; intraday or real-time operation.
- Consequences: Narrow provider evaluation to U.S. EOD coverage; use U.S. exchange sessions and a
  batch monitoring/retraining design. Provider budget remains open.
- Evidence: `docs/knowledge/professional-data-stack.md` and
  `docs/knowledge/retraining-loop.md`.
- Implementation evidence: XNYS session handling, EOD contracts, and the Phase RT work plan encode
  this scope.
- Revisit when: The validated EOD system has a documented requirement that cannot be satisfied
  without another geography or cadence.
- History: Accepted on 2026-07-17; rationale fields normalized on 2026-07-30.

### D-019: First implementation milestone

- Status: accepted
- Date: 2026-07-17
- Owner statement: Focus first on a good retraining loop after initial training and validation, then
  monitor and retrain as needed when model drift appears.
- Context: The existing repository has training commands but lacks a complete monitoring,
  challenger-validation, promotion, and rollback control loop.
- Decision: Build and validate the U.S. EOD retraining control loop before MoE, adapter, or novel
  attention implementation.
- Rationale: A reproducible monitor, candidate, gate, publication, and rollback path is necessary
  before more complex model research can produce trustworthy operational evidence.
- Alternatives: MoE vertical slice first; attention prototype first.
- Consequences: Phase RT becomes the first build milestone. Drift is evidence for challenger
  evaluation, not automatic proof that promotion is beneficial.
- Evidence: `docs/knowledge/retraining-loop.md` and `WORKPLAN.md`.
- Implementation evidence: RT-0 through the RT-4 offline foundation, including deterministic
  gold-derived graph tensors, are implemented and verified in the locked environment. The RT-5
  safety foundation now includes typed deterministic gates, exact report/version-bound approval,
  MLflow alias plus atomic serving-pointer compensation, and owner-approved rollback fixtures.
  Multi-seed walk-forward and historically calibrated segment/research/API evidence remain partial.
- Revisit when: The loop completes its exit criteria and can reproduce training, drift decisions,
  champion/challenger evaluation, promotion, and rollback.
- History: Accepted on 2026-07-17; rationale fields normalized on 2026-07-30; RT-5 foundation
  evidence added on 2026-08-08 without changing the decision.

### D-020: Retraining trigger and promotion governance

- Status: accepted
- Date: 2026-07-17
- Owner statement: “I approve D-020.”
- Context: Monitoring, challenger creation, and champion promotion have different cost and risk, so
  they require separate automation boundaries.
- Decision: Automate U.S. EOD monitoring and retraining-eligibility decisions. Initially require an
  owner action to launch a challenger training run and always require owner approval before moving
  the `champion` alias.
- Rationale: Monitoring is low-cost evidence collection, while training and serving changes spend
  resources and alter model behavior; the boundaries require different authority.
- Alternatives: Fully manual loop; automated retraining and promotion.
- Consequences: Drift can create an auditable eligibility alert but cannot spend training resources
  or change the served model by itself. Promotion remains gated by the full validation report,
  atomic publication, smoke tests, and rollback readiness.
- Evidence: `docs/knowledge/retraining-loop.md` and `docs/runbooks/retrain.md`.
- Implementation evidence: Candidate isolation, digest-bound promotion approval, and atomic
  serving-pointer application are covered by network-free tests. RT-4 additionally requires a
  separate owner launch approval bound to the exact eligible monitor, graph/gold/config/environment,
  and expected-champion hashes before training; verified tensor lineage requires exact typed
  gold/array/dataset hashes. Its report performs no publication and remains explicitly
  non-promotion-ready. RT-5 now requires a passed immutable multi-gate report and separate exact
  owner approval before moving the `champion` alias, compensates alias/pointer failures, and
  requires another exact owner approval for rollback. The default fixture-only policy cannot pass
  into owner review.
- Revisit when: Several shadow retraining cycles and rollback drills demonstrate reliable triggers,
  bounded cost, reproducible gates, and safe failure handling.
- History: Accepted on 2026-07-17; RT-5 controls extended on 2026-08-08 without relaxing either
  owner gate.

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
- Rationale: One supported runtime removes the prior local/CI/container mismatch and lets
  compatibility be established through executable evidence.
- Alternatives: Retain Python 3.10; use Python 3.11 first.
- Consequences: Update `requires-python`, CI, and Docker together. Package upgrades must pass the
  baseline suite and compatibility failures must be fixed or explicitly documented.
- Evidence: `docs/knowledge/python-packaging.md`, `pyproject.toml`, `.python-version`, and
  `uv.lock`.
- Implementation evidence: The local locked environment passes tests, formatting, lint, typing, and
  lock validation; the container and remote workflow remain unexecuted locally.
- Revisit when: A required GNN/LLM dependency cannot support Python 3.12 or a later runtime offers a
  measured benefit with a passing compatibility matrix.
- History: Accepted and implemented on 2026-07-17; verification evidence is maintained in
  `HANDOFF.md`.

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
- Rationale: The durable identity reflects the evidence, routing, research, and decision-support
  scope better than the legacy model-specific or temporary labels.
- Alternatives: Market Evidence Lab; Market Expert Mesh; retain the temporary label.
- Consequences: New modules migrate under `src/marketreason/`; project-facing API/UI/package
  metadata adopts MarketReason. Keep `bimodal-stock-gat` only where it identifies the recoverable
  legacy experiment/model registry baseline until a compatibility migration is implemented.
- Evidence: `README.md`, `docs/proposed-architecture.md`, and `docs/knowledge/python-packaging.md`.
- Implementation evidence: Project metadata and the first canonical modules use
  MarketReason/`marketreason`.
- Revisit when: A public release requires formal trademark/legal clearance, or the product leaves
  market research and decision support for a materially different domain.
- History: Accepted and implemented on 2026-07-17.

## Owner input needed

### D-017: News rights and provider tier

- Status: owner-input-needed
- Date proposed: 2026-07-17
- Approval evidence: The owner intentionally left this selection unresolved; no provider rights or
  paid tier are approved.
- Context: News providers differ in licensing, retention, display, redistribution, and model-training
  rights, and those rights cannot be inferred from technical accessibility.
- Recommendation: Treat rights as a release gate and bake off the relevant Tiingo, Massive, and
  Benzinga tiers before selecting a provider or retaining text.
- Rationale: The system needs explicit contractual permission and measured data quality before news
  can become durable evidence or training material.
- Alternatives: GDELT/Hugging Face only; another enterprise-news request for proposal; defer news.
- Consequences: Do not retain, display, redistribute, or train on news text beyond explicitly
  approved fixtures while this decision is open.
- Evidence: `docs/knowledge/professional-data-stack.md`.
- Implementation evidence: Provider and research skills preserve the rights gate; current RT work is
  price-only.
- Revisit when: News enters an implementation slice and current provider terms, cost, sample quality,
  and intended uses are available for owner review.
- History: Proposed and deliberately left unresolved on 2026-07-17; detailed record added on
  2026-07-30 without changing status.

## Accepted after initial proposal

### D-023: Python package build backend

- Status: accepted
- Date: 2026-07-30
- Owner statement: “PLEASE IMPLEMENT THIS PLAN,” referring to the supplied “Next Build Phase:
  Point-in-Time EOD Gold Dataset” plan whose first implementation change selects
  `uv_build>=0.11.26,<0.12` and records D-023 as accepted.
- Context: The first modules now live under `src/marketreason/`, but `[tool.uv] package = false`
  intentionally prevents editable installation and the final top-level `marketreason` import. A
  PEP 517 backend is required to build and install the distribution from the approved src layout.
- Decision: Select `uv_build`. MarketReason is currently pure Python, the repository already
  standardizes on uv, and uv's backend defaults to the exact `src/marketreason/` layout while
  validating that only the intended module is packaged.
- Rationale: `uv_build` is the narrowest fit for the approved toolchain and current pure-Python src
  layout, while the alternatives remain available if real hook or legacy requirements appear.
- Alternatives: Select Hatchling if custom build hooks or a more flexible file layout are expected
  soon. Select Setuptools if maximum compatibility with legacy packaging extensions is more
  important than the narrower validated build.
- Consequences: Approval enables build-backend configuration and canonical `marketreason.*` imports
  for dependency-clean modules. A clean wheel remains gated until shipped modules no longer import
  transitional `src.*` code. The decision does not add runtime dependencies or publish to PyPI.
- Evidence: `docs/knowledge/python-packaging.md` and the current `pyproject.toml`.
- Implementation evidence: The approved RT-2 work enables the backend, editable installation,
  canonical imports, and package-build verification; completion evidence is recorded in
  `HANDOFF.md`.
- Revisit when: The project adds compiled extension modules, custom build steps, or a workspace
  layout the selected backend cannot express cleanly.
- History: Proposed on 2026-07-17; accepted by explicit owner implementation direction on
  2026-07-30.

### D-024: Configuration and connection lifecycle

- Status: accepted
- Date: 2026-07-30
- Owner statement: The owner selected “Local + Docker (Recommended)” for the next two phases and
  then said “PLEASE IMPLEMENT THIS PLAN” for the configuration-gated continuation.
- Context: RT-3 and provider evaluation need a clear point at which local files, provider
  credentials, service endpoints, and later deployment secrets become required without blocking
  network-free engineering.
- Decision: Run the next phases on a local workstation with optional local Docker. Load an ignored
  `.env.local` when present, let process environment variables override it, keep local
  SQLite/MLflow and artifact paths as defaults, and require typed capability checks plus an explicit
  live action before provider access. Defer remote secret stores and shared-service authentication
  until a shared deployment is approved.
- Rationale: Offline-first capability gates allow deterministic contract, fixture, monitoring, and
  challenger work to proceed without credentials while making the first required external setup
  explicit and testable.
- Alternatives: Require shell-exported variables only; design shared/cloud secret storage,
  authenticated services, and remote CI environments immediately.
- Consequences: `.env.local` is never committed; CI remains credential-free and network-free;
  missing live configuration fails before HTTP; optional Obsidian configuration is not a repository
  blocker; Postgres is opt-in; provider purchases, news rights, API model selection, and remote
  deployment still require their governing owner decisions.
- Evidence: The owner-approved “Configuration-Gated Continuation: RT-3 and Provider Readiness”
  implementation plan, `README.md`, and `docs/runbooks/configuration.md`.
- Implementation evidence: `marketreason.config` provides typed secret-aware settings and
  capability reports; `src.pipeline.config_doctor` reports exact readiness without values; live
  provider commands require explicit permission; Docker metadata is opt-in; offline configuration,
  provider, and secret-redaction tests pass.
- Revisit when: MarketReason moves to a shared/remote environment, introduces a managed secret
  store, exposes services beyond the local workstation, or adopts a deployment platform.
- History: Accepted and implemented on 2026-07-30.

## Decision record template

Copy this section for every new decision. Keep one summary row and one detailed record per ID. Use
`Recommendation` plus `Date proposed` while unresolved; replace them with `Decision`, `Date`, and an
exact owner statement or faithful approval evidence only after explicit approval. Preserve later
changes in `History` rather than silently rewriting the record.

```markdown
### D-NNN: Title

- Status: proposed | owner-input-needed | accepted | rejected | superseded
- Date proposed: YYYY-MM-DD
- Approval evidence: <not approved, exact quote, or faithful summary>
- Context: <why the decision is needed>
- Recommendation: <recommended choice while unresolved>
- Rationale: <why this choice best fits the recorded evidence>
- Alternatives: <material alternatives and tradeoffs>
- Consequences: <tradeoffs and follow-up work>
- Evidence: <research notes, source links, experiments, or repository artifacts>
- Implementation evidence: <what exists, or explicitly not started>
- Revisit when: <trigger, not an arbitrary date>
- History: <dated status changes without erasing prior state>
```
