# Repository Operating Contract

This repository is actively being reframed. The current GAT application remains a baseline to
preserve while the approved tool-using mixture-of-experts (MoE) research system is built in slices.

## Start every task here

1. Read `README.md`, `WORKPLAN.md`, `HANDOFF.md`, and `DECISIONS.md`.
2. Read the relevant files under `docs/knowledge/` before making architecture or package choices.
3. Inspect `git status --short`. Preserve existing and unrelated changes.
4. State the current work-plan item and any assumptions before editing.
5. Check `DECISIONS.md`. Do not silently resolve an owner decision.

## Decision policy

- The project owner approves product scope, architecture, model/runtime, data-provider, UI, and
  dependency-stack decisions.
- Record a proposal in `DECISIONS.md` with alternatives and a recommendation before asking.
- A proposal is not an approval. Keep the status `proposed` or `owner-input-needed` until the owner
  explicitly decides.
- Keep one summary row and one detailed record per decision ID. Preserve approval evidence,
  rationale, alternatives, consequences, evidence, implementation state, revisit trigger, and
  dated history; never invent owner wording.
- Reversible implementation details may proceed when they stay inside an approved decision.
- Do not call an attention mechanism "novel" until the prior-art and ablation gates in
  `WORKPLAN.md` are complete. Use "research hypothesis" before then.
- Treat the application as research decision support. Do not add autonomous trade execution or
  present outputs as financial advice without an explicit scope decision.

## Continuity and communication

- Keep `WORKPLAN.md` status current when a work item starts, completes, or becomes blocked.
- Update `HANDOFF.md` before ending a substantial work session. Include the exact next action,
  verification performed, unresolved risks, and decisions needed.
- Update `README.md` when setup, supported workflows, architecture status, or user-facing behavior
  changes.
- Add durable research findings to `docs/knowledge/`; include direct source links and an access
  date. Distinguish source-backed findings from project recommendations.
- Summarize substantial updates as: outcome, evidence/verification, decisions requested, next step.

## Repository hygiene

- Do not delete generated artifacts, notebooks, databases, or uncommitted work as general cleanup.
- Before the structural reset, create a recoverable checkpoint approved by the owner and follow
  `docs/cleanup-plan.md`.
- Keep secrets in environment variables. Never commit `.env`, API keys, tokens, or provider payloads
  that are not explicitly approved fixtures.
- Keep generated model/data artifacts outside Git. Small, deterministic test fixtures belong under
  `tests/fixtures/`.
- Prefer a single authoritative dependency declaration in `pyproject.toml`; do not add a second
  orchestration framework without a recorded reason.

## Engineering expectations

- Keep contracts typed at system boundaries. The target is Pydantic v2 models for settings, API
  payloads, tool arguments/results, expert outputs, manifests, and evaluation records.
- Keep provider SDKs and HTTP details behind adapters. Domain and routing code must not depend on a
  specific vendor response shape.
- Every tool must define timeout, retry, cache/freshness, provenance, and failure behavior.
- Preserve time-causal evaluation: walk-forward splits, embargoes, point-in-time data, and explicit
  leakage tests.
- Make routing and attention observable. Persist selected experts, router weights, tool calls,
  source timestamps, confidence/calibration, and model/version identifiers.
- Prefer small modules with one responsibility. Split services before they become orchestration,
  provider, persistence, and presentation layers at once.

## Verification

The authoritative environment is Python 3.12 with `pyproject.toml` and `uv.lock`. Run
`uv sync --all-extras --locked`, then use `uv run` or the executables in `.venv/bin`. Do not add
runtime dependencies only to `requirements.txt`; it is a legacy compatibility list.

The target verification ladder is:

1. focused unit/contract tests;
2. `ruff check` and formatting checks;
3. `mypy` for typed boundaries;
4. offline provider-fixture tests;
5. agent/tool eval cases;
6. leakage-safe model ablations and walk-forward evaluation;
7. API and web-application smoke tests.

The current fast verification commands are:

```bash
uv run pytest -q
uv run black --check src app tests scripts .agents/skills/maintain-project-context/scripts
uv run ruff check src app tests scripts .agents/skills/maintain-project-context/scripts
uv run mypy src app scripts .agents/skills/maintain-project-context/scripts
uv lock --check
uv run python .agents/skills/maintain-project-context/scripts/check_context.py --root .
```
