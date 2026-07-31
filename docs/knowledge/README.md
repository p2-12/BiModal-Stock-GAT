# Project Knowledge Base

This directory contains durable, source-linked context for the project. Keep operational status in
`WORKPLAN.md` and `HANDOFF.md`; keep owner choices in `DECISIONS.md`.

## Index

- `repository-audit.md` — what exists now, strengths, gaps, and migration leverage points.
- `research-notes.md` — MoE, tool use, attention, finance-agent, Pydantic, and runtime findings.
- `python-packaging.md` — src-layout migration, build-backend tradeoffs, and the D-023 recommendation.
- `professional-data-stack.md` — current data audit, package architecture, source tiers, and provider
  bakeoff criteria.
- `retraining-loop.md` — U.S. EOD monitoring, drift, challenger validation, promotion, and rollback
  specification.
- `build-governance-review.md` — audit of skill coverage, decision traceability, build parity, and
  Obsidian freshness controls.
- `../proposed-architecture.md` — the accepted staged direction and attention research hypothesis.
- `../runbooks/decision-governance.md` — proposal, approval, implementation, and mirror workflow.
- `../runbooks/configuration.md` — local-first settings and exact external-connection checkpoints.
- `../cleanup-plan.md` — how to reach a fresh tree without losing current work.

## Knowledge maintenance rules

- Add an access date and direct link for external facts.
- Prefer papers and official project documentation over summaries.
- Label inferences and recommendations explicitly.
- Do not copy large source passages; summarize the finding relevant to this project.
- Recheck sources before dependency/model selections because versions and capabilities change.
- When a finding changes a project choice, update `DECISIONS.md` rather than burying the choice here.
