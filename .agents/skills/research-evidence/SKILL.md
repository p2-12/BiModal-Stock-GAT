---
name: research-evidence
description: Research and record source-backed, reproducible MarketReason findings with clear decision discipline. Use when assessing a paper, architecture, dependency, provider, model, evaluation method, or risk; before proposing a project change; or when adding durable research notes under docs/knowledge.
---

# Research Evidence

Turn a bounded project question into evidence that another engineer can verify, reproduce, and use without mistaking a proposal for an approved decision.

## Frame the question

1. Read `AGENTS.md`, `DECISIONS.md`, `WORKPLAN.md`, `HANDOFF.md`, `docs/knowledge/README.md`, and the notes relevant to the question.
2. State the question, affected or proposed `D-NNN` IDs, intended scope, and acceptance criterion.
   Use `Decision impact: none` only when no owner-controlled choice could change.
3. Inspect source code, configuration, fixtures, and existing evaluation evidence before assuming that a documented gap still exists.
4. Respect accepted decisions. Treat D-017 news rights and D-023 package backend as unresolved until the owner decides them.

## Gather defensible evidence

- Prefer primary sources: peer-reviewed papers, official project/provider documentation, standards, source code, contracts, or reproducible experiment artifacts. Use secondary summaries only for discovery and label them as such.
- Capture a direct link, publication/version date when available, and access date for each material external claim. Recheck time-sensitive package, provider, pricing, model, and policy information immediately before recommending it.
- For provider research, establish data lineage, point-in-time availability, correction semantics, security identity, operational behavior, and licensing/retention/display/training rights. Never infer those rights from public availability.
- For model or method research, identify prior art, realistic baselines, failure modes, compute/data requirements, and a falsifiable ablation or evaluation plan. Do not call PRTGA novel before the documented prior-art and ablation gates pass.

## Analyze and reproduce

- Separate source-backed facts, project inferences, alternatives, and recommendations in every note or report.
- Record exact input data/snapshot identifiers, availability cutoff, universe, feature/schema version, code commit, environment lock, seeds, commands, metrics, and limitations for every experiment.
- Apply the point-in-time-evaluation guardrail to market results: no future data, revised facts, survivor universe, random temporal split, or unstated overlapping-label dependence.
- Preserve negative findings, exclusions, failed replications, and threats to validity. Do not optimize repeatedly against an untouched final holdout.

## Record and act

1. Add durable findings to the relevant `docs/knowledge/` note with direct links and access dates; keep status and next work in `WORKPLAN.md`/`HANDOFF.md`, not in research notes.
2. When a finding would alter product scope, architecture, model/runtime, provider, UI, dependency
   stack, security, cost, or licensing, add both the summary row and the complete detailed proposal
   in `DECISIONS.md` before asking the owner. Include approval state, context, rationale,
   alternatives, evidence, consequences, implementation status, revisit trigger, and history. Do
   not silently implement the preference.
3. Pair implementation work with the appropriate guardrail: `provider-adapter`, `point-in-time-evaluation`, `model-release-governance`, and `quality-gate`.
4. Run the context checker after decision edits. When `MARKETREASON_OBSIDIAN_VAULT` is configured,
   run `python3 scripts/sync_obsidian.py` after material research or status updates, then
   `python3 scripts/sync_obsidian.py --check`. Treat the vault as a generated one-way mirror; do not
   edit mirrored findings there. Report vault failures separately rather than weakening repository
   evidence.
5. Report the conclusion, evidence, uncertainty, decision required, and one next verifiable action. Keep MarketReason within research decision support, not financial advice or autonomous trade execution.
