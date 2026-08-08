# Build and Governance Review

Status: implemented review, 2026-07-30

Follow-up, 2026-08-08: this note preserves the state observed during the original review. D-023 and
D-024 were subsequently accepted and implemented; `DECISIONS.md`, `WORKPLAN.md`, `HANDOFF.md`, and
`docs/implementation-history.md` are authoritative for current status.

Decision impact: D-010 and D-011 implementation controls were strengthened; D-020 release
traceability was clarified. At the time of the review, D-017 and D-023 were owner-input-needed. No
product, provider, dependency, or model choice was approved by this review.

## Question and acceptance criterion

Question: Does the current development process reliably preserve why a choice was made, connect that
choice to implementation and verification, and expose a trustworthy read-only project view in
Obsidian?

Acceptance criterion: every project decision has one status-bearing summary row and one rationale-
bearing detailed record; unresolved gates appear in the work plan and handoff; local and CI quality
commands match; material work records its decision impact; and the generated Obsidian mirror can
prove whether it matches the authoritative repository snapshot.

## Evidence inspected

- Repository authority and continuity: `AGENTS.md`, `DECISIONS.md`, `WORKPLAN.md`, `HANDOFF.md`,
  `README.md`, and `.agents/skills/maintain-project-context/`.
- New repository skills: `quality-gate`, `research-evidence`, `provider-adapter`,
  `point-in-time-evaluation`, and `model-release-governance`, including their UI metadata.
- Build controls: `pyproject.toml`, `uv.lock`, `.github/workflows/lint.yml`, and the documented
  verification ladder.
- Research and operating controls: `docs/knowledge/`, `docs/runbooks/retrain.md`, and
  `docs/runbooks/obsidian-sync.md`.
- Obsidian implementation: `scripts/sync_obsidian.py`, its focused tests, and the generated local
  vault structure.

This was a repository-grounded governance review. It made no time-sensitive external product or
package claim and therefore did not require new external sources.

## Findings

The core design was already strong: owner decisions were separated from proposals, the build used a
single Python 3.12 uv lock, the domain skills encoded provider/time-causal/release safeguards, the
tests were network-free where appropriate, and Obsidian was explicitly a one-way generated mirror.

Four gaps prevented the process from being fully auditable:

1. The decision summary recorded all choices, but D-001 through D-017 did not have complete detailed
   records preserving rationale, alternatives, evidence, implementation state, and history.
2. The context checker verified only file presence and decision-status counts, so missing rationale,
   duplicate IDs, status mismatches, and forgotten unresolved gates could pass.
3. Local documentation and CI omitted `scripts/`, the context checker, and lock validation from part
   of the standard ladder, allowing verification drift.
4. Obsidian mirrored status and research but not the complete decision register, and it had no
   read-only freshness command. Its update log could say that the snapshot changed without naming
   the affected source files or decision IDs.

## Implemented control model

```mermaid
flowchart LR
    A["Research evidence or owner input"] --> B["DECISIONS.md / D-NNN"]
    B --> C["WORKPLAN.md milestone"]
    C --> D["Implementation and focused tests"]
    D --> E["Locked quality and governance gate"]
    E --> F["HANDOFF.md evidence and next action"]
    F --> G["Generated Obsidian mirror"]
    G --> H{"Freshness check"}
    H -- "stale" --> F
    H -- "fresh" --> I["Read-only project view"]
```

- `DECISIONS.md` now has a detailed record for every summary ID. Reconstructed approval evidence is
  labeled rather than presented as an owner quote.
- The context checker validates decision-ID coverage, allowed and matching statuses, required
  rationale/evidence/history fields, contiguous IDs, and visibility of unresolved gates in both
  `WORKPLAN.md` and `HANDOFF.md`.
- The repository contract, quality skill, README, and CI use the same code scopes and include the
  lock and governance checks.
- Each domain skill requires a `Decision impact` statement and links its output to governing
  decision IDs and evidence.
- The Obsidian mirror adds the complete generated decision register, source/decision change
  manifests, and a non-writing `--check` freshness mode.

## Skill coverage and remaining specialized gates

| Work type | Primary control | Required evidence |
| --- | --- | --- |
| Resume, milestone, or handoff | `maintain-project-context` | Current decisions, plan, verification, exact next action |
| Architecture/provider/model research | `research-evidence` | Sources, uncertainty, alternatives, affected decision IDs |
| Provider integration | `provider-adapter` | Typed failure/provenance contracts, rights, fixtures, causal timestamps |
| Dataset or evaluation change | `point-in-time-evaluation` | Availability cutoff, universe, labels, embargo, leakage tests |
| Candidate or promotion action | `model-release-governance` | D-020 boundary, immutable run decision, owner-bound digest |
| Any code/config/contract change | `quality-gate` | Focused tests plus locked full ladder and governance check |

The installed personal security, threat-model, Playwright, notebook, and Sentry skills complement
these repository controls but are not portable repository dependencies. Invoke security review
explicitly when provider credentials, API trust boundaries, or sensitive data handling change;
threat-model before live integrations or scheduled execution; browser regression for UI/API user
flows; notebook hygiene for committed experiments; and Sentry inspection only after a real Sentry
deployment exists. Adding an external monitoring service or new build/security dependency remains a
separate owner-controlled choice.

## Remaining limitations

- D-017 still gates news rights/provider tier. D-023 gated the package build backend at the time of
  this review and was later accepted for `uv_build`; see the follow-up note above.
- Exact owner wording for accepted D-001 through D-016 was not preserved. The reconstructed records
  are transparent evidence backfills, not replacement approvals.
- The Obsidian vault is local and outside Git. The repository can detect and refresh a stale mirror,
  but it cannot provide vault version history or recover unrelated vault content.
- Sync remains deliberate rather than scheduled. This avoids a hidden writer, but a substantial
  handoff must run the sync and freshness check when the vault is configured.
- Remote GitHub Actions, Docker builds, live providers, coverage thresholds, dependency/SBOM
  scanning, artifact signing, and deployed error monitoring remain unverified or future controls.
  Select tools only after the relevant operating, cost, privacy, and dependency decision is made.

## Recommendation

Keep the repository as the only authority and enforce the trace chain at every material slice. Treat
governance, code quality, and Obsidian freshness as separate reported surfaces: code can be correct
while a mirror is stale, and a green build can never approve an unresolved owner decision.
