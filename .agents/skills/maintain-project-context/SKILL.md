---
name: maintain-project-context
description: Resume and maintain long-running repository work without losing owner decisions, current execution state, verification evidence, or handoff quality. Use when starting or continuing substantial work in this repository, when context is becoming tight, when decisions or milestones change, or when preparing another agent to take over.
---

# Maintain Project Context

Keep the repository's durable records synchronized with the work actually performed. Treat owner decisions as authority, preserve unrelated worktree changes, and leave an evidence-backed next action.

## Resume the repository

1. Resolve the repository root with `git rev-parse --show-toplevel`.
2. Run `python .agents/skills/maintain-project-context/scripts/check_context.py --root <repo-root>`.
3. Read these files in order when present: `AGENTS.md`, `DECISIONS.md`, `WORKPLAN.md`, `HANDOFF.md`, `README.md`, and `docs/knowledge/README.md`.
4. Read the knowledge notes and runbooks relevant to the current work. Do not load unrelated material merely because it exists.
5. Inspect `git status --short` and the relevant diffs. Assume pre-existing changes belong to the owner unless the current task proves otherwise.
6. State the current milestone, accepted constraints, unresolved owner decisions, and next verifiable action before broad edits.

See [references/context-map.md](references/context-map.md) for the authority and update trigger of each durable file.

## Maintain decision discipline

- Record a decision as `accepted` only after explicit owner approval. A selection the owner deliberately marked in the decision file counts as explicit approval.
- Keep skipped or ambiguous choices unresolved. Continue any work that does not depend on them.
- Ask the owner when an unresolved choice would materially change product scope, architecture, cost, licensing, security, or an irreversible migration.
- Maintain exactly one summary row and one detailed record for every decision ID. Record status/date, approval evidence, context, recommendation or decision, rationale, alternatives, consequences, evidence, implementation evidence, revisit trigger, and append-only history.
- Preserve exact owner wording when available. Label reconstructed approval evidence explicitly; never invent a quote or use implementation as proof of approval.
- Trace material work as `research/evidence -> D-NNN -> WORKPLAN item -> implementation/tests -> HANDOFF evidence`. Use `Decision impact: none` only for work that changes no owner-controlled choice.
- Do not silently replace an accepted decision with implementation convenience.

## Work through milestones

1. Maintain a short execution plan with one active step.
2. Prefer the smallest end-to-end slice that produces verification evidence.
3. Communicate assumptions, material findings, and blockers while working; do not make the owner infer progress from file changes.
4. Verify in proportion to risk. Record exact commands and distinguish passing checks from checks that were unavailable or stubbed.
5. Run the context checker after decision edits; treat missing rationale, status mismatches, or an untracked unresolved gate as failures.
6. Reconcile durable records at each meaningful milestone, accepted decision, interface change, or newly discovered blocker.

## Reconcile durable records

- `DECISIONS.md`: owner-controlled project choices and unresolved gates.
- `WORKPLAN.md`: phase status, completed evidence, active work, and concrete next steps.
- `HANDOFF.md`: present state, last verified commands, known limitations, dirty-worktree ownership, and the first action for the next agent.
- `README.md`: stable user-facing purpose, setup, commands, and navigation. Avoid turning it into a session log.
- `docs/knowledge/`: dated research and source-backed conclusions that future work must reuse.
- Runbooks and architecture docs: operational or structural behavior changed by the work.

Update the smallest set that accurately reflects reality. Never claim a test passed, migration completed, or decision closed without evidence.

## Prepare a handoff

Before context exhaustion, an agent switch, or the end of a substantial work period:

1. Re-run the context checker and the relevant verification suite.
2. Update `WORKPLAN.md` and `HANDOFF.md` in the same work period.
3. Include accepted constraints, unresolved decisions, changed files by purpose, exact verification results, known failures, and one ordered next-action list.
4. Note any temporary stub, synthetic metric, local-only artifact, or dependency gap explicitly.
5. Confirm `git diff --check` and inspect `git status --short` without discarding unrelated changes.
6. If `MARKETREASON_OBSIDIAN_VAULT` is configured, run `python3 scripts/sync_obsidian.py --check`.
   Refresh a stale generated mirror after the repository records are final. Report a vault access or
   sync failure as an external-mirror limitation; never weaken repository verification or edit the
   generated notes manually to make the check pass.

The handoff must enable a new agent to act without reconstructing intent from chat history.
