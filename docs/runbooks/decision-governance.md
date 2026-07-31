# Decision Governance

Use this runbook for any choice that affects product scope, architecture, model/runtime, data
provider, UI, dependencies, security, licensing, cost, or an irreversible migration.

## 1. Frame the choice

1. Read the current decision summary and detailed records in `DECISIONS.md`.
2. Reuse an existing decision ID when the question is already represented. Otherwise allocate the
   next contiguous `D-NNN`.
3. State the affected work-plan item, acceptance criterion, and `Decision impact`.
4. Research with `research-evidence`; keep facts, inferences, alternatives, and recommendations
   distinct.

## 2. Record a proposal

Add both the summary row and detailed record before asking the owner. The record must contain:

- status and date proposed;
- explicit “not approved” approval evidence;
- context, recommendation, rationale, and material alternatives;
- consequences and evidence paths;
- implementation evidence, including “not started” when applicable;
- a concrete revisit trigger; and
- dated history.

Use `proposed` while discussion is useful but work is not gated. Use `owner-input-needed` when the
choice blocks a material path. Do not implement the recommended option as proof that it was
approved.

## 3. Record the owner outcome

1. Preserve an exact owner quote when available; otherwise write a faithful summary and label it as
   such.
2. Change the status to `accepted` or `rejected`, replace `Recommendation` with the authoritative
   `Decision` when accepted, and add the decision date.
3. Append the status change to `History`; do not erase the proposal’s alternatives or reasoning.
4. If a later choice replaces the decision, mark the old record `superseded`, create or identify the
   replacing ID, and cross-reference both histories.
5. Run:

```bash
uv run python .agents/skills/maintain-project-context/scripts/check_context.py --root .
```

## 4. Trace implementation

- Name the governing `D-NNN` in the active `WORKPLAN.md` item and implementation report.
- Link code, migrations, experiment artifacts, and tests from `Implementation evidence`.
- If evidence changes the recommendation, amend the proposal and append history before asking
  again. Do not rewrite an accepted choice silently.
- Record `Decision impact: none` for reversible implementation work that changes no owner-controlled
  boundary.

## 5. Close the work period

1. Run the focused checks and the full `quality-gate`.
2. Update `HANDOFF.md` with affected decisions, exact commands/results, limitations, and the first
   next action.
3. If the vault is configured, refresh and verify the generated mirror:

```bash
python3 scripts/sync_obsidian.py
python3 scripts/sync_obsidian.py --check
```

The vault is a read-only view of repository authority. A stale or inaccessible vault is reported as
an external-mirror limitation; it does not permit manual edits to generated notes or weaken the
repository gate.
