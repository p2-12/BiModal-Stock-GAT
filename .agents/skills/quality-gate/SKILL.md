---
name: quality-gate
description: Run MarketReason's locked quality-verification ladder and report evidence. Use for code, configuration, contract, dependency, or test changes; before a handoff, commit, or pull request; and when diagnosing a failed quality check.
---

# Quality Gate

Preserve unrelated work and verify changes through the project's authoritative Python 3.12 `uv` environment. Report evidence, never inferred success.

## Inspect scope

1. Read `AGENTS.md`, `DECISIONS.md`, `WORKPLAN.md`, and `HANDOFF.md` for substantial work.
2. Run `git status --short` and inspect only relevant diffs. Treat pre-existing changes as owner work.
3. State the work-plan item, relevant owner decisions, and the focused verification target before editing.
4. Use `uv sync --all-extras --locked` when the environment is absent or stale. Do not change dependencies, the lock file, or the Python version merely to make a check pass.
5. State the decision impact. Name every affected `D-NNN`, or say `Decision impact: none`; a passing
   build cannot approve an unresolved choice.

## Verify

Run focused, deterministic tests first when a changed behavior has a matching test module. Then run the standard ladder from the repository root:

```bash
uv run pytest -q
uv run black --check src app tests scripts .agents/skills/maintain-project-context/scripts
uv run ruff check src app tests scripts .agents/skills/maintain-project-context/scripts
uv run mypy src app scripts .agents/skills/maintain-project-context/scripts
uv lock --check
uv run python .agents/skills/maintain-project-context/scripts/check_context.py --root .
```

Run `git diff --check` before handoff or commit. For substantial work, also run:

```bash
uv run python .agents/skills/maintain-project-context/scripts/check_context.py --root .
```

When `.agents/skills/` changes, run skill-creator's `quick_validate.py` against each affected skill
and report the validator as unavailable if it is not installed. When the Obsidian integration
changes, run its focused tests; if `MARKETREASON_OBSIDIAN_VAULT` is configured, also run
`python3 scripts/sync_obsidian.py --check` after the final repository update.

## Report accurately

- List exact commands, pass/fail status, relevant warnings, and checks not run.
- Distinguish environment, dependency, and code failures; do not relabel an unavailable check as a pass.
- Report governance and external-mirror freshness separately from code quality. A stale optional
  mirror is actionable but does not change repository authority.
- Keep verification artifacts out of Git unless they are small deterministic test fixtures.
- Update `WORKPLAN.md` and `HANDOFF.md` when the work materially advances, changes verification evidence, or leaves a blocker.
