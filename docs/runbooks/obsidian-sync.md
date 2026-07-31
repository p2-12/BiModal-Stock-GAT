# Obsidian Project Mirror

`scripts/sync_obsidian.py` creates a one-way, generated view of MarketReason in an Obsidian vault.
The repository remains the source of truth for research, decisions, work-plan status, and handoff
state. The sync does not import or overwrite repository files from the vault.

## Generated vault notes

The command creates only notes marked `generated_by: marketreason-obsidian-sync`:

- `30 Projects/Active/MarketReason/MarketReason.md` — project hub.
- `40 Library/Documents/MarketReason - Project Status.md` — checkpoint, owner-input gates, next
  actions, and verification evidence.
- `40 Library/Documents/MarketReason - Decision Register.md` — complete generated mirror of
  `DECISIONS.md`, including rationale, evidence, implementation state, and history.
- `40 Library/Documents/MarketReason - Research Index.md` — links to mirrored knowledge notes.
- `40 Library/Documents/MarketReason - Updates.md` — append-only source-snapshot change log with
  generated per-source and per-decision manifests.
- `40 Library/Notes/MarketReason/` — mirrors of `docs/knowledge/*.md` except its index.

The command refuses to overwrite a pre-existing note that lacks the generated marker. Keep personal
notes or tasks separate from generated files, and link them to `[[MarketReason]]`.
Frontmatter dates use the project's America/New_York timezone; timestamped sync records name that
timezone explicitly.

## Run the sync

Set the vault path once in your shell, or pass it explicitly:

```bash
export MARKETREASON_OBSIDIAN_VAULT="/absolute/path/to/Obsidian/Vault"
python3 scripts/sync_obsidian.py --dry-run
python3 scripts/sync_obsidian.py
python3 scripts/sync_obsidian.py --check
```

Run the sync after material updates to `docs/knowledge/`, `WORKPLAN.md`, `HANDOFF.md`, or
`DECISIONS.md`. Use `research-evidence` for research updates and `maintain-project-context` for
status/handoff updates before refreshing the vault mirror. `--check` is read-only and exits nonzero
when an expected generated note is missing, has a stale source hash, or lacks the sync ownership
marker.

## Safety and recovery

- The command validates that the supplied path contains `.obsidian`.
- It writes only fixed MarketReason paths and verifies each target remains under the vault root.
- `--dry-run` lists proposed writes without modifying the vault.
- `--check` performs no writes and distinguishes mirror freshness from repository quality.
- To reset a generated note, move or delete only that generated file, then rerun the sync. Never
  delete unrelated vault notes as part of this integration.
