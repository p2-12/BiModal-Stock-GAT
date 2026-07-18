# Durable context map

| File | Authority | Update when |
| --- | --- | --- |
| `AGENTS.md` | Repository working contract | The collaboration or verification process changes |
| `DECISIONS.md` | Owner choices and unresolved gates | The owner decides, rejects, supersedes, or deliberately defers a project choice |
| `WORKPLAN.md` | Current execution roadmap | A milestone starts, completes, changes order, or gains a blocker |
| `HANDOFF.md` | Exact resumption state | Meaningful work or verification changes what the next agent must know |
| `README.md` | Stable user-facing entry point | Purpose, supported setup, commands, or navigation changes |
| `docs/knowledge/` | Reusable researched knowledge | A source-backed conclusion should survive the current context |
| Architecture/runbooks | Design and operations | Runtime structure, interfaces, controls, or recovery procedures change |

## Conflict resolution

Use this precedence for project intent:

1. The owner's latest explicit instruction.
2. Accepted records in `DECISIONS.md`.
3. The active milestone and constraints in `WORKPLAN.md`.
4. The resumption state in `HANDOFF.md`.
5. Descriptive architecture and README material.

When records conflict, do not guess which project-level choice the owner intended. Preserve safe work, document the conflict, and ask only when it gates progress.
