from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

MODULE_PATH = (
    Path(__file__).parents[1]
    / ".agents"
    / "skills"
    / "maintain-project-context"
    / "scripts"
    / "check_context.py"
)
SPEC = importlib.util.spec_from_file_location("check_context", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
check_context = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = check_context
SPEC.loader.exec_module(check_context)


def write_file(root: Path, name: str, content: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def complete_decision_register() -> str:
    return """# Project Decision Register

| ID | Decision | Recommendation | Alternatives | Status |
| --- | --- | --- | --- | --- |
| D-001 | Boundary | Research only | Trading | accepted |
| D-002 | Provider | Review terms | Defer | owner-input-needed |

## Detailed decision records

### D-001: Boundary

- Status: accepted
- Date: 2026-07-17
- Approval evidence: Owner selection is recorded; exact wording is unavailable.
- Context: The product boundary must be explicit.
- Decision: Keep the product research-only.
- Rationale: This matches the approved risk boundary.
- Alternatives: Autonomous trading.
- Consequences: Do not execute trades.
- Evidence: `README.md`.
- Implementation evidence: The README states the boundary.
- Revisit when: The owner proposes a scope change.
- History: Accepted on 2026-07-17.

### D-002: Provider

- Status: owner-input-needed
- Date proposed: 2026-07-30
- Approval evidence: Not approved; owner input remains required.
- Context: Provider rights are unknown.
- Recommendation: Review provider terms.
- Rationale: Rights cannot be inferred.
- Alternatives: Defer the provider.
- Consequences: Provider work remains gated.
- Evidence: `README.md`.
- Implementation evidence: No provider was selected.
- Revisit when: Terms are available.
- History: Proposed on 2026-07-30.
"""


def prepare_context(root: Path, decisions: str) -> None:
    write_file(root, "AGENTS.md", "# Contract\n")
    write_file(root, "README.md", "# Project\n")
    write_file(root, "DECISIONS.md", decisions)
    write_file(root, "WORKPLAN.md", "# Plan\n\nD-002 remains open.\n")
    write_file(root, "HANDOFF.md", "# Handoff\n\nD-002 remains open.\n")


def test_context_checker_accepts_complete_decision_trace(tmp_path: Path) -> None:
    prepare_context(tmp_path, complete_decision_register())

    result = check_context.inspect(tmp_path)

    assert result["healthy"] is True
    assert result["decision_summary_count"] == 2
    assert result["decision_detail_count"] == 2
    assert result["warnings"] == [
        "Accepted records use reconstructed approval evidence rather than an owner statement: D-001"
    ]


def test_context_checker_rejects_missing_rationale_and_untracked_open_decision(
    tmp_path: Path,
) -> None:
    decisions = complete_decision_register().replace(
        "- Rationale: Rights cannot be inferred.\n", ""
    )
    prepare_context(tmp_path, decisions)
    write_file(tmp_path, "HANDOFF.md", "# Handoff\n")

    result = check_context.inspect(tmp_path)

    assert result["healthy"] is False
    assert "D-002 detail missing fields: Rationale" in result["errors"]
    assert "HANDOFF.md does not name unresolved decisions: D-002" in result["errors"]
