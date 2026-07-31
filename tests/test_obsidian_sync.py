from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).parents[1] / "scripts" / "sync_obsidian.py"
SPEC = importlib.util.spec_from_file_location("sync_obsidian", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
sync_obsidian = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sync_obsidian)


def write_repo_source(repo_root: Path, relative_path: str, content: str) -> None:
    path = repo_root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def prepare_repository(repo_root: Path) -> None:
    write_repo_source(repo_root, "README.md", "# MarketReason\n")
    write_repo_source(
        repo_root,
        "WORKPLAN.md",
        "# Work Plan\n\n## Current checkpoint\n\nPhase RT is in progress.\n",
    )
    write_repo_source(
        repo_root,
        "HANDOFF.md",
        "# Handoff\n\n## Exact next implementation sequence\n\n1. Continue RT-2.\n"
        "\n## Verification evidence\n\npytest passed.\n",
    )
    write_repo_source(
        repo_root,
        "DECISIONS.md",
        "# Decisions\n\n| ID | Decision | Recommendation | Alternatives | Status |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| D-017 | News rights | Review terms | Defer | owner-input-needed |\n"
        "| D-023 | Build backend | uv_build | Hatchling | owner-input-needed |\n",
    )
    write_repo_source(
        repo_root,
        "docs/knowledge/research-notes.md",
        "# Research Notes\n\nInitial finding.\n",
    )
    write_repo_source(repo_root, "docs/knowledge/README.md", "# Knowledge\n")


def test_sync_creates_generated_vault_notes_and_records_source_updates(tmp_path: Path) -> None:
    repo_root = tmp_path / "repository"
    vault_root = tmp_path / "vault"
    (vault_root / ".obsidian").mkdir(parents=True)
    prepare_repository(repo_root)

    results = sync_obsidian.sync_vault(repo_root, vault_root, dry_run=False)

    hub = vault_root / "30 Projects/Active/MarketReason/MarketReason.md"
    status = vault_root / "40 Library/Documents/MarketReason - Project Status.md"
    decision_register = vault_root / "40 Library/Documents/MarketReason - Decision Register.md"
    update_log = vault_root / "40 Library/Documents/MarketReason - Updates.md"
    research = (
        vault_root / "40 Library/Notes/MarketReason/MarketReason Research - Research Notes.md"
    )
    assert results[str(hub)] == "written"
    assert sync_obsidian.GENERATED_MARKER in hub.read_text(encoding="utf-8")
    assert "[[MarketReason - Decision Register]]" in hub.read_text(encoding="utf-8")
    assert "Phase RT is in progress." in status.read_text(encoding="utf-8")
    assert "D-017" in decision_register.read_text(encoding="utf-8")
    assert "Initial project synchronization" in update_log.read_text(encoding="utf-8")
    assert "Initial finding." in research.read_text(encoding="utf-8")
    assert sync_obsidian.check_vault_freshness(repo_root, vault_root) == []

    sync_obsidian.sync_vault(repo_root, vault_root, dry_run=False)
    assert update_log.read_text(encoding="utf-8").count("Initial project synchronization") == 1

    write_repo_source(
        repo_root,
        "docs/knowledge/research-notes.md",
        "# Research Notes\n\nUpdated finding.\n",
    )
    freshness_issues = sync_obsidian.check_vault_freshness(repo_root, vault_root)
    assert any("stale source snapshot" in issue for issue in freshness_issues)
    assert any("stale research mirror" in issue for issue in freshness_issues)

    sync_obsidian.sync_vault(repo_root, vault_root, dry_run=False)
    update_content = update_log.read_text(encoding="utf-8")
    assert "Repository source snapshot changed" in update_content
    assert "docs/knowledge/research-notes.md" in update_content
    assert "Updated finding." in research.read_text(encoding="utf-8")
    assert sync_obsidian.check_vault_freshness(repo_root, vault_root) == []


def test_sync_refuses_to_overwrite_manual_vault_note(tmp_path: Path) -> None:
    repo_root = tmp_path / "repository"
    vault_root = tmp_path / "vault"
    (vault_root / ".obsidian").mkdir(parents=True)
    prepare_repository(repo_root)
    manual_hub = vault_root / "30 Projects/Active/MarketReason/MarketReason.md"
    manual_hub.parent.mkdir(parents=True)
    manual_hub.write_text("# My manual note\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="non-generated vault note"):
        sync_obsidian.sync_vault(repo_root, vault_root, dry_run=False)


def test_legacy_utc_update_entry_is_normalized_to_project_timezone() -> None:
    entry = "- 2026-07-31 01:16 UTC — Initial project synchronization."

    normalized = sync_obsidian.normalize_legacy_utc_entry(entry)

    assert normalized == "- 2026-07-30 21:16 EDT — Initial project synchronization."


def test_decision_manifest_detects_rationale_changes() -> None:
    before = """| D-001 | Boundary | Research | Trading | accepted |

### D-001: Boundary

- Rationale: Preserve the research boundary.
"""
    after = before.replace("Preserve the research boundary.", "Make the boundary auditable.")

    changed = sync_obsidian.changed_manifest_keys(
        sync_obsidian.decision_manifest(after),
        sync_obsidian.decision_manifest(before),
    )

    assert changed == ["D-001"]
