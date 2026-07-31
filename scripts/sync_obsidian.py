#!/usr/bin/env python3
"""Mirror authoritative MarketReason status and research notes into Obsidian.

This utility only writes files marked generated_by: marketreason-obsidian-sync.
It refuses to replace manual vault notes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PROJECT_NAME = "MarketReason"
GENERATED_MARKER = "generated_by: marketreason-obsidian-sync"
PROJECT_TIMEZONE = ZoneInfo("America/New_York")
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M %Z"
SOURCE_MANIFEST_MARKER = "marketreason-source-manifest"
DECISION_MANIFEST_MARKER = "marketreason-decision-manifest"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def title_from_markdown(path: Path) -> str:
    for line in read_text(path).splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.stem.replace("-", " ").title()


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")


def extract_section(markdown: str, heading: str) -> str:
    match = re.search(rf"(?ms)^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", markdown)
    return match.group(1).strip() if match else "_Not found in the repository source._"


def decision_rows(decisions: str) -> str:
    header = "| ID | Decision | Recommendation | Alternatives | Status |"
    separator = "| --- | --- | --- | --- | --- |"
    rows = [
        line
        for line in decisions.splitlines()
        if line.startswith("| D-017 ") or line.startswith("| D-023 ")
    ]
    return "\n".join([header, separator, *rows])


def source_manifest(repo_root: Path, research_paths: list[Path]) -> dict[str, str]:
    source_paths = [
        repo_root / "README.md",
        repo_root / "WORKPLAN.md",
        repo_root / "HANDOFF.md",
        repo_root / "DECISIONS.md",
        *research_paths,
    ]
    return {
        path.relative_to(repo_root).as_posix(): sha256_text(read_text(path))
        for path in sorted(source_paths)
    }


def source_snapshot(repo_root: Path, research_paths: list[Path]) -> str:
    source_paths = [
        repo_root / "README.md",
        repo_root / "WORKPLAN.md",
        repo_root / "HANDOFF.md",
        repo_root / "DECISIONS.md",
        *research_paths,
    ]
    digest = hashlib.sha256()
    for path in sorted(source_paths):
        digest.update(path.relative_to(repo_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(read_text(path).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def decision_manifest(decisions: str) -> dict[str, str]:
    summary_rows = {
        match.group(1): line
        for line in decisions.splitlines()
        if (match := re.match(r"^\|\s*(D-\d{3})\s*\|", line))
    }
    detail_blocks = {
        match.group(1): match.group(0).strip()
        for match in re.finditer(
            r"(?ms)^### (D-\d{3}):[^\n]*\n.*?(?=^### D-\d{3}:|^## |\Z)",
            decisions,
        )
    }
    return {
        decision_id: sha256_text(
            "\n".join(
                [
                    summary_rows.get(decision_id, ""),
                    detail_blocks.get(decision_id, ""),
                ]
            )
        )
        for decision_id in sorted(set(summary_rows) | set(detail_blocks))
    }


def changed_manifest_keys(current: dict[str, str], previous: dict[str, str]) -> list[str]:
    return sorted(
        key for key in set(current) | set(previous) if current.get(key) != previous.get(key)
    )


def vault_target(vault_root: Path, relative_path: str) -> Path:
    target = (vault_root / relative_path).resolve()
    try:
        target.relative_to(vault_root)
    except ValueError as error:
        raise ValueError(f"Refusing a target outside the vault: {target}") from error
    return target


def assert_generated_target(path: Path) -> None:
    if path.exists() and GENERATED_MARKER not in read_text(path)[:2_000]:
        raise RuntimeError(f"Refusing to overwrite non-generated vault note: {path}")


def write_generated(path: Path, content: str, *, dry_run: bool) -> str:
    assert_generated_target(path)
    if path.exists() and read_text(path) == content:
        return "unchanged"
    if dry_run:
        return "would-write"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return "written"


def project_link() -> str:
    return f'"[[{PROJECT_NAME}]]"'


def document_frontmatter(now: datetime, title: str, doc_type: str, source_hash: str) -> str:
    date = now.date().isoformat()
    return f"""---
id: document-{slug(title)}
type: document
status: final
area: []
created: {date}
updated: {date}
aliases: []
related:
  - {project_link()}
tags:
  - document
  - marketreason
  - generated
sample: false
doc_type: {doc_type}
project: {project_link()}
goal:
version: "generated"
review_date:
external_id: {slug(title)}
external_system: marketreason-repository
last_synced: {now.strftime(TIMESTAMP_FORMAT)}
source_sha256: {source_hash}
{GENERATED_MARKER}
cssclasses:
  - document-hub
---"""


def render_document(
    *, now: datetime, title: str, body: str, doc_type: str, source_hash: str
) -> str:
    return f"""{document_frontmatter(now, title, doc_type, source_hash)}

# {title}

> [!info] Generated mirror
> Repository sources are authoritative. This note is overwritten by scripts/sync_obsidian.py;
> do not edit it manually.

{body.rstrip()}
"""


def render_project_hub(now: datetime, checkpoint: str, next_action: str, source_hash: str) -> str:
    date = now.date().isoformat()
    return f"""---
id: project-marketreason
type: project
status: active
area: []
created: 2026-07-17
updated: {date}
aliases:
  - BiModal Stock GAT
related: []
tags:
  - project
  - research
  - market-intelligence
sample: false
goal:
priority: P2
health: on-track
start_date: 2026-07-17
target_date:
outcome: Build a reproducible, evidence-routed market intelligence research workbench.
next_action: {json.dumps(next_action)}
reviewed: {date}
external_id: marketreason
external_system: local-git
last_synced: {now.strftime(TIMESTAMP_FORMAT)}
source_sha256: {source_hash}
{GENERATED_MARKER}
cssclasses:
  - project-hub
---

# {PROJECT_NAME}

> [!info] Repository-connected project
> This generated hub mirrors the authoritative repository. Make decisions and implementation changes
> in the repository; run the Obsidian sync to refresh this view.

## Current status

![[{PROJECT_NAME} - Project Status]]

## Research

![[{PROJECT_NAME} - Research Index]]

## Decisions

![[{PROJECT_NAME} - Decision Register]]

## Updates

![[{PROJECT_NAME} - Updates]]

## Current checkpoint

{checkpoint}
"""


def render_research_note(now: datetime, source_path: Path, repo_root: Path) -> tuple[str, str]:
    relative_source = source_path.relative_to(repo_root).as_posix()
    source_content = read_text(source_path).strip()
    source_hash = sha256_text(source_content)
    source_title = title_from_markdown(source_path)
    title = f"{PROJECT_NAME} Research - {source_title}"
    date = now.date().isoformat()
    content = f"""---
id: note-marketreason-{slug(source_path.stem)}
type: note
status: developing
area: []
created: {date}
updated: {date}
aliases: []
related:
  - {project_link()}
tags:
  - note
  - research
  - marketreason
  - generated
sample: false
topic:
project: {project_link()}
external_id: {relative_source}
external_system: marketreason-repository
last_synced: {now.strftime(TIMESTAMP_FORMAT)}
source_sha256: {source_hash}
{GENERATED_MARKER}
cssclasses:
  - document-hub
---

# {title}

> [!info] Generated research mirror
> Repository source: {relative_source}. The repository copy is authoritative; rerun the sync after
> changing it. Do not edit this mirror manually.

## Mirrored content

{source_content}
"""
    return f"{title}.md", content


def read_previous_source_hash(path: Path) -> str | None:
    if not path.exists():
        return None
    match = re.search(r"(?m)^source_sha256: ([0-9a-f]{64})$", read_text(path))
    return match.group(1) if match else None


def read_embedded_manifest(path: Path, marker: str) -> dict[str, str]:
    if not path.exists():
        return {}
    match = re.search(
        rf"(?m)^<!-- {re.escape(marker)}: (\{{.*\}}) -->$",
        read_text(path),
    )
    if not match:
        return {}
    try:
        value = json.loads(match.group(1))
    except json.JSONDecodeError:
        return {}
    if not isinstance(value, dict):
        return {}
    return {
        str(key): str(item)
        for key, item in value.items()
        if isinstance(key, str) and isinstance(item, str)
    }


def render_embedded_manifest(marker: str, values: dict[str, str]) -> str:
    payload = json.dumps(values, sort_keys=True, separators=(",", ":"))
    return f"<!-- {marker}: {payload} -->"


def normalize_legacy_utc_entry(entry: str) -> str:
    match = re.match(r"^- (\d{4}-\d{2}-\d{2} \d{2}:\d{2}) UTC( — .*)$", entry)
    if not match:
        return entry
    legacy_time = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
    local_time = legacy_time.astimezone(PROJECT_TIMEZONE)
    return f"- {local_time.strftime(TIMESTAMP_FORMAT)}{match.group(2)}"


def read_activity_entries(path: Path) -> list[str]:
    if not path.exists():
        return []
    marker = "## Activity log\n"
    content = read_text(path)
    if marker not in content:
        return []
    return [
        normalize_legacy_utc_entry(line)
        for line in content.split(marker, maxsplit=1)[1].splitlines()
        if line.startswith("- ")
    ]


def render_updates(
    *,
    now: datetime,
    source_hash: str,
    previous_hash: str | None,
    previous_entries: list[str],
    checkpoint: str,
    sources: dict[str, str],
    previous_sources: dict[str, str],
    decisions: dict[str, str],
    previous_decisions: dict[str, str],
) -> str:
    timestamp = now.strftime(TIMESTAMP_FORMAT)
    summary = checkpoint.splitlines()[0] if checkpoint else "Repository status refreshed."
    entries = previous_entries.copy()
    if previous_hash is None:
        entries.append(f"- {timestamp} — Initial project synchronization. {summary}")
    elif previous_hash != source_hash:
        changed_sources = changed_manifest_keys(sources, previous_sources)
        changed_decisions = changed_manifest_keys(decisions, previous_decisions)
        change_parts: list[str] = []
        if changed_sources:
            change_parts.append("sources: " + ", ".join(changed_sources))
        if changed_decisions:
            change_parts.append("decisions: " + ", ".join(changed_decisions))
        change_summary = "; ".join(change_parts) or "manifest details unavailable"
        entries.append(
            f"- {timestamp} — Repository source snapshot changed ({change_summary}). {summary}"
        )
    if not entries:
        entries.append(f"- {timestamp} — Repository status refreshed. {summary}")
    body = "\n".join(
        [
            "## Activity log",
            *entries,
            "",
            render_embedded_manifest(SOURCE_MANIFEST_MARKER, sources),
            render_embedded_manifest(DECISION_MANIFEST_MARKER, decisions),
        ]
    )
    return render_document(
        now=now,
        title=f"{PROJECT_NAME} - Updates",
        body=body,
        doc_type="report",
        source_hash=source_hash,
    )


def first_ordered_action(markdown: str) -> str:
    match = re.search(r"(?m)^\d+\. (.+)$", markdown)
    return match.group(1).strip() if match else "Review the repository handoff."


def validate_roots(repo_root: Path, vault_root: Path) -> tuple[Path, Path]:
    resolved_repo = repo_root.resolve()
    resolved_vault = vault_root.expanduser().resolve()
    if not resolved_repo.is_dir():
        raise ValueError(f"Repository root does not exist: {resolved_repo}")
    if not resolved_vault.is_dir() or not (resolved_vault / ".obsidian").is_dir():
        raise ValueError(f"Vault root must contain .obsidian: {resolved_vault}")
    return resolved_repo, resolved_vault


def research_paths(repo_root: Path) -> list[Path]:
    knowledge_dir = repo_root / "docs" / "knowledge"
    paths = sorted(path for path in knowledge_dir.glob("*.md") if path.name != "README.md")
    if not paths:
        raise ValueError(f"No research notes found under {knowledge_dir}")
    return paths


def check_vault_freshness(repo_root: Path, vault_root: Path) -> list[str]:
    repo_root, vault_root = validate_roots(repo_root, vault_root)
    sources = research_paths(repo_root)
    snapshot_hash = source_snapshot(repo_root, sources)
    issues: list[str] = []

    global_targets = [
        f"30 Projects/Active/{PROJECT_NAME}/{PROJECT_NAME}.md",
        f"40 Library/Documents/{PROJECT_NAME} - Project Status.md",
        f"40 Library/Documents/{PROJECT_NAME} - Decision Register.md",
        f"40 Library/Documents/{PROJECT_NAME} - Research Index.md",
        f"40 Library/Documents/{PROJECT_NAME} - Updates.md",
    ]
    for relative_path in global_targets:
        path = vault_target(vault_root, relative_path)
        if not path.exists():
            issues.append(f"missing generated note: {relative_path}")
            continue
        if GENERATED_MARKER not in read_text(path)[:2_000]:
            issues.append(f"note is not sync-owned: {relative_path}")
            continue
        actual_hash = read_previous_source_hash(path)
        if actual_hash != snapshot_hash:
            issues.append(f"stale source snapshot: {relative_path}")

    for source_path in sources:
        filename, _ = render_research_note(datetime.now(PROJECT_TIMEZONE), source_path, repo_root)
        relative_path = f"40 Library/Notes/{PROJECT_NAME}/{filename}"
        note_path = vault_target(vault_root, relative_path)
        if not note_path.exists():
            issues.append(f"missing research mirror: {relative_path}")
            continue
        if GENERATED_MARKER not in read_text(note_path)[:2_000]:
            issues.append(f"research note is not sync-owned: {relative_path}")
            continue
        expected_hash = sha256_text(read_text(source_path).strip())
        if read_previous_source_hash(note_path) != expected_hash:
            issues.append(f"stale research mirror: {relative_path}")
    return issues


def sync_vault(repo_root: Path, vault_root: Path, *, dry_run: bool) -> dict[str, str]:
    repo_root, vault_root = validate_roots(repo_root, vault_root)
    knowledge_paths = research_paths(repo_root)

    workplan = read_text(repo_root / "WORKPLAN.md")
    handoff = read_text(repo_root / "HANDOFF.md")
    decisions = read_text(repo_root / "DECISIONS.md")
    checkpoint = extract_section(workplan, "Current checkpoint")
    next_actions = extract_section(handoff, "Exact next implementation sequence")
    verification = extract_section(handoff, "Verification evidence")
    snapshot_hash = source_snapshot(repo_root, knowledge_paths)
    sources = source_manifest(repo_root, knowledge_paths)
    decisions_by_id = decision_manifest(decisions)
    now = datetime.now(PROJECT_TIMEZONE)
    results: dict[str, str] = {}

    hub_path = vault_target(vault_root, f"30 Projects/Active/{PROJECT_NAME}/{PROJECT_NAME}.md")
    results[str(hub_path)] = write_generated(
        hub_path,
        render_project_hub(
            now,
            checkpoint,
            first_ordered_action(next_actions),
            snapshot_hash,
        ),
        dry_run=dry_run,
    )

    research_links: list[str] = []
    for source_path in knowledge_paths:
        filename, content = render_research_note(now, source_path, repo_root)
        note_path = vault_target(vault_root, f"40 Library/Notes/{PROJECT_NAME}/{filename}")
        results[str(note_path)] = write_generated(note_path, content, dry_run=dry_run)
        research_links.append(
            f"- [[{filename.removesuffix('.md')}]] — {source_path.relative_to(repo_root)}"
        )

    status_body = f"""## Current checkpoint

{checkpoint}

## Owner input pending

{decision_rows(decisions)}

## Next verifiable actions

{next_actions}

## Latest verification evidence

{verification}

## Source of truth

- WORKPLAN.md — phase status and work items.
- HANDOFF.md — current state, evidence, risks, and next action.
- DECISIONS.md — owner decisions and unresolved gates.
"""
    status_path = vault_target(
        vault_root, f"40 Library/Documents/{PROJECT_NAME} - Project Status.md"
    )
    results[str(status_path)] = write_generated(
        status_path,
        render_document(
            now=now,
            title=f"{PROJECT_NAME} - Project Status",
            body=status_body,
            doc_type="report",
            source_hash=snapshot_hash,
        ),
        dry_run=dry_run,
    )

    decision_path = vault_target(
        vault_root, f"40 Library/Documents/{PROJECT_NAME} - Decision Register.md"
    )
    results[str(decision_path)] = write_generated(
        decision_path,
        render_document(
            now=now,
            title=f"{PROJECT_NAME} - Decision Register",
            body="\n".join(
                [
                    "## Authoritative decision mirror",
                    "",
                    decisions.strip(),
                ]
            ),
            doc_type="reference",
            source_hash=snapshot_hash,
        ),
        dry_run=dry_run,
    )

    index_body = "\n".join(
        [
            "## Mirrored research notes",
            "",
            "These generated notes mirror docs/knowledge/; use the repository for edits.",
            "",
            *research_links,
        ]
    )
    index_path = vault_target(
        vault_root, f"40 Library/Documents/{PROJECT_NAME} - Research Index.md"
    )
    results[str(index_path)] = write_generated(
        index_path,
        render_document(
            now=now,
            title=f"{PROJECT_NAME} - Research Index",
            body=index_body,
            doc_type="reference",
            source_hash=snapshot_hash,
        ),
        dry_run=dry_run,
    )

    updates_path = vault_target(vault_root, f"40 Library/Documents/{PROJECT_NAME} - Updates.md")
    previous_sources = read_embedded_manifest(updates_path, SOURCE_MANIFEST_MARKER)
    previous_decisions = read_embedded_manifest(updates_path, DECISION_MANIFEST_MARKER)
    results[str(updates_path)] = write_generated(
        updates_path,
        render_updates(
            now=now,
            source_hash=snapshot_hash,
            previous_hash=read_previous_source_hash(updates_path),
            previous_entries=read_activity_entries(updates_path),
            checkpoint=checkpoint,
            sources=sources,
            previous_sources=previous_sources,
            decisions=decisions_by_id,
            previous_decisions=previous_decisions,
        ),
        dry_run=dry_run,
    )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vault-root",
        type=Path,
        default=os.environ.get("MARKETREASON_OBSIDIAN_VAULT"),
        help="Obsidian vault root, or set MARKETREASON_OBSIDIAN_VAULT.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Report targets without writing.")
    mode.add_argument(
        "--check",
        action="store_true",
        help="Exit nonzero when the generated vault mirror is missing or stale.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.vault_root is None:
        print("Provide --vault-root or set MARKETREASON_OBSIDIAN_VAULT.", file=sys.stderr)
        return 2
    try:
        if args.check:
            issues = check_vault_freshness(REPOSITORY_ROOT, args.vault_root)
            if issues:
                for issue in issues:
                    print(f"stale  {issue}")
                return 1
            print("fresh  Obsidian mirror matches the authoritative repository snapshot.")
            return 0
        results = sync_vault(REPOSITORY_ROOT, args.vault_root, dry_run=args.dry_run)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Obsidian sync failed: {error}", file=sys.stderr)
        return 1
    for path, state in sorted(results.items()):
        print(f"{state:>11}  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
