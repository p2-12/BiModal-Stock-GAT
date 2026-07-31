#!/usr/bin/env python3
"""Read-only health check for the repository's durable context and decision records."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, TypedDict

REQUIRED_FILES = (
    "AGENTS.md",
    "DECISIONS.md",
    "WORKPLAN.md",
    "HANDOFF.md",
    "README.md",
)
ALLOWED_STATUSES = {
    "accepted",
    "owner-input-needed",
    "proposed",
    "rejected",
    "superseded",
}
DECISION_ROW = re.compile(r"^\|\s*(D-\d{3})\s*\|.*\|\s*([^|]+?)\s*\|\s*$")
DETAIL_BLOCK = re.compile(r"(?ms)^### (D-\d{3}):[^\n]*\n(.*?)(?=^### D-\d{3}:|^## |\Z)")
FIELD = re.compile(r"(?m)^- ([A-Za-z][A-Za-z /-]+):")
STATUS_FIELD = re.compile(r"(?m)^- Status: ([a-z-]+)\s*$")
COMMON_DETAIL_FIELDS = {
    "Status",
    "Context",
    "Rationale",
    "Alternatives",
    "Consequences",
    "Evidence",
    "Implementation evidence",
    "Revisit when",
    "History",
}


@dataclass(frozen=True)
class DecisionRow:
    decision_id: str
    status: str


class InspectResult(TypedDict):
    root: str
    missing: list[str]
    decision_statuses: dict[str, int]
    decision_summary_count: int
    decision_detail_count: int
    errors: list[str]
    warnings: list[str]
    healthy: bool


def parse_summary(markdown: str) -> list[DecisionRow]:
    rows: list[DecisionRow] = []
    for line in markdown.splitlines():
        match = DECISION_ROW.match(line)
        if match:
            rows.append(
                DecisionRow(
                    decision_id=match.group(1),
                    status=match.group(2).strip(" `*"),
                )
            )
    return rows


def parse_details(markdown: str) -> list[tuple[str, str]]:
    return [(match.group(1), match.group(2)) for match in DETAIL_BLOCK.finditer(markdown)]


def missing_detail_fields(status: str, block: str) -> set[str]:
    fields = set(FIELD.findall(block))
    missing = COMMON_DETAIL_FIELDS - fields
    if status in {"accepted", "rejected", "superseded"}:
        missing.update({"Date", "Decision"} - fields)
        if not {"Owner statement", "Approval evidence"} & fields:
            missing.add("Owner statement or Approval evidence")
    else:
        missing.update({"Date proposed", "Recommendation", "Approval evidence"} - fields)
    return missing


def duplicate_values(values: Iterable[str]) -> list[str]:
    counts = Counter(values)
    return sorted(value for value, count in counts.items() if count > 1)


def inspect(root: Path) -> InspectResult:
    missing = [name for name in REQUIRED_FILES if not (root / name).is_file()]
    errors: list[str] = []
    warnings: list[str] = []
    status_counts: Counter[str] = Counter()
    summary_rows: list[DecisionRow] = []
    detail_rows: list[tuple[str, str]] = []
    decision_path = root / "DECISIONS.md"
    if decision_path.is_file():
        decision_markdown = decision_path.read_text(encoding="utf-8")
        summary_rows = parse_summary(decision_markdown)
        detail_rows = parse_details(decision_markdown)
        status_counts.update(row.status for row in summary_rows)

        duplicate_summary_ids = duplicate_values(row.decision_id for row in summary_rows)
        if duplicate_summary_ids:
            errors.append("Duplicate decision summary IDs: " + ", ".join(duplicate_summary_ids))
        duplicate_detail_ids = duplicate_values(decision_id for decision_id, _ in detail_rows)
        if duplicate_detail_ids:
            errors.append("Duplicate detailed decision IDs: " + ", ".join(duplicate_detail_ids))

        invalid_statuses = sorted(
            {row.status for row in summary_rows if row.status not in ALLOWED_STATUSES}
        )
        if invalid_statuses:
            errors.append("Invalid decision statuses: " + ", ".join(invalid_statuses))

        summary_by_id = {row.decision_id: row for row in summary_rows}
        details_by_id = {decision_id: block for decision_id, block in detail_rows}
        missing_details = sorted(set(summary_by_id) - set(details_by_id))
        extra_details = sorted(set(details_by_id) - set(summary_by_id))
        if missing_details:
            errors.append("Decision records missing detail: " + ", ".join(missing_details))
        if extra_details:
            errors.append("Detailed decisions missing from summary: " + ", ".join(extra_details))

        decision_numbers = sorted(int(row.decision_id.removeprefix("D-")) for row in summary_rows)
        if decision_numbers:
            expected_numbers = list(range(1, max(decision_numbers) + 1))
            if decision_numbers != expected_numbers:
                errors.append("Decision IDs are not a unique contiguous sequence starting at D-001")
        else:
            errors.append("No decision summary rows found")

        for decision_id, block in detail_rows:
            summary = summary_by_id.get(decision_id)
            if summary is None:
                continue
            status_match = STATUS_FIELD.search(block)
            if not status_match:
                errors.append(f"{decision_id} detail has no Status field")
                continue
            detail_status = status_match.group(1)
            if detail_status != summary.status:
                errors.append(
                    f"{decision_id} status mismatch: summary={summary.status}, "
                    f"detail={detail_status}"
                )
            missing_fields = sorted(missing_detail_fields(summary.status, block))
            if missing_fields:
                errors.append(f"{decision_id} detail missing fields: " + ", ".join(missing_fields))

        unresolved_ids = {
            row.decision_id
            for row in summary_rows
            if row.status in {"owner-input-needed", "proposed"}
        }
        for filename in ("WORKPLAN.md", "HANDOFF.md"):
            path = root / filename
            if not path.is_file():
                continue
            content = path.read_text(encoding="utf-8")
            absent = sorted(
                decision_id for decision_id in unresolved_ids if decision_id not in content
            )
            if absent:
                errors.append(
                    f"{filename} does not name unresolved decisions: " + ", ".join(absent)
                )

        accepted_without_exact_statement = [
            decision_id
            for decision_id, block in detail_rows
            if summary_by_id.get(decision_id)
            and summary_by_id[decision_id].status == "accepted"
            and "- Owner statement:" not in block
        ]
        if accepted_without_exact_statement:
            warnings.append(
                "Accepted records use reconstructed approval evidence rather than an owner "
                "statement: " + ", ".join(sorted(accepted_without_exact_statement))
            )

    return {
        "root": str(root),
        "missing": missing,
        "decision_statuses": dict(sorted(status_counts.items())),
        "decision_summary_count": len(summary_rows),
        "decision_detail_count": len(detail_rows),
        "errors": errors,
        "warnings": warnings,
        "healthy": not missing and not errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    result = inspect(args.root.resolve())
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(f"Repository: {result['root']}")
        missing = result["missing"]
        print(
            "Required context: " + ("complete" if not missing else f"missing {', '.join(missing)}")
        )
        statuses = result["decision_statuses"]
        rendered = ", ".join(f"{key}={value}" for key, value in statuses.items())
        print(f"Decision table: {rendered or 'no decision rows found'}")
        print(
            "Decision details: "
            f"{result['decision_detail_count']}/{result['decision_summary_count']}"
        )
        for warning in result["warnings"]:
            print(f"Warning: {warning}")
        for error in result["errors"]:
            print(f"Error: {error}")
    return 0 if result["healthy"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
