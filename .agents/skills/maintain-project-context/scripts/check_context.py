#!/usr/bin/env python3
"""Read-only health check for the repository's durable context files."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


REQUIRED_FILES = (
    "AGENTS.md",
    "DECISIONS.md",
    "WORKPLAN.md",
    "HANDOFF.md",
    "README.md",
)
DECISION_ROW = re.compile(r"^\|\s*(D-\d{3})\s*\|.*\|\s*([^|]+?)\s*\|\s*$")


def inspect(root: Path) -> dict[str, object]:
    missing = [name for name in REQUIRED_FILES if not (root / name).is_file()]
    decisions: Counter[str] = Counter()
    decision_path = root / "DECISIONS.md"
    if decision_path.is_file():
        for line in decision_path.read_text(encoding="utf-8").splitlines():
            match = DECISION_ROW.match(line)
            if match:
                decisions[match.group(2).strip(" `*")] += 1

    return {
        "root": str(root),
        "missing": missing,
        "decision_statuses": dict(sorted(decisions.items())),
        "healthy": not missing,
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
        print("Required context: " + ("complete" if not missing else f"missing {', '.join(missing)}"))
        statuses = result["decision_statuses"]
        rendered = ", ".join(f"{key}={value}" for key, value in statuses.items())
        print(f"Decision table: {rendered or 'no decision rows found'}")
    return 0 if result["healthy"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
