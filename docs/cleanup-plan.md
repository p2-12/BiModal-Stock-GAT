# Non-Destructive Cleanup and Migration Plan

Status: proposed; execution requires an owner-approved recoverable checkpoint.

## Why cleanup is gated

The repository entered the audit with substantial uncommitted work. Generated artifacts are easy to
identify, but several untracked files are legitimate source, fixtures, and tests. Cleanup must not
turn into accidental loss or an unreviewable architecture rewrite.

## Classification from the 2026-07-17 audit

### Preserve as active work

- Modified API, service, training, provider, documentation, and notebook files.
- `src/pipeline/build_dataset.py` and `src/pipeline/fetch_provider_fixtures.py`.
- `tests/fixtures/`, `tests/test_provider_fixtures.py`, and `tests/test_training_bundle.py`.
- Existing model/data artifacts until a reproducible replacement and backup policy are approved.

### Generated/local-only

- `.DS_Store` files.
- `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, and future `.mypy_cache/`.
- `artifacts/`, `mlflow.db`, and local `mlruns/`.
- Local environment, coverage, logs, and secret files covered by `.gitignore`.

### Structural decisions, not cleanup

- Deleted `src/adapters/__init__.py`, `src/domain/__init__.py`, and
  `src/interfaces/__init__.py`.
- Moving `src/` into the new package, splitting `app/backend/service.py`, renaming `app/` to `apps/`,
  or archiving the notebook.
- Replacing `requirements.txt` with authoritative PEP 621 dependencies.

## Proposed execution sequence

1. Review the full dirty diff and identify which current edits form one recoverable baseline.
2. Create an approved branch/commit or other explicit backup; record its identifier in `HANDOFF.md`.
3. Bootstrap the current environment and capture tests before code moves.
4. Remove tracked `.DS_Store` files and local caches only after the checkpoint.
5. Move local artifacts to an approved external/data directory or retain them ignored; do not delete
   the only copy of a dataset or model.
6. Introduce the new package skeleton and compatibility imports.
7. Move one capability at a time with tests, then remove shims only after all callers migrate.
8. Consolidate dependencies and containers after the import graph is stable.
9. Archive or rewrite `main_notebook.ipynb` only after useful experiments are represented by scripts,
   tests, or knowledge notes.
10. Update README, architecture, work plan, decision register, and handoff in the same change set.

## Completion checks

- `git status --ignored` shows only expected local outputs.
- A fresh clone can install from one locked dependency definition.
- No application path requires a generated file that is neither reproducible nor documented.
- Existing baseline and new vertical-slice tests both pass.
- The handoff identifies where large artifacts live and how to regenerate them.
