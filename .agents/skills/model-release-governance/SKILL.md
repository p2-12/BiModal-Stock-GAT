---
name: model-release-governance
description: Inspect MarketReason model candidates and apply the owner-gated challenger, promotion, serving-pointer, and rollback controls. Use when training a candidate, reviewing monitoring eligibility, evaluating promotion evidence, applying an approval, investigating serving integrity, or preparing rollback evidence.
---

# Model Release Governance

Preserve D-020: monitoring may create an eligibility decision, but the owner launches challengers and approves every champion promotion. Never let convenience turn a candidate into production.

## Classify the requested action

1. Read `DECISIONS.md`, `docs/runbooks/retrain.md`, and `docs/knowledge/retraining-loop.md`.
2. Keep distinct the implemented controls and roadmap items. The current local approval file is integrity-bound, not authenticated; the UI remains read-only.
3. Reject or escalate any request that would enable autonomous trading, launch a challenger without owner action, promote without candidate-specific approval, or bypass a quarantine.
4. Record `Decision impact: D-020` plus any other affected decision IDs. A release decision ID is
   immutable run evidence; it is not a substitute for a project decision or owner approval.

## Candidate and evaluation evidence

- Train only into an isolated candidate directory; `train --publish-current` and direct current-directory publication are disabled.
- Freeze and record gold dataset snapshot, labels-as-known cutoff, universe, feature schema, configuration, code commit, environment lock, seeds, and source manifests.
- Evaluate challenger and champion on identical purged/embargoed walk-forward slices plus the untouched final temporal holdout. Require integrity, practical primary-metric improvement, non-inferior calibration/stability/segments, acceptable research utility and operational behavior, and a clean bundle/API smoke test.
- Treat drift as evidence for observation or owner review, not evidence that a candidate should train or promote. Quarantine integrity failures and repair/backfill before resuming.

## Owner-gated publication and rollback

1. Run `uv run python -m src.pipeline.promote inspect --candidate-dir <candidate>` and retain its descriptor and digest with the full validation report.
2. Obtain explicit owner approval bound to that candidate directory and bundle digest. For a later champion, bind the expected current digest too. Do not create an approval file or infer approval on the owner’s behalf.
3. Apply only the reviewed approval with `uv run python -m src.pipeline.promote apply ...`; the operation may atomically replace the serving pointer, never mutate the candidate bundle.
4. Verify pointer and bundle digests through the serving/API smoke test. Preserve the prior champion and a tested rollback pointer.
5. Write immutable decision evidence with actor, timestamp, state transition, artifacts, rules,
   reason, governing project decision IDs, and links to the validation evidence. Report unimplemented
   alias, rollback, orchestration, or authentication safeguards as limitations.
