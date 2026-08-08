# Implementation History

This ledger connects the repository's local Git checkpoints to the work-plan milestones and owner
decisions they implement. Git remains the authority for exact file content, `DECISIONS.md` remains
the authority for owner choices, and `HANDOFF.md` remains the authority for the current resumption
state. A commit listed here is implementation evidence; it does not approve or change a decision.

## Current checkpoint line

- Branch: `codex/reframe-foundation-checkpoint`
- Branch base: `bc4a947` (`Implement 30-day portfolio signal overhaul`)
- Recovery boundary: `91beccf` (`checkpoint: preserve reframe foundation`)
- Latest implementation checkpoint covered by this ledger: `1d5ad3a`
- Remote state at the 2026-08-08 audit: the checkpoint branch has no upstream and remains unpushed.

The first-parent history from the recovery boundary is linear:

| Commit | Date | Milestone/evidence | Governing decisions |
| --- | --- | --- | --- |
| `91beccf` | 2026-07-17 | Preserved the audited pre-cleanup reframe foundation on a recoverable branch. | D-001 through D-021 as then recorded; no new approval |
| `db4c184` | 2026-07-17 | Adopted the MarketReason project identity in repository-facing metadata and plans. | D-022 |
| `a11826b` | 2026-07-17 | Began the compatibility-preserving `marketreason` package migration and typed canonical slice. | D-013, D-014, D-019, D-022; D-023 was still pending |
| `dd4190f` | 2026-07-17 | Enforced XNYS-based exact-session labels and removed causal backward-fill behavior. | D-013, D-014, D-018, D-019 |
| `7caf67f` | 2026-07-17 | Added explicit EOD observation completeness and label-maturity watermarks. | D-013, D-014, D-018, D-019 |
| `9c5ed87` | 2026-07-17 | Reconciled RT-2 planning and handoff evidence after the causal-data slices. | Decision impact: none |
| `7feb8d2` | 2026-07-30 | Added repository skills, decision-detail validation, quality-ladder parity, and the optional Obsidian mirror. | D-010, D-011, D-020; no unresolved choice was approved |
| `504f426` | 2026-07-30 | Recorded the governance verification checkpoint and exact resumption state. | Decision impact: none |
| `4cd2019` | 2026-07-30 | Completed the point-in-time security master and immutable EOD gold dataset; enabled the approved package build. | D-013, D-014, D-018, D-019, D-023 |
| `5642595` | 2026-07-30 | Added local-first configuration gates, offline provider bakeoff fixtures, and RT-3 prediction/outcome monitoring. | D-012, D-019, D-020, D-024; D-017 remained blocked |
| `8b37c89` | 2026-08-08 | Added owner-gated RT-4 challenger execution and deterministic gold-derived graph tensors. | D-013, D-014, D-019, D-020; D-017 remained blocked |
| `1d5ad3a` | 2026-08-08 | Added RT-5 multi-gate reports, MLflow aliases, exact owner promotion/rollback approvals, and compensated serving-pointer publication. | D-009, D-019, D-020 |

Detailed test and verification evidence for the latest checkpoint lives in `HANDOFF.md`. The phase
status and incomplete acceptance criteria live in `WORKPLAN.md`; in particular, RT-5 remains in
progress because multi-seed walk-forward, populated segment/research/API evidence, calibrated gate
thresholds, owner policy approval, and a real local MLflow drill are not complete.

## Preserved local recovery references

- `archive/github-desktop-main-stash-2026-05-06` preserves the previously dangling GitHub Desktop
  stash commit `3741add`. It contains an older notebook plus large demo data/cache files and is kept
  local and unpushed. Do not prune it until the owner confirms those artifacts have another verified
  backup or are reproducible and disposable.
- The amended intermediate RT-5 commit objects remain recoverable through the local reflog for its
  retention period. `1d5ad3a` is the final reachable RT-5 checkpoint and the only RT-5 hash this
  ledger treats as authoritative.

## How to record the next slice

1. Begin from a clean tracked tree and preserve unrelated ignored artifacts.
2. Name the active `WORKPLAN.md` item and governing decision IDs before implementation.
3. Keep one commit per coherent, verified slice; separate implementation from a later handoff-only
   reconciliation when that improves reviewability.
4. Run the focused checks and locked quality ladder before committing.
5. Update `DECISIONS.md` only for real owner outcomes or implementation evidence; never infer
   approval from a commit.
6. Update this ledger, `WORKPLAN.md`, and `HANDOFF.md` when a new milestone checkpoint becomes the
   resumption boundary.
7. Leave local branches, archive tags, and commits unpushed unless the owner explicitly requests a
   push.
