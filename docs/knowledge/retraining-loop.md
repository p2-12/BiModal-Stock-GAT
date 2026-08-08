# EOD Monitoring and Retraining Control Loop

Last researched: 2026-07-17
Status: RT-0 through RT-4 implemented; RT-5 gate/publication foundation in progress

Implementation update, 2026-07-17: RT-0 and RT-1 are complete at the foundation level. The Python
3.12 uv lock passes 27 tests, formatting, lint, and typing. Training rejects direct publication; the
promotion boundary hashes the complete candidate, requires candidate-specific owner approval,
rejects stale champion state, atomically writes the serving pointer, and verifies it in the API.
The first persisted monitor measures data integrity, per-feature two-sample KS distance, and graph
edge turnover, carries alert persistence, and creates idempotent eligibility decisions. Challenger
behavior, MLflow alias transactions, rollback, and trusted approval authentication remain pending.

Package migration update, 2026-07-17: the canonical control-plane contracts and persisted monitor
now live under `src/marketreason/`. Legacy `src.retraining` paths are identity-preserving shims, so
existing callers remain compatible while capability-by-capability migration proceeds.

Causal-data update, 2026-07-17: runtime OHLCV and feature preparation no longer use backward fill.
The 30-calendar-day label resolves through XNYS and requires the exact expected session in the
dataset; a missing provider observation omits that snapshot instead of shifting the label forward.
Per-feature model-input masks remain open; the canonical raw-price gold observation snapshot is
implemented but is not yet the tensor/feature materialization.

Completeness update, 2026-07-30: a cutoff-aware observation grid now derives expected XNYS
session/listing pairs from revisioned active/delisted mappings, marks each pair observed or missing,
and writes deterministic gold Parquet plus contiguous completeness and label-maturity watermarks.
The persisted monitor records this reference, quarantines incomplete/mismatched canonical inputs,
and prohibits eligibility in explicit legacy graph-only mode.

RT-3 update, 2026-07-30: immutable champion-prediction batches carry probability, coverage,
segment, latency, bundle, and gold-snapshot lineage. Matured outcomes join only the exact first XNYS
session on or after the 30-calendar-day target and count unavailable labels without substitution.
The persisted monitor now reports prediction drift, coverage, realized direction/MAE/ECE, populated
segments, and operational integrity. Historical stable reports can produce an explicitly unapproved
threshold candidate; fixture evidence does not establish production-calibrated thresholds.

RT-4 update, 2026-07-30: an eligible monitor can enter isolated challenger composition only through
a candidate-specific owner launch approval bound to the exact monitor decision, graph/gold/config/
environment hashes, and expected champion digest. The content-derived run validates immutable
inputs, trains into its own directory, evaluates candidate and optional champion bundles on the same
frozen purged holdout, and persists hash-backed request/evaluation/report evidence without
publication. Complete reruns are idempotent; partial or mutated evidence is rejected. The current
legacy graph tensor lacks verified derivation from the gold table, so the run records that limitation
and promotion inspection rejects the bundle. Multi-fold/multi-seed evaluation, multi-metric gates,
aliases, and rollback remain RT-5 work.

Gold-tensor update, 2026-07-31: a package-owned materializer now derives deterministic graph arrays
from the exact hash-verified gold observation Parquet. Stable `listing_id` nodes preserve ticker
reuse and symbol changes; feature, active-node, and exact-label masks retain IPO/delist/missing-bar
structure without market-value imputation. The model-side cache keeps news empty under D-017.
Scaling, graph construction, target loss, calibration, baselines, monitoring, and evaluation honor
the masks. RT-4 accepts the lineage claim only when the typed dataset manifest's gold and output
hashes match the supplied artifacts.

RT-5 update, 2026-08-08: a package-owned deterministic gate engine now compares candidate and
champion evidence on the candidate's exact frozen test slice, records a shared slice digest, and
supports required improvement, non-inferiority, absolute, integrity, sample, seed, segment,
research-utility, operational, artifact, and API-smoke outcomes. Missing evidence is explicitly
inconclusive and causal-frame mismatches fail. Promotion requires a passed report, exact schema-v2
owner approval, and MLflow version tags bound to the bundle/report. `champion`, `challenger`, and
`rollback` aliases plus the serving pointer use a compensating transaction with smoke restoration;
rollback requires a separate exact owner approval. The checked-in gate policy is fixture-only and
the current RT-4 evidence remains one-seed/single-holdout with missing segment/research/API evidence,
so this update does not claim production-calibrated gates or a promotable real challenger.

## Owner-approved scope

- First-market scope: U.S. equities only.
- Data cadence: end of day; no intraday or real-time requirement in the first build.
- First implementation priority: establish reproducible initial training and validation, monitor the
  deployed model, and retrain when drift evidence warrants it.

Provider budget and news/data usage rights remain open, but they do not block a price-only,
network-free retraining foundation built from versioned fixtures.

## Current repository behavior

The repository has dataset-building, training, evaluation, MLflow, model-bundle, API, UI, offline
monitoring, owner-gated challenger composition, and the RT-5 gate/publication safety foundation.
Production-ready evaluation evidence remains incomplete:

1. The deprecated one-metric `retrain.py` stage-transition helper is disabled. Deterministic
   monitor/challenger/gate/register/promote commands now compose the control path.
2. Typed promotion gates and alias/pointer/rollback controls exist, but the checked-in thresholds
   are fixture-only and cannot authorize owner promotion review.
3. The current RT-4 run evaluates one configured seed and one final temporal holdout. Multi-seed
   walk-forward training/evaluation and paired uncertainty remain open.
4. Segment, research-utility, cost/drawdown/benchmark, and API-smoke evidence is not yet generated
   by the challenger evaluator, so the required gates remain inconclusive.
5. At audit time, `train --publish-current` copied a candidate bundle into the serving location
   before an independent promotion gate. It is now disabled; candidate creation and deployment are
   separate.
6. `/monitor/live` reads a validated persisted report and returns `unavailable` rather than
   synthetic values when no report exists. Data, feature-distribution, graph, prediction,
   exact-session realized-performance, segment, and operational metrics are available from
   manifest-backed evidence.
7. Reference/current windows, alert persistence, immutable eligibility decisions, delayed-label
   joins, and fixture rollback drills are implemented. Cooldown policy, shadow challenger
   evaluation, and a real registered-model rollback drill remain open.
8. Threshold-calibration logic is fixture-tested but deliberately cannot approve policy. Real
   calibration awaits sufficient history from an owner-approved provider.
9. `src.pipeline.challenger` validates exact launch evidence, requires a clean commit and owner
   approval, trains in an isolated content-derived directory, evaluates frozen splits, and writes an
   immutable non-publishing report. The new `src.pipeline.build_graph_tensors` output can satisfy
   its gold-lineage prerequisite; legacy independent tensors cannot.
10. `src.pipeline.gate_challenger` writes an immutable non-publishing gate report.
    `src.pipeline.promote` requires exact report-bound owner approval for RT-4 candidates, verifies
    registered-version tags, compensates failed alias/pointer changes, and performs approved rollback.

Relevant code: `src/marketreason/contracts/retraining.py`,
`src/marketreason/data/graph_tensors.py`, `src/marketreason/retraining/monitor.py`,
`src/pipeline/build_graph_tensors.py`, `src/pipeline/retrain.py`, `src/pipeline/train.py`,
`src/pipeline/evaluate.py`, `tests/test_graph_tensors.py`, `tests/test_data_quality.py`, and
`app/backend/service.py`.

Source: [MLflow model registry workflow](https://mlflow.org/docs/latest/ml/model-registry/workflow).

## Target control loop

```mermaid
flowchart LR
    A["U.S. EOD data closes"] --> B["Ingest immutable batch"]
    B --> C{"Schema, freshness, quality pass?"}
    C -- "No" --> Q["Quarantine and alert"]
    C -- "Yes" --> D["Materialize point-in-time snapshot"]
    D --> E["Score with champion"]
    E --> F["Record predictions and graph state"]
    F --> G["Update drift windows"]
    G --> H{"Labels mature and/or drift persists?"}
    H -- "No" --> I["Continue monitoring"]
    H -- "Yes" --> J["Create retraining decision"]
    J --> K["Build isolated challenger"]
    K --> L["Walk-forward and gate suite"]
    L -- "Fail" --> M["Reject with evidence"]
    L -- "Pass" --> N["Owner reviews promotion"]
    N -- "Approve" --> O["Move champion alias atomically"]
    N -- "Reject" --> M
    O --> P["Smoke test, monitor, retain rollback alias"]
```

Drift is a reason to investigate or create a challenger; it is not proof that a new model is better.

## Cadence and label maturity

### Every completed U.S. trading session

1. Wait for the provider's documented EOD completeness boundary.
2. Ingest and retain the raw batch plus retrieval manifest.
3. Validate schema, sessions, identifiers, duplicates, missingness, OHLC invariants, returns,
   corporate-action flags, universe changes, and freshness.
4. Materialize a versioned EOD evidence/feature snapshot.
5. Run champion batch inference and store predictions, probabilities, abstentions, graph statistics,
   model/data versions, and trace ID.
6. Calculate metrics that need no realized label: data health, feature/prediction/graph drift,
   confidence, coverage, latency, and source health.

### When 30-calendar-day labels mature

1. Resolve the first valid U.S. trading close on or after the target date using an exchange calendar.
2. Join the outcome to the original prediction by immutable prediction/snapshot ID.
3. Never recompute the original feature snapshot with corrected future knowledge.
4. Calculate realized model, calibration, coverage, stability, and research-simulation metrics for
   sufficiently populated windows.
5. Record late corrections as new metric versions with their own retrieval time.

### Proposed initial review schedule

- EOD: ingestion, data checks, prediction recording, and label-maturity processing.
- Weekly: drift-window report and alert-state update.
- Monthly: retraining-eligibility review, provided enough independent matured observations exist.
- Event-driven: quarantine for schema/source corruption; rollback review for severe post-deployment
  regression.

Exact windows and thresholds remain proposals. Overlapping 30-day labels are not independent, so
eligibility must use observation counts and elapsed horizon blocks rather than treating every daily
row as an independent result.

## Monitoring contract

Every metric declares: name/version, entity scope, reference/current window, sample count, value,
warning/failure threshold, direction, severity, status, reasons, dataset/model versions, and time.

| Layer | Monitor | Typical action |
| --- | --- | --- |
| Source/data health | freshness, completeness, schema, duplicates/revisions, corporate actions, universe churn | quarantine; never retrain corrupt data |
| Feature drift | univariate distributions and multivariate/regime summaries | observe or challenger eligibility |
| Prediction drift | score/class/confidence/abstention distributions and coverage | observe or challenger eligibility |
| Graph drift | edge turnover, weights, density, centrality, connected components | observe or challenger eligibility |
| Realized performance | error/ranking/classification, calibration, coverage and segment stability | challenger or rollback review |
| Research utility | turnover, cost-adjusted simulation, drawdown and benchmark-relative behavior | promotion/non-inferiority gate |
| Operations | inference failures, latency, invalid output, bundle/data mismatch | quarantine or rollback |

Guardrails:

- Calibrate thresholds from stable historical windows rather than copying library defaults.
- Use minimum sample requirements and persistent alerts to limit false positives.
- Segment by sector, liquidity, regime, and active/delisted status when samples permit.
- Maintain a fixed validation anchor plus a rolling reference.
- Never trigger retraining solely because source data is corrupt or incomplete.

Evidently can calculate configurable reference-versus-current distribution drift, but its docs call
for separate null checks and allow custom methods/thresholds. It should be an optional metric engine
behind project-owned contracts, not the owner of policy. NannyML is worth a later spike for delayed
targets, but its confidence-based estimator assumes calibrated probabilities and cannot replace
realized 30-day evaluation.

Sources: [Evidently data drift](https://docs.evidentlyai.com/metrics/explainer_drift) and
[NannyML confidence-based estimation](https://nannyml.readthedocs.io/en/main/nannyml/nannyml.performance_estimation.confidence_based.html).

## Retraining state machine

| State | Meaning | Typical next state |
| --- | --- | --- |
| `healthy` | checks pass; no persistent warning | `observe` or `quarantined` |
| `observe` | warning exists but evidence is insufficient | `healthy`, `eligible`, or `quarantined` |
| `eligible` | persistent evidence and enough matured data | `candidate_running` |
| `candidate_running` | isolated snapshot is training/evaluating | `candidate_passed` or `candidate_failed` |
| `candidate_passed` | all automated gates pass | `awaiting_owner` |
| `awaiting_owner` | promotion report is complete | `promoted` or `candidate_rejected` |
| `promoted` | champion alias moved and smoke tests pass | `healthy` or `rollback_review` |
| `quarantined` | data/source/artifact integrity failed | `healthy` after repair/backfill |
| `rollback_review` | serving regression or integrity incident | restore prior champion or waive |

Every transition writes immutable `retrain_decision.json` evidence with rule results, artifact IDs,
actor, timestamp, prior/new state, and reason. Idempotency keys prevent duplicate candidates.

## Challenger validation and promotion

### Isolation

- Freeze the gold dataset snapshot, universe, labels-as-known cutoff, configuration, feature schema,
  code commit, environment lock, seeds, and source manifests.
- Write the candidate to its own directory and MLflow run. Never use `--publish-current` while
  training a candidate.
- Verify bundle checksums and load it in a clean process before evaluation.

### Evaluation

- Use purged/embargoed walk-forward folds consistent with the 30-day outcome horizon.
- Keep an untouched final temporal holdout and compare champion/challenger on identical slices.
- Compare with naive, linear/tree, current GAT, and later dense/MoE baselines.
- Use multiple seeds when training variance is material.
- Report uncertainty and paired differences, not only point estimates.
- Evaluate meaningful segments and mark insufficient samples as inconclusive.

Represent gates as data rather than hard-coded `candidate < champion` logic:

```text
metric | direction | minimum_delta | max_regression | required | segment | window
```

A candidate needs all integrity checks, primary-metric practical improvement, non-inferior
calibration/stability/key segments, acceptable simulation/latency/failure metrics, a clean bundle/API
smoke test, and initially an owner-approved promotion report.

Do not repeatedly tune on the final holdout. Roll evaluation windows under a documented policy.

## Registry, deployment, and rollback

- Retain MLflow and use registered-model aliases such as `champion`, `challenger`, and `rollback`;
  use tags for validation status, dataset, schema, git commit, and decision ID. MLflow recommends
  aliases/tags and has deprecated model stages.
- Serving resolves one immutable bundle version. Moving an alias does not mutate a bundle.
- Promotion retains the old champion as `rollback`, moves the approved version to `champion`,
  publishes the serving pointer atomically, and runs smoke/integrity checks.
- A failed smoke test restores the prior pointer/alias and records a failed deployment decision.

Source: [MLflow aliases and tags](https://mlflow.org/docs/latest/ml/model-registry/workflow).

## Orchestration and packages

First implement deterministic domain functions and network-free CLI tests. Orchestration calls those
functions; it must not contain drift or promotion policy.

- Retain MLflow for experiment runs, artifacts, versions, aliases, and tags.
- Use Pydantic for monitor, gate, decision, and promotion contracts.
- Use Pandera/Arrow schemas for monitoring tables.
- Evaluate Evidently behind the drift interface after comparison on project fixtures.
- Defer NannyML until probabilities are demonstrably calibrated.
- Add Dagster after the vertical slice is deterministic. EOD snapshots, matured labels, monitoring
  reports, candidates, and promotion reports become partitioned assets. Dagster asset jobs can be
  launched manually, on schedules, or from sensors.

Source: [Dagster asset jobs](https://master.dagster.dagster-docs.io/concepts/assets/asset-jobs).

## Web exploration requirements

The retained web app should show champion/rollback versions, data cutoff, EOD and label watermarks,
drift trends and windows, alert persistence, impacted segments, retraining state, gate evidence,
decision history, smoke-test result, and rollback readiness.

Until authentication exists, promotion remains a CLI/manual registry action and the UI is read-only.

## First implementation milestone

1. **RT-0 Baseline (complete):** lock the environment, run existing tests, reproduce one training bundle, and
   document failures without changing behavior.
2. **RT-1 Contracts (complete):** add monitoring, metric, alert, decision, gate, promotion, and alias contracts.
3. **RT-2 Reproducible data (complete):** version U.S. EOD datasets/windows and remove causal backward fill.
4. **RT-3 Real monitoring (complete at the offline foundation level):** replace synthetic output
   and mean-only helpers with persisted manifest-backed metrics. Production threshold calibration
   remains evidence-gated.
5. **RT-4 Challenger (complete at the offline foundation level):** compose validated immutable
   inputs -> owner-gated isolated training -> frozen-holdout evaluation -> hash-backed report without
   publishing candidates. The gold-derived tensor prerequisite is implemented; RT-5 gates remain
   required for promotable evidence.
6. **RT-5 Promotion (foundation implemented):** typed deterministic gates, report-bound owner
   approval, aliases/tags, compensating publication, pointer smoke verification, and rollback are
   implemented. Multi-seed walk-forward, historical threshold calibration, segment/research/API
   evidence, and a trusted approval surface remain open.
7. **RT-6 Orchestration:** schedule only after RT-1 through RT-5 are deterministic.
8. **RT-7 UI:** expose real monitoring, gate evidence, lineage, and history read-only first.

Exit criteria: a fixture EOD batch is idempotent; labels mature without leakage; drift creates one
auditable decision; a challenger cannot overwrite the champion; gates are reproducible; promotion
is atomic and owner-authorized; and the prior champion can be restored and smoke-tested.

## Approved governance boundary

D-020 is accepted. Automate EOD monitoring and retraining eligibility, but initially require an
owner action to launch a challenger and always require owner approval to promote it. Drift by itself
cannot consume training resources or change the served model. Revisit automatic challenger creation
only after successful shadow cycles; revisit automatic promotion only as a separate owner decision
after reliable gates and rollback drills are demonstrated.
