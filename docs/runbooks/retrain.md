# Retrain Runbook

Status: the D-020 publication boundary and persisted data/feature/graph/prediction/performance/
operations monitoring foundation are implemented. Owner-gated isolated challenger composition is
implemented at the RT-4 offline-foundation level. Gold-derived mask-aware graph tensors are
implemented; multi-metric promotion gates, MLflow alias transactions, and rollback automation are
not yet implemented.

See `docs/knowledge/retraining-loop.md` for the approved U.S. EOD design, metric layers, state
machine, validation gates, and Phase RT exit criteria.

## Safety rules

1. `train --publish-current` and `--current-dir` are disabled. Training only writes a candidate.
2. Never retrain on a quarantined, incomplete, future-leaking, or unversioned dataset.
3. A drift alert does not authorize promotion. The challenger must pass the same frozen evaluation
   gates as the champion and requires owner approval initially.
4. Preserve the current champion, its exact dataset/config manifests, and a tested rollback pointer.
5. Treat bootstrap monitor thresholds as uncalibrated until historical reference-window calibration
   is recorded. A persisted alert may authorize owner review, never training or publication.

## Implemented monitoring procedure

1. Build or select an immutable graph artifact, matching dataset version, and validated canonical
   gold manifest covering the reference/current windows.
2. Run `uv run python -m src.pipeline.monitor --dataset <graph_arrays.npz> --dataset-version
   <version> --gold-manifest <gold/manifest.json> --output artifacts/monitoring/latest.json`.
   Use `--legacy-unverified` only for graph inspection; that mode cannot create eligibility.
3. Review gold lineage, completeness/label-maturity watermarks, data integrity, per-feature KS
   drift, graph turnover, window sizes, active alerts, and the immutable eligibility decision.
   History is stored by report ID beside `latest.json`.
4. A data-integrity failure enters `quarantined`; repair/backfill the source rather than retraining.
5. A first drift breach enters `observe`. Only a repeated breach with enough samples and verified
   gold coverage may enter `eligible`, and the owner must still decide whether to launch a
   challenger.

### Champion prediction and matured-outcome procedure

1. Persist champion outputs with `uv run python -m src.pipeline.record_predictions --predictions
   <predictions.jsonl> --gold-manifest <gold/manifest.json> --output-root artifacts`. One batch must
   use one verified champion bundle/version and a complete gold origin.
2. When the 30-calendar-day horizon has elapsed, run `uv run python -m
   src.pipeline.join_prediction_outcomes --prediction-manifest <predictions/manifest.json>
   --gold-manifest <later-gold/manifest.json> --output-root artifacts`.
3. The join requires the exact first XNYS session on or after each target date. Missing observations
   are counted as exclusions; never substitute a later close or impute a future value.
4. Pass `--prediction-manifest` and, when available, `--outcome-manifest` to
   `src.pipeline.monitor`. Review prediction/gold/champion lineage, confidence drift, coverage,
   realized direction/MAE/ECE, populated segments, p95 latency, failures, and bundle integrity.
5. Any lineage, inference, or bundle-integrity failure quarantines the report. Do not launch a
   challenger from quarantined evidence.
6. `src.pipeline.calibrate_monitoring` can derive a threshold candidate only from enough
   integrity-verified, non-quarantined stable reports and elapsed horizon blocks. Its output is
   always unapproved. Review it against full historical evidence before changing policy.

## Implemented D-020 safety slice

1. Run `uv run python -m src.pipeline.promote inspect --candidate-dir <candidate>` to verify all required
   files and calculate the exact bundle/file SHA-256 digests.
2. Present the descriptor and complete validation report to the owner.
3. Only after candidate-specific approval, create the approval JSON documented in `README.md`. It
   must bind the candidate directory/digest and, after the initial champion, the expected current
   champion digest.
4. Run `uv run python -m src.pipeline.promote apply --candidate-dir <candidate> --approval <approval.json>
   --pointer artifacts/current_bundle.json`.
5. The command rejects missing/false approval, changed candidate files, and stale champion state,
   then atomically replaces only the serving pointer. Repeating the same decision is idempotent.
6. The API verifies the pointer and every required bundle-file digest before loading the model.

This local approval file is not yet authenticated or signed. Keep the file under ignored artifacts,
and do not treat possession of a writable file as proof of owner identity. A trusted approval surface
and registry-alias transaction remain RT-5 work.

Provider credentials are not required for any procedure above when manifests and fixtures already
exist locally. See `docs/runbooks/configuration.md` before deliberately refreshing live price/SEC
samples; news remains blocked by D-017.

## Implemented gold-to-tensor procedure

1. Select a validated immutable gold snapshot whose `dataset_version` currently matches
   `configs/data.yaml`, and identify the stable market-proxy `listing_id` rather than relying on its
   current ticker.
2. Commit the exact code/configuration state. Verified tensor materialization refuses a dirty
   worktree.
3. Run `uv run python -m src.pipeline.build_graph_tensors --gold-manifest <manifest.json>
   --market-proxy-listing-id <listing-id> --config-dir configs --environment-lock uv.lock
   --output-root artifacts/datasets`.
4. Review `dataset_manifest.json`. It binds the gold manifest and observation hashes, feature
   schema, XNYS/exact-label rules, lookback/graph parameters, stable listing IDs, code commit,
   environment lock, array/dataset hashes, and mask semantics.
5. Missing engineered features, inactive listings, and unavailable exact-session labels remain in
   explicit `price_mask`, `node_mask`, and `label_mask` arrays. Numeric zeros are storage
   placeholders only; do not consume them without their masks.
6. Repeating the same complete build is idempotent. Partial output, changed deterministic arrays,
   and mismatched hashes require inspection rather than overwrite.
7. Supply the versioned arrays, PyTorch dataset, and manifest to monitoring and RT-4 inspection.
   Legacy independent graph artifacts remain unverified.

No API key, provider call, news right, or owner challenger approval is required to create this
offline derived artifact.

## Implemented RT-4 challenger procedure

1. Commit the exact code/configuration state. The RT-4 CLI refuses a dirty worktree.
2. Confirm the persisted monitor is `eligible`, has verified complete gold lineage, requests owner
   review, and is not quarantined. Drift itself still does not authorize training.
3. Run `uv run python -m src.pipeline.challenger inspect` with the monitor, gold, graph arrays,
   training dataset, dataset manifest, config directory, environment lock, and current champion
   pointer. Preserve the printed hashes.
4. Present those inputs and the expected resource cost to the owner. Only the owner creates the
   typed launch approval; it must bind the monitor/report decision, graph dataset, dataset manifest,
   gold manifest, config, and expected champion digests exactly.
5. Run the same evidence arguments with `src.pipeline.challenger run --launch-approval <file>
   --output-root artifacts`. The content-derived directory is unique to those immutable inputs.
6. Training revalidates the dataset, graph arrays, manifest, monitor eligibility, gold reference,
   config, environment lock, code commit, seed, horizon, and embargo before spending compute.
7. Candidate and optional champion bundles are evaluated on the same frozen untouched temporal
   holdout. Split checks require disjoint indices, a full 30-calendar-day embargo, and label dates
   that do not overlap the next feature window.
8. Review `request.json`, `candidate_evaluation.json`, optional `champion_evaluation.json`, and
   `report.json`. The report always says `promotion_ready=false`, requires separate owner promotion
   approval, and records that no publication occurred.
9. Repeating a complete run returns the existing report. A partial run or changed request,
   evaluation, or bundle requires inspection rather than overwrite/retry.

Only the typed output from the implemented gold-to-tensor procedure may set
`gold_to_tensor_lineage_verified=true`. RT-4 validates its exact gold, array, dataset, and manifest
hashes. Legacy dense tensors may still support an owner-approved research run, but their bundles
remain unverified and `promote inspect` rejects them.

## Current manual baseline procedure

This procedure is for reproducing the baseline only; it is not a production promotion workflow.

1. Verify provider freshness, dataset build success, and the point-in-time cutoff.
2. Build a versioned graph dataset with `python -m src.pipeline.build_dataset`.
3. Train into a unique candidate directory; direct publication arguments are rejected.
4. Confirm MLflow metadata and all local bundle files/checksums.
5. Run offline evaluation and baselines on the frozen temporal splits.
6. Record the candidate run and evidence, but do not change the serving bundle or MLflow stage.
7. Obtain owner direction before any manual publication while Phase RT is incomplete.

## Target procedure after Phase RT

1. Process the idempotent EOD batch and all data-quality gates.
2. Update label-maturity and drift windows.
3. Write a retraining eligibility decision with its evidence.
4. Train the challenger against an immutable dataset snapshot.
5. Execute walk-forward, baseline, calibration, stability, simulation, segment, artifact, and API
   gates against the current champion.
6. Write the promotion report and await owner approval.
7. Move MLflow `rollback` and `champion` aliases and the serving pointer atomically.
8. Run smoke checks; restore the prior champion on failure.
9. Persist the deployment decision and continue EOD monitoring.
