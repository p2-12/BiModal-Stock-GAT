---
name: point-in-time-evaluation
description: Design, implement, or review leakage-safe MarketReason market-data datasets and evaluations. Use when changing labels, features, universes, data cutoffs, splits, backtests, monitoring windows, benchmark comparisons, or model metrics.
---

# Point-in-Time Evaluation

Make each result reproducible from information available at its declared cutoff. Treat a passing model metric as invalid if its dataset, universe, or label construction leaks future knowledge.

## Define the causal frame

1. Read `AGENTS.md`, `docs/knowledge/retraining-loop.md`, and `docs/knowledge/professional-data-stack.md`; inspect the relevant dataset and evaluation contracts.
2. Record `Decision impact` and cite the scope, data, label, and release decisions that govern the
   evaluation. Propose a new decision before changing an owner-controlled boundary.
3. Record the universe, listing-validity rule, prediction/snapshot time, availability cutoff, target horizon, exchange calendar, feature schema, source manifests, and code/environment versions.
4. Use `available_at` as the inclusion boundary; `effective_at` alone is insufficient for revised facts, filings, or vendor corrections.

## Build and evaluate causally

- Resolve 30-calendar-day labels through the first XNYS session on or after the target date. Require that exact provider observation; do not substitute a later close.
- Never backfill market or feature values from the future. Preserve explicit missingness and expected session/listing observations.
- Derive the universe from dated active/delisted security-master mappings. Do not use today’s survivors or ticker-only identity for historical claims.
- Use chronological walk-forward folds with a purge/embargo at least as long as the outcome horizon. Preserve an untouched final temporal holdout and compare champion and challenger on identical slices.
- Treat overlapping 30-day outcomes as dependent; use matured horizon blocks and elapsed time, not row count alone, when judging confidence or retraining eligibility.
- Compare against simple baselines and report calibration, coverage, stability, relevant segments, costs, drawdown, and benchmark-relative research utility where supported. Do not present output as financial advice.

## Prove the boundary

- Add fixture tests for holidays, missing exact label sessions, leading gaps, duplicate observations, revised values, availability cutoffs, delistings, ticker reuse, and split/embargo boundaries as applicable.
- Persist data, split, code, environment, seed, and source-manifest identifiers beside evaluation results.
- Report exclusions, missingness, unavailable labels, every remaining leakage risk, governing
  decision IDs, and reproducible evidence paths. Run the quality gate before relying on a new result.
