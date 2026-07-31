---
name: provider-adapter
description: Build or revise reliable, typed MarketReason market-data, filing, macro, or news-provider adapters. Use when adding provider HTTP access, parsing provider payloads, caching responses, normalizing source data, or changing provider failure and provenance behavior.
---

# Provider Adapter

Keep vendor protocols behind adapters and preserve point-in-time evidence. A provider response is never a domain contract.

## Establish constraints

1. Read `AGENTS.md`, `DECISIONS.md`, and `docs/knowledge/professional-data-stack.md` before selecting or changing a provider.
2. Treat D-012 as a bakeoff direction, not permission to select a source silently. Ask for an owner decision when cost, licensing, data rights, scope, or a new dependency would materially change.
3. Treat D-017 as a release gate. Do not retain, display, redistribute, or train on news text unless its rights are explicitly approved.
4. Record `Decision impact` before implementation. Cite the governing decision IDs and add a new
   proposal before changing provider tier, rights, cost, dependency stack, or data scope.

## Implement the boundary

- Define Pydantic input, output, and typed failure contracts. Keep provider SDK and HTTP response shapes inside the adapter.
- Use shared HTTPX/Tenacity-style policies: explicit timeout, bounded retries only for safe transient failures, rate-limit handling, cache/freshness policy, and a clear failure result. Do not silently substitute a different provider or stale data.
- Record provider, request parameters with secrets redacted, response/raw-payload hash, schema version, correction/version metadata, and cache freshness.
- Preserve `effective_at`, `available_at`, and `retrieved_at`; use stable internal issuer/listing IDs plus dated provider mappings rather than ticker as identity.
- Write immutable raw payloads and explicit bronze/silver/gold manifests. Keep raw and adjusted-price policy explicit.

## Test and report

- Add offline fixtures and contract tests for success, empty data, pagination, malformed payload, rate limit, timeout/retry exhaustion, correction/revision, and cache freshness where applicable.
- Test that credentials and provider payloads outside approved fixtures never enter source control or logs.
- Verify availability-cutoff queries and identity mappings cannot expose data that was unavailable at the declared as-of time.
- Run the quality gate and report provider behavior, provenance fields, cache policy, known limits,
  governing decision IDs, evidence paths, and unresolved owner decisions.
