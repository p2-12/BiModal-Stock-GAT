# Professional Data Stack and Source Options

Last researched: 2026-07-17

Owner scope update: D-012 through D-016 and D-018 are accepted. The first build is U.S. equities and
end-of-day data; global, intraday, and real-time tiers are deferred. The bakeoff is free-first, with
Tiingo next and Massive/Intrinio reserved for a later production tier. No vendor purchase is
authorized. D-017 remains open for news rights and provider tier.

Implementation update, 2026-07-17: the Python 3.12 uv core now includes Pydantic v2,
`pydantic-settings`, Pandera, Arrow/Parquet, DuckDB, HTTPX, Tenacity, and exchange calendars; Polars
is an optional benchmark extra. `src/data/canonical/` implements a network-free price slice with
content-addressed bronze objects, redacted request manifests, stable issuer/listing IDs, causal
effective/available/retrieved timestamps, explicit Arrow silver-bar schema, Pandera checks, DuckDB
availability-cutoff queries, and hash-bearing manifests.

RT-2 completion update, 2026-07-30: `marketreason.data.security_master` now selects cutoff-visible
record revisions, rejects ambiguous/overlapping mappings, preserves ticker reuse and symbol changes,
and expands inclusive listing validity into the expected XNYS session universe.
`marketreason.data.gold` materializes that universe with cutoff-visible raw EOD bars into
deterministic Parquet, completeness evidence, and a hash-bearing manifest.

Tensor-lineage update, 2026-07-31: `marketreason.data.graph_tensors` now derives deterministic,
pickle-free graph arrays from one exact gold observation Parquet. Stable listing IDs and explicit
feature/node/label masks preserve symbol changes, ticker reuse, IPO/delist validity, and missing
bars without imputation. A thin model-side CLI writes the PyTorch cache and a typed manifest that
binds gold, code, lock, schema, parameters, and output hashes. The dense fixed-node representation
is appropriate for the current acceptance slice; a full-market build will require measured
partitioning or sparse/dynamic-node work before claiming scale.

Provider-readiness update, 2026-07-30: D-024 adds secret-aware local settings and capability checks.
Live fixture refresh is explicitly opt-in, checks configuration before HTTP, and uses a shared
HTTPX/Tenacity timeout/retry/failure policy for Alpha Vantage price and SEC samples. A network-free
bakeoff harness scores checked-in Alpha Vantage/Stooq responses but makes no provider recommendation.
Live samples, terms review, a full provider bakeoff, corporate-action ingestion, and migration of all
retained legacy clients remain open. News access remains blocked by D-017.

## Purpose and decision boundary

This note evaluates the current repository's data packages and sources for a professional,
point-in-time financial research system. It recommends a testable direction; it does not approve a
vendor, subscription, cloud, or dependency. Those choices remain with the project owner in
`DECISIONS.md`.

Vendor capability statements below come from vendor documentation and must be validated against
sample data, a contract, redistribution rights, and the intended use before purchase.

## Current implementation

### Packages and persistence

- `pandas` and `numpy` perform ingestion, alignment, feature construction, and tensor preparation.
- Retained legacy clients use synchronous `requests`. Explicit live fixture refresh instead uses a
  shared HTTPX/Tenacity policy with bounded retries and typed failures; full legacy migration remains
  incomplete.
- Provider substitution and stale fallback are forbidden in the gated live path. Existing local
  caches remain explicit inputs rather than silently substituted live results.
- Price caches use pandas pickle; graph arrays use NPZ with object loading; graph datasets and model
  bundles use PyTorch serialization. A later dataset pipeline already writes some Parquet output.
- Hugging Face `datasets` supplies a historical stock-news dataset; Transformers supplies FinBERT.
- MLflow records experiments, but there is no data-asset lineage/orchestrator or frame-level schema
  enforcement.

### Sources

- Stooq is the default historical daily-price source.
- Alpha Vantage is the configured online daily-price and news/sentiment source.
- SEC EDGAR supplies submissions/filing metadata.
- GDELT supplies broad news search results.
- `oliverwang15/us_stock_news_with_price` on Hugging Face is an optional historical news source.

### Material risks to fix before model expansion

1. **Point-in-time leakage:** several price/feature paths use `ffill().bfill()`. Backfilling can place
   a later observation into an earlier timestamp. The common-date intersection can also silently
   change the investable universe and discard partial histories.
2. **Ticker is treated too much like identity:** reused tickers, share classes, delistings, exchange
   changes, mergers, and symbol changes need a dated security master and stable identifiers.
3. **Corporate actions and revisions lack a canonical policy:** raw versus adjusted prices,
   split/dividend factors, restated fundamentals, filing acceptance time, and vendor corrections
   must be stored explicitly rather than overwritten.
4. **Caches are not durable datasets:** pickle and object-bearing NPZ/PyTorch files are useful local
   artifacts, but they are weak canonical interchange formats for schema evolution, audit, and
   cross-language access.
5. **Network behavior is hand-built:** synchronous calls and local retry loops need shared timeout,
   rate-limit, idempotency, circuit-breaker, caching, and observability policies.
6. **Provenance is incomplete:** records need both `effective_at` and `available_at`, plus
   `retrieved_at`, provider, request parameters, raw-payload hash, schema version, correction/version,
   license class, and build/run identifier.
7. **News licensing and time semantics are unresolved:** a research dataset or free search endpoint
   is not automatically licensed for production storage, full-text display, redistribution, or
   training. Publication, provider-receipt, correction, and retrieval timestamps differ.

## Recommended data architecture

```text
Provider APIs / bulk files
          |
          v
Bronze: immutable raw response + request/receipt manifest
          |
     parse + validate
          v
Silver: canonical Arrow/Parquet tables with stable IDs and dual time
          |
  point-in-time joins + features
          v
Gold: versioned evidence/model snapshots + tensor materializations
          |
          +--> DuckDB: local analytics, tests, and reproducible queries
          +--> Postgres: mutable metadata, security master, runs, and app state
          +--> API/tools: Pydantic contracts and provenance references
```

- Keep raw vendor payloads immutable in local or S3-compatible object storage, partitioned by
  provider/domain/retrieval date. Corrections create new objects; they do not rewrite history.
- Make typed Parquet the canonical analytical interchange. Apache Arrow documents Parquet as a
  standardized columnar format and supports partitioned/cloud datasets; DuckDB can query Parquet
  directly with filter and projection pushdown.
- Use a small manifest for every build: source objects and hashes, schema/code version, parameters,
  time cutoff, security-universe version, output objects and hashes, validation results, and license
  classification.
- Store mutable operational metadata in Postgres, not inside analytical files. Avoid a time-series
  database until query volume demonstrates a need.
- Generate tensors from a named gold snapshot. NPZ can remain a disposable numerical cache, but not
  the only reproducible source. Do not use pickle as a data contract.

Sources: [Apache Arrow Parquet](https://arrow.apache.org/docs/python/parquet.html),
[DuckDB Parquet](https://duckdb.org/docs/stable/data/parquet/overview).

## Package recommendations

| Concern | Proposed package | How to use it here | Recommendation |
| --- | --- | --- | --- |
| Settings and boundary records | Pydantic v2 + `pydantic-settings` | API/config/tool/provider records, discriminated unions, secret-aware settings | Adopt in Phase 1 |
| Columnar memory/storage | `pyarrow` + Parquet | Canonical schemas, partitioned bronze/silver/gold tables, dataset interchange | Adopt in Phase 2 |
| Local analytical engine | DuckDB | Point-in-time SQL, validation queries, feature builds, UI exploration | Adopt in Phase 2 |
| DataFrame compatibility | pandas | Vendor SDK, sklearn/PyTorch, plotting, and small-table boundaries | Retain; do not rewrite blindly |
| Batch schema/data checks | Pandera | Frame types, ranges, uniqueness, nullability, cross-column rules | Adopt in Phase 2 |
| High-volume transforms | Polars lazy API | Optional parsing/joins when benchmarks show pandas/DuckDB is limiting | Benchmark; do not require initially |
| HTTP | HTTPX | Shared sync/async clients, connection pooling, explicit timeouts | Replace direct `requests` gradually |
| Retry/backoff | Tenacity | Bounded policies around retryable failures only; honor provider rate limits | Adopt with HTTP client layer |
| Market sessions | `exchange_calendars` | Exchange sessions/holidays instead of generic weekdays | Adopt for label and freshness logic |
| Object storage | `fsspec` plus the approved backend adapter | Same data paths locally and on S3-compatible storage | Add when remote storage is approved |
| Metadata database | SQLAlchemy + Alembic + Postgres driver | Security master, provider config, data builds, run and app metadata | Adopt when schema is approved |
| Asset orchestration | Dagster | Partitioned assets, dependencies, backfills, data checks, freshness, lineage | Owner decision; add after the first data slice |
| Online feature serving | Feast | Offline/online feature consistency and point-in-time historical retrieval | Defer until an online feature store is needed |

Why this split:

- Pydantic validates individual/domain boundary objects; Pandera validates tables; Arrow supplies the
  durable schema and memory interchange. One library should not be forced into all three jobs.
- DuckDB is the default transformation/query engine for this repository size. Polars is an optional
  accelerator, not a mandatory rewrite of working pandas code. Its lazy API can optimize a query and
  support streaming execution, but a benchmark should justify another abstraction.
- HTTPX supports both sync and async clients. Use one long-lived client per provider rather than
  creating a client in each loop; place retries and rate limiting in provider adapters.
- Dagster models persisted data as assets with dependencies, partitions, checks, freshness, and
  lineage. That is valuable once the first price/filing/news assets are stable; adopting it before
  schemas exist would add churn.
- Feast supports point-in-time historical feature retrieval, but is unnecessary if the app only
  queries versioned offline snapshots. Revisit it when online/offline parity or low-latency serving
  is an actual requirement.

Sources: [Pandera](https://pandera.readthedocs.io/en/stable/),
[Polars lazy API](https://docs.pola.rs/user-guide/lazy/using/),
[HTTPX async support](https://www.python-httpx.org/async/),
[exchange_calendars](https://github.com/gerrymanoim/exchange_calendars),
[Dagster assets](https://docs.dagster.io/guides/build/assets/), and
[Feast point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins).

## Required canonical records

At minimum, design these before migrating ingestion:

- `Instrument`: internal immutable ID, listing ID, issuer ID, ticker, exchange MIC, currency, share
  class, CIK, FIGI/ISIN/CUSIP where licensed, valid-from/to, provider IDs.
- `Bar`: instrument/listing ID, interval, event time, available/retrieved time, OHLCV, currency,
  raw/adjusted flag, adjustment version, provider and quality flags.
- `CorporateAction`: instrument/listing ID, event type, announcement/ex/effective/payment times,
  ratio/amount/currency, version/correction, provider.
- `FundamentalFact`: issuer/instrument ID, taxonomy/concept, period, units, filing/accession,
  accepted/available time, reported/restated version, provider.
- `FilingDocument`: CIK/accession/form, period, filed/accepted/available/retrieved times, primary URL,
  raw-object reference, section/chunk references.
- `NewsEvent`: provider story ID, linked instruments/issuers, published/updated/received/retrieved
  times, headline/body object reference, language, rights class, dedup cluster, correction status.
- `MacroObservation`: series, observation date, real-time/vintage interval, retrieved time and source.
- `DataManifest`: source hashes, schema/code/config versions, cutoff, universe, validations, outputs.

The tool/API layer should return Pydantic views of these records. Bulk transformations should operate
on Arrow/Parquet tables and enforce equivalent Pandera/Arrow schemas.

## Data-source options

### Public primary sources that should remain in every tier

| Domain | Source | Appropriate use | Constraints |
| --- | --- | --- | --- |
| Regulatory filings/XBRL | SEC EDGAR APIs and bulk archives | Authoritative U.S. submissions, company facts, filing documents | Must honor SEC fair-access policy; normalize CIK/accession and preserve acceptance/retrieval times |
| Macro and rates | FRED plus ALFRED real-time periods | Macro series and vintage-aware historical research | Use vintages/real-time periods to avoid revised-data leakage |
| Identifier enrichment | OpenFIGI | Map permitted third-party identifiers to FIGI | Not a complete point-in-time security master; rate/licensing rules apply |

SEC publishes submissions and XBRL company-facts APIs without an API key and makes bulk ZIP archives
available; this favors a local CIK/accession cache rather than repeated company-ticker lookups. FRED's
real-time period API and ALFRED allow research based on what was known at a historical time. OpenFIGI
is useful for enrichment, but stable internal/listing IDs and dated provider mappings are still
required.

Sources: [SEC EDGAR APIs](https://www.sec.gov/search-filings/edgar-application-programming-interfaces),
[SEC developer resources](https://www.sec.gov/about/developer-resources),
[FRED API](https://fred.stlouisfed.org/docs/api/fred/),
[FRED real-time periods](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html), and
[OpenFIGI API](https://www.openfigi.com/api/documentation).

### Commercial candidates

| Candidate | Strongest fit for this project | Important diligence |
| --- | --- | --- |
| Tiingo | Lower-cost integrated U.S. EOD, fundamentals, and news prototype; raw/adjusted series and a stable `permaTicker` are attractive for a first bakeoff | Validate delisted-universe completeness, corporate-action corrections, PIT availability timestamps, news rights, business-use terms, and exact endpoint entitlements |
| Massive (formerly Polygon.io) | Broad U.S. market/reference/corporate-action platform with REST, WebSocket, and bulk flat files; good path if the UI later needs richer intraday or real-time exploration | Flat files are documented as unadjusted; validate correction history, plan-specific recency, SIP/business licensing, fundamentals depth, and redistribution rights |
| Intrinio | Strong candidate for normalized fundamentals, filings, reference/security master, and explicit filing/update/calculability fields | Entitlements are modular; validate price/corporate-action package, PIT restatements, universe history, and total contracted cost |
| Databento | Institutional/tick path where point-in-time symbology, listing continuity, market events, and corporate actions are core research inputs | Likely excessive for the current daily-horizon slice; validate venue coverage, normalized versus raw schemas, licensing, storage/compute costs, and whether fundamentals/news still require separate vendors |
| EODHD | Budget/global coverage candidate worth sample testing | Treat coverage/quality statements as vendor claims; validate exchange licenses, delisted history, PIT fundamentals, corporate-action corrections, SLAs, and business terms before ranking it |

Relevant official documentation:

- Tiingo: [end-of-day](https://www.tiingo.com/documentation/end-of-day),
  [fundamentals](https://www.tiingo.com/documentation/fundamentals), and
  [news](https://www.tiingo.com/documentation/news).
- Massive: [stocks REST](https://massive.com/docs/rest/stocks),
  [stocks flat files](https://massive.com/docs/flat-files/stocks/overview), and
  [partner data](https://massive.com/docs/rest/partners/overview).
- Intrinio: [Python SDK](https://docs.intrinio.com/documentation/python),
  [security lookup](https://docs.intrinio.com/documentation/web_api/get_security_by_id_v2),
  [fundamental lookup](https://docs.intrinio.com/documentation/web_api/lookup_fundamental_v2), and
  [filings](https://docs.intrinio.com/documentation/web_api/get_all_filings_v2).
- Databento: [symbology](https://databento.com/docs/standards-and-conventions/symbology) and
  [corporate actions](https://databento.com/docs/venues-and-datasets/corporate-actions).
- EODHD: [API quick start](https://eodhd.com/financial-apis/quick-start-with-our-financial-data-apis).

### News-specific options

- Retain SEC filing documents and company press releases as primary evidence sources.
- Evaluate Tiingo news or Massive's news/partner feeds in the lower-cost integrated tier.
- Evaluate Benzinga directly when structured financial news, article updates, or stronger commercial
  terms are important. Its official API should be assessed for full-text rights, ticker/entity links,
  correction semantics, history, latency, display, and model-training permission.
- Keep GDELT as broad event discovery or a fallback signal, not the sole professional company-news
  record. Keep the Hugging Face dataset only after its source lineage, license, coverage, timestamp
  semantics, and immutable revision are recorded.

Source: [Benzinga News API](https://docs.benzinga.com/api-reference/news-api/overview).

## Proposed source portfolios

### Portfolio A — professional prototype (recommended first bakeoff)

- Tiingo for U.S. EOD/reference/fundamentals/news candidate data.
- SEC EDGAR as primary filings/XBRL evidence.
- FRED/ALFRED for vintage-aware macro inputs.
- OpenFIGI for identifier enrichment, not primary identity.
- Stooq/Alpha Vantage remain comparison/fallback fixtures during migration, not the gold source.

Why: this tests the canonical data model with fewer commercial integrations and lower operational
surface area. It is a recommendation to evaluate Tiingo, not an assertion that its data wins.

### Portfolio B — production-oriented U.S. research

- Massive for U.S. price/reference/corporate-action/bulk delivery.
- Intrinio for normalized PIT fundamentals, issuer/security reference, and filing metadata.
- SEC EDGAR for authoritative filing payloads and validation.
- Benzinga or an explicitly licensed Massive partner feed for news.
- FRED/ALFRED and OpenFIGI as above.

Why: separates market-event infrastructure from fundamentals/news quality. It costs more and creates
cross-vendor reconciliation work, but reduces dependence on one provider's strongest and weakest
domains.

### Portfolio C — institutional event/tick research

- Databento for market data, point-in-time symbology, and corporate actions.
- A contracted fundamentals/filings provider such as Intrinio plus SEC EDGAR.
- A separately licensed professional news feed.
- Object storage and orchestrated incremental assets from the start.

Why: appropriate only if intraday/event research, global/venue fidelity, or institutional audit needs
become requirements. It is not the recommended first build for the current daily 30-day horizon.

## Provider bakeoff: required before selection

Run the same adapter contract over a fixed test universe, ideally 50-100 securities containing:
active names, delistings, ticker reuse/changes, multiple share classes, IPOs, mergers, bankruptcies,
splits, special dividends, restatements, amended filings, and low-liquidity days.

Score each candidate on:

1. **Point-in-time correctness:** event, publication/acceptance, provider-availability, correction,
   and retrieval timestamps; no future universe or revised-value leakage.
2. **Identity/universe:** active and delisted coverage, stable listing/issuer IDs, CIK/FIGI/MIC,
   share class and valid-time mappings.
3. **Price/corporate actions:** raw and adjusted data, factor reproducibility, distributions, mergers,
   corrections, halts, timezone/session semantics, and comparison with a second source.
4. **Fundamentals/filings:** original versus restated facts, units/taxonomy, filing accession,
   accepted/available time, amendments, standardized-field lineage.
5. **News:** history, entity mapping, duplicates/updates/corrections, exact timestamps, body access,
   languages, retention/display/redistribution/training rights.
6. **Delivery/operations:** bulk and incremental APIs, pagination, deterministic backfills, rate limits,
   latency, outage history/SLA, support, correction notices, sandbox/sample availability.
7. **Commercial/legal:** personal versus business use, derived-data rights, model training, storage,
   display/redistribution, termination/export, exchange fees, and forecast growth in cost.
8. **Engineering fit:** Python SDK quality is secondary to documented schemas, stable identifiers,
   raw access, corrections, and contract terms.

Do not use vendor marketing coverage counts alone. Preserve raw bakeoff responses and write an
evidence-backed scorecard into this knowledge base before selecting a provider within D-012.

## Recommended implementation sequence

Implementation update, 2026-07-30: runtime OHLCV/feature backward fill is removed, label dates
resolve through XNYS with an exact-observation requirement, and a cutoff-aware session/listing grid
preserves explicit missing observations and contiguous completeness/label-maturity watermarks.
Point-in-time active-universe derivation and deterministic gold persistence are implemented with
network-free fixtures. The offline response-fixture scorecard and gated price/SEC sample command are
also implemented. No live scorecard has been run and no source has been selected.

1. Retain the implemented provider-agnostic Pydantic/Arrow/Pandera records, dual-time semantics,
   gold manifests, and mask-aware graph-tensor derivation as the acceptance contract.
2. Extend full-market listing history and size the tensor partition/sparse representation only when
   a provider bakeoff supplies scored identity/correction evidence and a measured universe.
3. Extend the shared HTTPX/Tenacity policy from the explicit Alpha Vantage/SEC fixture refresh into
   remaining price/filing clients. Keep news clients disabled while D-017 is open.
4. Implement one price candidate and SEC EDGAR end to end into bronze/silver/gold Parquet; query it
   through DuckDB and expose provenance in the web app.
5. Run bounded live price/SEC samples only after their configuration doctors pass, then complete the
   provider scorecard and terms review. Ask the owner to approve source portfolio, business-use
   budget, storage, and redistribution/training constraints.
6. Add fundamentals and news only after stable security identity and licensing fields exist.
7. Add Dagster after the vertical slice's schemas and partitions settle. Benchmark Polars only on
   a measured bottleneck. Revisit Feast only if online feature serving becomes necessary.

## Recommendation summary for the owner

- Approve the architecture independently of a vendor: Pydantic boundaries, Arrow/Parquet canonical
  datasets, Pandera validation, DuckDB local analytics, pandas compatibility, HTTPX/Tenacity clients,
  exchange-aware calendars, immutable raw payloads, and manifests.
- Approve a bakeoff rather than a provider purchase. Start with Tiingo versus a small Massive and/or
  Intrinio sample, while retaining SEC and FRED as primary public sources.
- Do not approve Polars, Dagster, Feast, a cloud object store, or Postgres merely as “professional”
  decoration. Add each at the lifecycle stage justified above.
- Make business-use budget, real-time/intraday need, geographic universe, news/model-training rights,
  and redistribution/display requirements explicit before selecting a source portfolio.
