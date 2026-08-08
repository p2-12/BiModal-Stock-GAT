# Configuration and Connection Runbook

Status: local-first configuration is implemented under D-024. Offline development and CI require no
API keys. The repository remains authoritative; `.env.local`, provider payloads, generated data,
model bundles, and local service state remain outside Git.

## Local configuration contract

1. Run `uv run python -m src.pipeline.config_doctor --capability offline`. This must pass with an
   empty environment.
2. Do not create `.env.local` merely to satisfy optional checks. When a capability is actually
   needed, copy the relevant commented names from `.env.example` into `.env.local`.
3. Process environment variables override `.env.local`. Secrets are represented as `SecretStr` and
   readiness output reports only configured/missing status.
4. Every live provider command requires `--live` after its capability doctor passes. Missing
   configuration fails before an HTTP client or request is created.
5. Never add keys to YAML, source code, Docker images, manifests, logs, fixtures, or approval files.
   Rotate any value that is accidentally exposed.

## Current configuration checkpoint

No configuration is required for RT-3, RT-4 composition, RT-5 gate/alias/rollback fixtures, offline
fixture scoring, tests, package builds, or local SQLite MLflow. Real RT-5 evidence needs local
gold/graph/challenger artifacts and owner approval files, not provider credentials. The first
external checkpoint remains a live free-price/SEC sample.

When that sample is deliberately scheduled:

```bash
cp .env.example .env.local
```

Edit `.env.local`:

```dotenv
ALPHA_VANTAGE_API_KEY=<secret free-tier key>
SEC_USER_AGENT=Your Name your.email@example.com
# Add STOOQ_API_KEY only if Stooq explicitly requests it.
```

Validate without displaying the values:

```bash
uv run python -m src.pipeline.config_doctor --capability alpha-vantage-prices
uv run python -m src.pipeline.config_doctor --capability sec-edgar
uv run python -m src.pipeline.config_doctor --capability provider-bakeoff
```

Then run a bounded price/SEC-only smoke:

```bash
uv run python -m src.pipeline.fetch_provider_fixtures \
  --tickers AAPL,MSFT,NVDA \
  --as-of 2026-05-28 \
  --include-alpha-prices \
  --include-sec \
  --live \
  --output-dir artifacts/provider_cache
```

This command cannot fetch news. Its output informs the D-012 scorecard; it does not select or
purchase a provider. Run the network-free scorecard independently:

```bash
uv run python -m src.pipeline.provider_bakeoff \
  --fixtures tests/fixtures/providers \
  --output artifacts/provider_bakeoff/latest.json
```

### First live checkpoint details

| Service | Purpose | Variable | Secret? | Placement and validation | Cost/rights and deferral |
| --- | --- | --- | --- | --- | --- |
| Alpha Vantage | Small U.S. EOD price sample | `ALPHA_VANTAGE_API_KEY` | Yes | Ignored `.env.local`; run the `alpha-vantage-prices` doctor | Free-tier limits and terms still apply. Defer it and continue all fixture, RT-3, and RT-4 work offline. |
| Stooq | Anonymous comparison price sample; key only if demanded | `STOOQ_API_KEY` | Yes, if issued | Ignored `.env.local`; run the `stooq-prices` doctor | Do not infer business-use or redistribution rights from anonymous access. Deferral does not block Alpha/fixture scoring. |
| SEC EDGAR | Identify this client for a bounded filing sample | `SEC_USER_AGENT="Name email@example.com"` | No; it is contact identity | Ignored `.env.local` or process environment; run the `sec-edgar` doctor | Follow SEC fair-access guidance. Deferral blocks only the live SEC slice. |

Never purchase or upgrade a provider tier as part of the smoke. If the free sample cannot establish
the required point-in-time, identity, correction, adjustment, terms, and operational evidence,
record that gap in the scorecard and continue offline until the owner decides the next evaluation.

## Capability schedule

| Capability | Required configuration | When it becomes necessary |
| --- | --- | --- |
| `offline` | None | Development, tests, fixtures, RT-3/RT-4 composition, and CI |
| `local-app` | Generated graph, bundle pointer when strict serving is enabled, and optional gold/monitor manifests | Before using prediction/monitoring endpoints rather than `/health` |
| `alpha-vantage-prices` | `ALPHA_VANTAGE_API_KEY` | Immediately before the first explicit Alpha Vantage price smoke |
| `stooq-prices` | None initially; `STOOQ_API_KEY` only when Stooq requests it | Before an explicit network-backed dataset build |
| `sec-edgar` | `SEC_USER_AGENT="Name email@example.com"` | Immediately before the first SEC request |
| `provider-bakeoff` | Alpha Vantage key and SEC identity; Stooq key optional | After the offline harness passes and before the live sample |
| `obsidian` | `MARKETREASON_OBSIDIAN_VAULT` | Only if the optional mirror is wanted |
| `docker-metadata` | `POSTGRES_USER`, a non-default `POSTGRES_PASSWORD`, and `POSTGRES_DB` | Only before enabling `docker compose --profile metadata` |

For the Docker metadata checkpoint, `POSTGRES_PASSWORD` is secret; `POSTGRES_USER` and
`POSTGRES_DB` are identifiers. Put all three in ignored `.env.local`, run
`uv run python -m src.pipeline.config_doctor --capability docker-metadata`, and only then enable the
profile with `docker compose --env-file .env.local --profile metadata up --build`. Alternatively,
export the variables in the process environment and omit `--env-file`. There is normally no external
service charge for local Postgres, but these development credentials do not authorize shared or
internet-facing deployment. Deferring the profile leaves local SQLite MLflow authoritative.

`MARKETREASON_OBSIDIAN_VAULT` is a local path rather than a secret. Put it in `.env.local` only if
the optional mirror is wanted and validate it with the `obsidian` doctor. Deferral never blocks the
build.

## Later gates

- `TIINGO_API_TOKEN` is a secret requested only after the free-source scorecard and terms review.
  The commented name is reserved in `.env.example`, but no current capability or command consumes
  it. Add its doctor only when a Tiingo evaluation is owner-authorized; no plan is purchased
  automatically.
- Massive, Intrinio, paid Postgres, remote object storage, and shared deployment require explicit
  budget, entitlement, storage, authentication, and licensing approval.
- D-017 must be accepted for the intended use before any live/downloadable news source is enabled.
  Supplying a price-provider key cannot bypass this gate.
- An API-reference model key is requested only after D-005 resolves hardware, latency, privacy, and
  spend and the provider/runtime is selected.
- Remote MLflow or OpenTelemetry requires a separate deployment decision covering endpoint
  authentication, TLS, network exposure, and secret storage. Local SQLite remains the default.

Exact variable names for an unselected paid/news/model/storage provider are deliberately not
invented. The owner decision that selects such a service must add its typed settings, `.env.example`
names, doctor capability, rights/cost notes, and pre-network tests before any connection is enabled.

At each future gate, report the purpose, exact variable names, whether each is secret, where it is
stored, the doctor command, cost/rights implications, and which offline work can continue.
