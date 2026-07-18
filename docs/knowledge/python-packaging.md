# Python Packaging and Import Migration

Last researched: 2026-07-17
Status: D-023 recommendation awaiting owner decision

## Current repository state

The distribution is named `marketreason`, and the first canonical code lives at
`src/marketreason/`. The project still sets `[tool.uv] package = false`, so uv installs dependencies
but not the project itself. Runtime code therefore imports `src.marketreason.*`, while the legacy
`src.retraining.*` paths re-export identical objects.

This is an intentional transition state. The target is an editable/installable src-layout package
whose public import is `marketreason.*`; the legacy `src.*` application remains available while
capabilities migrate and tests prove compatibility.

The migrated monitor still consumes `src.data.graph_dataset`, `src.data.graph_utils`, and
`src.data.price_features`. A wheel containing only `marketreason` would therefore not yet be
standalone. Build-backend approval can enable the packaging configuration and dependency-light
contract imports, but clean wheel installation remains an explicit migration gate.

## Source-backed findings

- uv uses the presence of a `[build-system]` table to decide whether to build and install the
  project into its environment. Source: [uv project configuration](https://docs.astral.sh/uv/concepts/projects/config/).
- `uv_build` expects one pure-Python module at `src/<normalized-project-name>/` by default, matching
  `src/marketreason/`. It validates the structure and intentionally does not support compiled
  extension modules. Source: [uv build backend](https://docs.astral.sh/uv/concepts/build-backend/).
- Setuptools supports src-layout discovery and explicit include patterns. It is the broadest legacy
  option, but requires careful discovery configuration here so the transitional `src` package is
  not accidentally shipped. Source: [Setuptools package discovery](https://setuptools.pypa.io/en/stable/userguide/package_discovery.html).
- Hatchling can explicitly package `src/marketreason` and provides custom build hooks when more
  flexible build behavior is needed. Source: [Hatch build configuration](https://hatch.pypa.io/1.10/config/build/).

## Project recommendation

Select `uv_build` for the first installable MarketReason package. This is a project recommendation,
not an accepted decision. The current package is pure Python, uv is already authoritative, and the
backend's single-module validation is useful during migration because it prevents legacy packages
from entering the wheel by accident.

After approval:

1. Add a bounded `uv_build` requirement and backend to `pyproject.toml`.
2. Remove `[tool.uv] package = false` and refresh the lock/environment.
3. Change dependency-clean canonical imports from `src.marketreason.*` to `marketreason.*`; retain
   legacy shims.
4. Migrate or invert remaining `src.*` dependency edges before declaring the wheel standalone.
5. Add editable-import, wheel-content, clean-install, and CLI/API smoke checks.
6. Revisit Hatchling or a native-extension backend only if custom build hooks or compiled project
   modules become necessary.
