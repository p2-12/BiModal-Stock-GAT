# Python Packaging and Import Migration

Last researched: 2026-07-17
Status: D-023 accepted and implemented on 2026-07-30

Implementation update, 2026-07-30: the owner approved `uv_build>=0.11.26,<0.12`. The project now
installs editably as `marketreason`, builds a wheel and sdist containing only the intended package,
and imports every shipped submodule from a clean wheel environment outside the repository.
Packaged modules no longer import transitional `src.*` code; legacy application paths re-export
canonical contract, storage, and monitoring objects where compatibility is required.

## Current repository state

The distribution is named `marketreason`, with canonical code under `src/marketreason/` and
top-level `marketreason.*` imports. `uv sync` installs it editably. The legacy `src.*` application
remains available while capabilities migrate, but package modules use package-owned protocols,
feature names, and NumPy graph monitoring rather than importing legacy code.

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

## Implemented project decision

D-023 selects `uv_build` for the pure-Python package. `pyproject.toml`, `uv.lock`, editable imports,
wheel/sdist contents, legacy object-identity shims, and clean-wheel imports provide implementation
evidence. Revisit Hatchling or a native-extension backend only if custom build hooks, compiled
extensions, or a package layout unsupported by `uv_build` become necessary.
