# Changelog

All notable changes to `wald` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.1] - 2026-12-10

### Fixed
- Updated the `wald` CLI example JSON output in `README.md` (`n=5` on 20 consecutive failures) and clarified the fixed-horizon `N = 200` comparison wording.
- Formatted Python `wald.cli` JSON output compactly (`separators=(",", ":")`) so Python and Rust CLI outputs match character-for-character.
- Replaced a historical en dash in `crates/wald/tests/phase1_oracles.rs`.

## [0.5.0] - 2026-12-10

### Added
- Added `wald::cli` module (`CliConfig`, `CliReport`, `CliTest`, `CliVerdict`, `evaluate_history`, `parse_jsonl_observations`) and `wald` CLI binary reading JSONL pass/fail histories (`{"pass": bool}`, `{"failed": bool}`, numeric scores) and printing JSON verdicts (`regressed`, `healthy`, `undecided`) with documented exit codes (`0` healthy, `2` regressed, `3` undecided, `1` error).
- Added matching `wald` `console_scripts` CLI wrapper in `wald-ai` (`wald.cli:main`).
- Added `crates/wald/tests/cli_acceptance.rs` verifying `<= 5%` boundary Type-I error at `p0=0.15`, `<=` sample count vs reject-only SPRT on the 41-model sweep via valid reverse-eprocess futility stopping, CLI subprocess exit codes, and `README.md` Rust doctest coverage in CI.

## [0.4.4] - 2026-12-09

### Fixed
- Removed the redundant `package.homepage` key from `crates/wald/Cargo.toml` to eliminate the Cargo manifest warning.
- Tightened margin spacing on the Naive Peeking Z-Test callout in `assets/money-shot.svg`.

### Documentation
- Added `pip install wald-ai` install guidance and fixed the provenance link in `docs/python-and-benchmark.md`.

## [0.4.3] - 2026-12-09

### Documentation
- Added one-line `pip install wald-ai` and `cargo add wald` install commands to the top of the `README.md` quickstart, `docs/README.md`, and `docs.rs` crate docs.

## [0.4.2] - 2026-12-08

### Fixed
- Switched relative `README.md` asset and documentation links to canonical GitHub URLs so images and links render on `crates.io` and PyPI.

### Changed
- Added `homepage` metadata to `crates/wald/Cargo.toml` and updated `Cargo.lock` (`serde` / `serde_core` `1.0.230` and `serde_json` `1.0.157`).

## [0.4.1] - 2026-12-08

### Changed
- Publish the Python bindings to PyPI under distribution name `wald-ai` (still imported in Python as `import wald`), matching Rust crate `wald` on `crates.io`.
- Enable GitHub Actions OIDC Trusted Publishing for both `crates.io` and PyPI in `.github/workflows/release.yml`.
- Launch-readiness packaging & polish: `crates/wald/LICENSE` for clean `.crate` archives, Python package `__version__`, live CI badge in `README.md`, automated GitHub Release artifact upload in `release.yml`, `__repr__` across stateful Python classes.
- Upgraded `wald-py` Python bindings from `pyo3 0.24` to `pyo3 0.30.1` (`abi3-py39`), added `docs/` API reference and index, and refreshed `assets/demo.svg` via `docs/demo/capture.py`.
- Renamed from a former project name to `wald` (David's ruling, 2026-11-28): the old
  PyPI name was taken by an unrelated package. Full rename of the repo,
  crates (`wald`, `wald-py`), Python package and module (`wald._wald`),
  and the public error type (now `WaldError`).
  Ville's inequality and other scientific literature terms are
  unchanged. Binary snapshot magic bytes are unchanged, so
  `from_bytes` snapshots remain compatible.

### Fixed
- Bounded `EProcess::from_bytes` and `LazyEProcess::from_bytes` grid/pending vector pre-allocations by remaining wire bytes with a corrupt-header regression test.

### Added
- Phase 1 correctness hardening (brief §5, gates G1-G4):
  `crates/wald/tests/phase1_oracles.rs` (9 tests) checks anytime
  Type-I error control across 2,000 seeds x 3 strategies x 3
  sides under the null (Ville bound alpha + 4 Monte Carlo standard
  errors), confidence-sequence coverage of the true Bernoulli
  parameter at p in {0.2, 0.5, 0.8}, exact `cs_grid_size`
  invariance of the wealth path (grid 0/2/17/200), e-BH discoveries
  against the defining step-up condition with monotonicity in the
  e-values and in alpha, wealth accounting (log_wealth = ln
  e_value) with batch/sequential and snapshot/continue
  equivalence, two-sample identity vs shift behaviour, and a
  10,000-mutation `from_bytes` fuzz that must never panic. Test
  counts: **14 Rust** (5 unit + 9 integration), **16 Python**.

## [0.4.0] - 2026-11-30

### Added
- `merge_e_values(e_values, rule)` with the new `MergeRule` enum
  (`"average"` / `"product"`). The arithmetic average is a valid
  e-value under arbitrary dependence between the inputs (Vovk and
  Wang) and is computed overflow-safely, so inputs whose sum would
  overflow f64 still return their representable mean instead of
  NaN; the product is valid under independence and is computed in
  log space, returning `f64::INFINITY` when the true product exceeds
  the f64 range. Empty input is the new `WaldError::EmptyEValues`;
  negative or non-finite entries reuse `InvalidEValue` with the
  offending index; an unknown rule string is the new
  `InvalidMergeRule`.
- `LazyEProcess`: the `EProcess` auditor with on-demand confidence
  sequence evaluation. Updates advance only the null e-process in
  O(1) and buffer observations; `status()` and `ci()` fold the
  buffer into the interior grid through the identical update the
  eager process runs per observation, so the reported interval is
  bit-identical to the eager interval for the same stream.
  `pending_observations` exposes the buffered count. Snapshots
  (new magic `VLL2`) persist the unfolded buffer, and restore
  validates the pending count and every buffered value's range.
- Oracles (`crates/wald/tests/phase2_merge_lazy.rs`, 10 tests):
  exact merge values and error indexing; average-merge validity
  under strong dependence (four processes over one shared stream,
  Ville bound with a 4-standard-error Monte Carlo margin);
  product-merge validity under independence; an exact
  counterexample proving the product is not an e-value under
  dependence (a fair-coin e-value copied and self-merged has
  product expectation exactly 1.25); lazy/eager status equality
  asserted field by field across strategies, sides, and grid sizes
  with interleaved folds; snapshot round-trip mid-buffer with a
  2,000-mutation no-panic sweep; validation and grid-0 behaviour;
  overflow-safe averaging at the f64 edge; a 10,000-mutation sweep
  that also exercises every restored snapshot; and serde-restore
  invariant enforcement. Test counts: **24 Rust** (5 unit + 19
  integration, plus 1 doc test), **19 Python**.
- Restore hardening (all snapshot types): binary restore now
  range-checks every betting process's candidate mean, and serde
  restore for `EProcess` and `LazyEProcess` runs through validating
  conversions that enforce the binary path's invariants plus the
  lazy split's joint ones (the inner process carries no grid, the
  buffer never exceeds the observations consumed). Previously a
  crafted restore could panic on first use or report an interval
  outside [0, 1].
- Benchmark: `bench_early_stopping.py` gains a lazy leg (20,000
  observations, grid 500) reporting eager update time, lazy update
  time, and the one-time fold time, asserting identical intervals.
  The headline result reproduces exactly (74,608 samples, 63.61%
  reduction vs Fixed N = 200).

## [0.3.0] - 2026-11-28

### Added
- Zero-allocation $O(1)$ pure sequential hypothesis-testing mode (`cs_grid_size=0` on `EProcess` and `TwoSampleEProcess`), bypassing confidence-sequence grid allocation and maintenance when callers only require anytime-valid `e_value` / `rejected` SLA monitoring (`~8 ns/update`).

## [0.2.0] - 2026-11-27

### Added
- Monotonically shrinking intersection confidence sequences ($C_t^{\cap}$) with dead-grid pruning and `update_until_reject` early-halt batching (`~20x-100x` speedup on sequential sweeps).
- Paired two-sample sequential A/B test supermartingale (`TwoSampleEProcess`) over bounded outcomes.
- Stationary average-run-length optimal `ShiryaevRobertsDetector` alongside CUSUM `ResettingEProcess`.
- Wang & Ramdas (2022) `ebh_discoveries` False Discovery Rate control under arbitrary dependence.
- Neumaier compensated log-wealth accumulation, GIL release (`py.allow_threads`), and deterministic binary snapshots (`to_bytes` / `from_bytes` + `pickle` support).

## [0.1.0] - 2026-11-27

### Added
- Pure-Rust `wald` crate (`#![forbid(unsafe_code)]`) implementing nonnegative betting test supermartingales (`EProcess`) across `"greater"`, `"less"`, and `"two_sided"` hypotheses.
- Three strictly $\mathcal{F}_{t-1}$-predictable betting engines: Online Newton Step (`"ons"`), empirical Bernstein plug-in Kelly (`"kelly"`), and 20-grid log-sum-exp mixture (`"mixture"`).
- Nonparametric anytime-valid confidence sequences (`ci_low`, `ci_high`) inverted directly from parallel two-sided betting martingales without Gaussian approximations.
- CUSUM-style sequential resetting e-detector (`ResettingEProcess`) for mid-stream regime-shift monitoring.
- `PyO3` (`abi3-py39`) Python bindings with complete PEP 484 `.pyi` stubs and `py.typed`.
