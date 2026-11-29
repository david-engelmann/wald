# Changelog

All notable changes to `wald` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed
- Renamed from `ville` to `wald` (David's ruling, 2026-11-28): the old
  PyPI name was taken by an unrelated package. Full rename of the repo,
  crates (`wald`, `wald-py`), Python package and module (`wald._wald`),
  and the public error type (`VilleError` is now `WaldError`).
  Ville's inequality and other scientific literature terms are
  unchanged. Binary snapshot magic bytes are unchanged, so
  `from_bytes` snapshots remain compatible.

## [0.3.0] - 2026-11-28

### Added
- Zero-allocation $O(1)$ pure sequential hypothesis-testing mode (`cs_grid_size=0` on `EProcess` and `TwoSampleEProcess`), bypassing confidence-sequence grid allocation and maintenance when callers only require anytime-valid `e_value` / `rejected` SLA monitoring (`~8 ns/update`).

## [0.2.0] - 2026-11-27

### Added
- Monotonically shrinking intersection confidence sequences ($C_t^{\cap}$) with dead-grid pruning and `update_until_reject` early-halt batching (`~20x–100x` speedup on sequential sweeps).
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
