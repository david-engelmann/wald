# Changelog

All notable changes to `ville` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-11-27

### Added
- Pure-Rust `ville` crate (`#![forbid(unsafe_code)]`) implementing nonnegative betting test supermartingales (`EProcess`) across `"greater"`, `"less"`, and `"two_sided"` hypotheses.
- Three strictly $\mathcal{F}_{t-1}$-predictable betting engines: Online Newton Step (`"ons"`), empirical Bernstein plug-in Kelly (`"kelly"`), and 20-grid log-sum-exp mixture (`"mixture"`).
- Nonparametric anytime-valid confidence sequences (`ci_low`, `ci_high`) inverted directly from parallel two-sided betting martingales without Gaussian approximations.
- CUSUM-style sequential resetting e-detector (`ResettingEProcess`) for mid-stream regime-shift monitoring.
- `PyO3` (`abi3-py39`) Python bindings with complete PEP 484 `.pyi` stubs and `py.typed`.
