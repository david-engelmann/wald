# Contributing to `ville`

Contributions are welcome! `ville` enforces strict $\mathcal{F}_{t-1}$ predictability, log-sum-exp numerical stability, and `#![forbid(unsafe_code)]`.

## Local Verification Gates

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
./.venv/bin/maturin develop --manifest-path crates/ville-py/Cargo.toml
./.venv/bin/pytest tests/
./.venv/bin/python benchmarks/bench_early_stopping.py
```

## Engineering Rules

1. Every betting fraction $\lambda_t$ must be strictly $\mathcal{F}_{t-1}$-measurable and bounded in $[0, 0.75 / \mu_0]$.
2. Never introduce normal/CLT approximations into confidence sequences or stopping thresholds.
3. Keep `crates/ville` free of `pyo3`, network, and async dependencies.
