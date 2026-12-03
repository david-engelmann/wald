# wald documentation

| Page | Read it for |
| :--- | :--- |
| [e-processes.md](./e-processes.md) | One-sample and two-sample tests, sides, strategies, confidence sequences, SLA mode, and snapshots |
| [detectors-and-ebh.md](./detectors-and-ebh.md) | The resetting and Shiryaev-Roberts drift detectors, and e-BH multiple testing |
| [merging-and-lazy.md](./merging-and-lazy.md) | Merging e-values across auditors, and `LazyEProcess`, which defers confidence sequence work until it is read |
| [math.md](./math.md) | The mathematical specification of the wealth process, the bets, and the confidence sequence |
| [python-and-benchmark.md](./python-and-benchmark.md) | Building the Python extension, reproducing the README benchmark, and regenerating the terminal demo image |

The API reference is the rustdoc for the `wald` crate. Build it locally with `cargo doc -p wald --no-deps --open`.

Runnable examples live in [crates/wald/examples](../crates/wald/examples) for Rust and [examples](../examples) for Python.
