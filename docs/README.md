# wald documentation

Plain-English overview and quickstart live in [../README.md](../README.md).

## Install

```sh
pip install wald-ai   # Python 3.9+ (imports as `import wald`)
cargo add wald      # Rust
```

| Page | Read it for |
| :--- | :--- |
| [design.md](./design.md) | The problem wald solves, why it matters, the mechanism, and its measured results with the commands that reproduce them |
| [e-processes.md](./e-processes.md) | One-sample and two-sample tests, sides, strategies, confidence sequences, SLA mode, and snapshots |
| [detectors-and-ebh.md](./detectors-and-ebh.md) | The resetting and Shiryaev-Roberts drift detectors, and e-BH multiple testing |
| [merging-and-lazy.md](./merging-and-lazy.md) | Merging e-values across auditors, and `LazyEProcess`, which defers confidence sequence work until it is read |
| [math.md](./math.md) | The mathematical specification of the wealth process, the bets, and the confidence sequence |
| [python-and-benchmark.md](./python-and-benchmark.md) | Building the Python extension, reproducing the README benchmark, and regenerating the demo images |

The API reference is the rustdoc for the `wald` crate. Build it locally with `cargo doc -p wald --no-deps --open`.

Runnable examples live in [crates/wald/examples](../crates/wald/examples) for Rust and [examples](../examples) for Python. [examples/README.md](../examples/README.md) lists each one with the command to run it and its output.
