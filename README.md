<div align="center">

![wald, anytime-valid e-processes and sequential auditing](./assets/banner.jpg)

# wald

wald turns a stream of bounded eval scores into a betting e-process that you can check after every observation, rejecting the null hypothesis when the e-value reaches 1/alpha, with a false-alarm rate that stays at or below alpha no matter when you stop.

[![CI](https://github.com/david-engelmann/wald/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/wald/actions/workflows/ci.yml)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-10B981?style=flat-square&logo=rust)](./crates/wald/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-06B6D4?style=flat-square)](./LICENSE)

</div>

---

## 30-second run

From a clone, with a Rust toolchain installed:

```bash
cargo run -p wald --example quickstart
```

Output:

```text
t= 1 x=1.0 -> e_value=  1.000 CI=[0.005, 1.000] rejected=false
t= 2 x=0.0 -> e_value=  0.836 CI=[0.005, 0.995] rejected=false
t= 3 x=1.0 -> e_value=  1.452 CI=[0.005, 0.995] rejected=false
t= 4 x=1.0 -> e_value=  3.196 CI=[0.005, 0.995] rejected=false
t= 5 x=0.0 -> e_value=  2.327 CI=[0.005, 0.995] rejected=false
t= 6 x=1.0 -> e_value=  5.498 CI=[0.005, 0.995] rejected=false
t= 7 x=1.0 -> e_value= 14.601 CI=[0.040, 0.995] rejected=false
t= 8 x=0.0 -> e_value=  9.691 CI=[0.040, 0.995] rejected=false
t= 9 x=1.0 -> e_value= 26.484 CI=[0.125, 0.995] rejected=true
t=10 x=1.0 -> e_value= 78.430 CI=[0.190, 0.995] rejected=true
t=11 x=1.0 -> e_value=248.299 CI=[0.245, 0.995] rejected=true
t=12 x=1.0 -> e_value=832.306 CI=[0.290, 0.995] rejected=true
detector n=1 wealth=1.000 alarm=false
detector n=2 wealth=1.000 alarm=false
detector n=3 wealth=1.000 alarm=false
detector n=4 wealth=1.931 alarm=false
detector n=5 wealth=4.564 alarm=false
detector n=6 wealth=12.302 alarm=false
detector n=7 wealth=36.571 alarm=true
```

The first twelve lines audit a stream of rollout failures (1.0 is a failure) against the null hypothesis that the failure rate is at most 0.15, at alpha 0.05. The e-value is the wealth of a bettor who wins when failures run above 0.15. It first reaches 1/alpha = 20 at t = 9, so the test rejects there, and the 95 percent confidence sequence for the failure rate has narrowed to [0.125, 0.995]. Checking after every observation is allowed and does not inflate the false-alarm rate. The last seven lines run a resetting drift detector on a separate stream. Its statistic stays at 1 through the first failure, climbs from the fourth observation, and raises an alarm at the seventh, when it passes the threshold of 20.

![wald quickstart, captured from a real run](./assets/quickstart-demo.svg)

A paired A/B test and e-BH multiple testing:

```bash
cargo run -p wald --example ab_and_ebh
```

```text
pairs= 5 e_value=   2.489 lift CI=[-0.990, 0.990] rejected=false
pairs=10 e_value=  13.341 lift CI=[-0.140, 0.990] rejected=false
pairs=15 e_value=  71.501 lift CI=[0.060, 0.990] rejected=true
e-BH discoveries at alpha 0.05: [0, 2, 4]
```

![wald early-stopping benchmark summary](./assets/money-shot.svg)

![wald benchmark, captured from a real run](./assets/demo.svg)

---

## Scope

| Surface | What it does | Entry point |
| :--- | :--- | :--- |
| One-sample e-process | Tests a bounded mean against `mu_0`, greater, less, or two-sided, and tracks an anytime-valid confidence sequence | `EProcess` |
| Betting strategies | Online Newton Step, plug-in Kelly, or a 20-bet mixture, all predictable | `Strategy` |
| Two-sample A/B | Tests the mean paired lift `E[B - A]` against a margin, with a confidence sequence on the lift | `TwoSampleEProcess` |
| Drift detectors | Resetting CUSUM-style e-detector and Shiryaev-Roberts detector with an alarm threshold | `ResettingEProcess`, `ShiryaevRobertsDetector` |
| Lazy confidence sequence | Same auditor as `EProcess` with O(1) updates that buffer observations and fold them into the grid only when the interval is read, giving the identical interval | `LazyEProcess` |
| Merging e-values | Combines e-values by arithmetic mean, valid under any dependence, or by product, valid under independence | `merge_e_values`, `MergeRule` |
| Multiple testing | e-BH false discovery rate control, valid under arbitrary dependence | `ebh_discoveries` |
| SLA mode | `cs_grid_size = 0` skips the confidence sequence and keeps the same e-value | `EProcess::new` |
| Snapshots | Binary save and load of live state | `to_bytes`, `from_bytes` |
| Python bindings | The same API as a PyO3 extension module | `crates/wald-py` |

| Out of scope | Notes |
| :--- | :--- |
| Unbounded metrics | Observations must lie in [0, 1]. Rescale or clip first |
| Fixed-sample p-values | The library reports e-values and confidence sequences, not p-values |
| Choosing the null or alpha | Callers set `null_mean`, `alpha`, and detector thresholds |
| Network, async, or unsafe code | The core crate forbids `unsafe` |

---

## Installation

The `wald` crate and Python package are not published to crates.io or PyPI yet; install from GitHub.

### Rust (from git, zero Python dependencies)

```bash
cargo add wald --git https://github.com/david-engelmann/wald
```

### Python (build from a clone)

```bash
python3 -m venv .venv
./.venv/bin/pip install maturin
./.venv/bin/maturin develop --release --manifest-path crates/wald-py/Cargo.toml
```

---

## Python

```python
from wald import EProcess

auditor = EProcess(null_mean=0.15, alpha=0.05, side="greater", strategy="ons", cs_grid_size=200)
status = auditor.update_batch([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
print(status.n, round(status.e_value, 3), status.rejected)
```

Output:

```text
9 26.484 True
```

These are the first nine observations of the Rust quickstart stream, so the auditor rejects at the same point, t = 9, with the same e-value.

Building the extension and the Python quickstart are covered in [docs/python-and-benchmark.md](./docs/python-and-benchmark.md).

---

## Benchmark

41 simulated models with failure rates from 8 to 65 percent, 25 seeded replications each, against the null hypothesis that the failure rate is at most 0.15, with a 200-rollout budget per model. Reproduce with `./.venv/bin/python benchmarks/bench_early_stopping.py` after the Python setup. The runtime lines the script also prints, including the lazy confidence sequence timing leg, are omitted below.

```text
wald Sequential Early-Stopping Benchmark (41 models x 25 reps, H0: p <= 0.15, alpha = 0.05)
--------------------------------------------------------------------------------------
Auditor                   Total Samples  Samples/Sweep    Accuracy    Null FP  p=0.15 FP
--------------------------------------------------------------------------------------
Fixed N = 200                    205000         8200.0      91.80%      0.00%      5.00%
Naive z-peeking                   50210         2008.4      94.34%      4.00%     26.60%
wald (ONS e-process)              74608         2984.3      87.32%      0.00%      1.40%
--------------------------------------------------------------------------------------
Sample reduction vs Fixed N=200: 63.61%
```

The p=0.15 FP column is the rejection rate on a boundary null at exactly 0.15. Peeking at a z-test after every rollout rejects that true null 26.60 percent of the time. The e-process rejects it 1.40 percent of the time while using 63.61 percent fewer samples than the fixed budget.

<!-- bench-provenance:start -->
> **Library time:** median **355.17 ms** (IQR 353.93 to 449.70 ms) over 5 runs · wall time 3133.54 ms · AMD EPYC 9D25 (shared VM) · rustc 1.91.1 · Python 3.12.3 · measured at parent `88311e8` · outcome lines verified identical across all runs · [raw results](./benchmarks/results/latest.json)
<!-- bench-provenance:end -->

---

## The Agent Economics Suite

Each library implements one mechanism for one decision an autonomous agent system makes repeatedly.

| Library | Mechanism |
| :--- | :--- |
| [`chow`](https://github.com/david-engelmann/chow) | Costly state verification, Bellman cascades, and spot-audit scheduling |
| **`wald`** *(this repo)* | Anytime-valid betting e-processes, confidence sequences, and drift detectors |
| [`brierbook`](https://github.com/david-engelmann/brierbook) | Correlation-discounted judge markets, calibration reports, and Bayesian Truth Serum |
| [`kantor`](https://github.com/david-engelmann/kantor) | Shadow-priced, dependency-closed context compilation and submodular overlap discounting |
| [`deror`](https://github.com/david-engelmann/deror) | Non-monetary karma clearinghouse, matching, advance locks, and deadlock netting |
| [`pigou`](https://github.com/david-engelmann/pigou) | Multi-resource congestion tolls, per-tenant budget caps, and queue admission pricing |
| [`weitzman`](https://github.com/david-engelmann/weitzman) | Pandora's Box reservation prices, conjugate prior updates, and sequential search |
| [`harsanyi`](https://github.com/david-engelmann/harsanyi) | Counterfactual DAG Shapley credit attribution, Owen sampling, and step pruning |
| [`vickrey`](https://github.com/david-engelmann/vickrey) | Second-score procurement auctions, optimal reserve scores, VCG, and escrows |
| [`kamenica`](https://github.com/david-engelmann/kamenica) | Rational-inattention channel frontier compression and persuasion auditing |
| [`walras`](https://github.com/david-engelmann/walras) | Fisher, CES, and Arrow-Debreu general equilibrium clearing with KKT certificates |
| [`scalepan`](https://github.com/david-engelmann/scalepan) | Pre-registered benchmarks comparing each mechanism against strong baselines |

---
## Documentation

- [docs/README.md](./docs/README.md) is the index.
- [docs/design.md](./docs/design.md) explains the problem, the mechanism, and the measured results, with the commands that reproduce each number.
- [docs/e-processes.md](./docs/e-processes.md) covers the one-sample and two-sample tests, strategies, confidence sequences, and SLA mode.
- [docs/detectors-and-ebh.md](./docs/detectors-and-ebh.md) covers the drift detectors and e-BH.
- [docs/merging-and-lazy.md](./docs/merging-and-lazy.md) covers merging e-values and the lazy confidence sequence.
- [docs/math.md](./docs/math.md) holds the mathematical specification.
- [docs/python-and-benchmark.md](./docs/python-and-benchmark.md) covers the Python setup, how to reproduce the benchmark, and how to regenerate the demo images.
- [examples/README.md](./examples/README.md) lists every runnable Rust and Python example with its output.
- [CHANGELOG.md](./CHANGELOG.md), [CONTRIBUTING.md](./CONTRIBUTING.md), and [SECURITY.md](./SECURITY.md).

---

## License

MIT. Copyright (c) 2026 David Engelmann. See [LICENSE](./LICENSE).
