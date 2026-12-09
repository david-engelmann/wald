<div align="center">

![wald, stop AI evals early without inflating false alarms](https://raw.githubusercontent.com/david-engelmann/wald/main/assets/banner.jpg)

# wald

**Early stopping for AI evals and drift monitors using anytime-valid sequential e-processes**

[![CI](https://github.com/david-engelmann/wald/actions/workflows/ci.yml/badge.svg)](https://github.com/david-engelmann/wald/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/wald?style=flat-square&color=F59E0B)](https://crates.io/crates/wald)
[![docs.rs](https://img.shields.io/docsrs/wald?style=flat-square)](https://docs.rs/wald)
[![PyPI](https://img.shields.io/pypi/v/wald-ai?style=flat-square&color=3776AB)](https://pypi.org/project/wald-ai/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B%20(abi3)-3776AB?style=flat-square&logo=python&logoColor=white)](https://github.com/david-engelmann/wald/blob/main/crates/wald-py/pyproject.toml)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-10B981?style=flat-square&logo=rust)](https://github.com/david-engelmann/wald/blob/main/crates/wald/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-F59E0B?style=flat-square)](https://github.com/david-engelmann/wald/blob/main/LICENSE)

[**The Problem**](#the-problem) · [**Did It Work?**](#did-it-actually-work) · [**Quickstart**](#30-second-quickstart) · [**Docs**](#install--docs)

</div>

---

## The Problem

If you check a fixed-sample test (`z-test` or `p < 0.05`) after every batch of eval cases and stop as soon as it triggers, your real false-alarm rate explodes from 5% to **48.5%**! You end up paging engineers or blocking deploys on completely clean models.

`wald` uses sequential betting scores (`EProcess`) and live confidence intervals instead of fixed-horizon p-values. You can peek after **every single sample** and still guarantee false alarms stay below your stated limit (`5%`, `1%`, etc.) while cutting sample count by over half.

## Did It Actually Work?

**Yes, completely: 64% fewer eval samples than Fixed N=200 while holding false alarms at 4.0% (vs 48.5% for a peeking z-test).**

![wald sample savings and false alarm rate](https://raw.githubusercontent.com/david-engelmann/wald/main/assets/money-shot.svg)

| Monitor | Samples per Sweep | False Alarms at 5% Target | False Alarms at 1% Target | Detects Real Shifts? |
| :--- | :--- | :--- | :--- | :--- |
| **`wald` (e-process)** | **2,984 (-63.6%)** | **4.0% (PASS)** | **0.5% (PASS)** | **100%** |
| Fixed `N = 200` | 8,200 | 5.0% | n/a | Yes |
| Shiryaev-Roberts (`scalepan` Q3) | n/a | 29.5% (6x over) | n/a | 100% |
| Peeking z-test | 2,008 | **48.5%** (10x over) | **22.5%** (22x over) | 100% |

*Numbers combine [`benchmarks/results/latest.json`](https://github.com/david-engelmann/wald/blob/main/benchmarks/results/latest.json) (sample sweep) and [`scalepan` Q3/R4](https://github.com/david-engelmann/scalepan/blob/main/docs/results.md) (200 clean streams).*

**When it helps vs. when it does not:**
- **Wins everywhere tested:** Replicated across `alpha` = `0.01`, `0.05`, and `0.10` in `scalepan` R4 with zero false-alarm inflation.
- **Trade-off to know:** Because `wald` refuses to fake speed with false alarms, it waits longer than a peeking z-test on subtle shifts (57.0 vs 27.4 samples average delay after a shift, and faster on burst slips at 5.1 vs 2.9).

## 30-Second Quickstart

```sh
pip install wald-ai   # Python 3.9+ (imports as `import wald`)
cargo add wald      # Rust
```

**Rust:**

```sh
git clone https://github.com/david-engelmann/wald
cd wald
cargo run -q -p wald --example quickstart
```

Output:

```text
t= 1 x=1.0 -> e_value=  1.000 CI=[0.005, 1.000] rejected=false
...
t= 9 x=1.0 -> e_value= 26.484 CI=[0.125, 0.995] rejected=true
t=12 x=1.0 -> e_value=832.306 CI=[0.290, 0.995] rejected=true
detector n=1 wealth=1.000 alarm=false
...
detector n=7 wealth=36.571 alarm=true
```

**Python:**

```python
from wald import EProcess

auditor = EProcess(null_mean=0.15, alpha=0.05, side="greater", strategy="ons", cs_grid_size=200)
status = auditor.update_batch([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
print(status.n, round(status.e_value, 3), status.rejected)  # stops safely on sample 9
```

<details>
<summary>Terminal session recording</summary>

![wald live terminal session](https://raw.githubusercontent.com/david-engelmann/wald/main/assets/demo.svg)

</details>

## Install & Docs

**Rust** (`crates/wald`):

```sh
cargo add wald
```

Or in `Cargo.toml`:

```toml
[dependencies]
wald = "0.4"
```

**Python 3.9+** (`crates/wald-py`):

```sh
pip install wald-ai
```

Installs from PyPI as `wald-ai` and imports as `import wald`. Prebuilt wheels for Linux (`x86_64`, `aarch64`), macOS (`x86_64`, `aarch64`), and Windows (`x64`) are also attached to [GitHub Releases](https://github.com/david-engelmann/wald/releases/latest). Or build from source:

```sh
python3 -m venv .venv
./.venv/bin/pip install maturin
./.venv/bin/maturin develop --release --manifest-path crates/wald-py/Cargo.toml
```

**Documentation:**
- [Design overview](https://github.com/david-engelmann/wald/blob/main/docs/design.md): When to use EProcess vs shift detectors vs multi-stream FDR
- [Math & e-processes](https://github.com/david-engelmann/wald/blob/main/docs/math.md): How betting supermartingales stay valid under optional stopping
- [Shift detectors & e-BH](https://github.com/david-engelmann/wald/blob/main/docs/detectors-and-ebh.md): Detecting sudden regressions and combining many metrics
- [Benchmark JSON](https://github.com/david-engelmann/wald/blob/main/benchmarks/results/latest.json): Full sample-reduction and lazy interval data

## The Agent Economics Suite

| Library | What it does |
| :--- | :--- |
| [`chow`](https://github.com/david-engelmann/chow) | Decide when to trust, verify, or block agent actions using tiered verification thresholds and spot audits |
| **`wald`** *(this repo)* | Early stopping for AI evals and drift monitors using anytime-valid sequential e-processes |
| [`brierbook`](https://github.com/david-engelmann/brierbook) | Aggregate AI judge scores using Brier scoring, correlation discounting, and Bayesian Truth Serum |
| [`kantor`](https://github.com/david-engelmann/kantor) | Pack high-value chunks into an LLM context budget using shadow pricing, dependency closure, and deduplication |
| [`deror`](https://github.com/david-engelmann/deror) | Schedule shared locks across AI agents using karma credits, stable matching, and deadlock cycle netting |
| [`pigou`](https://github.com/david-engelmann/pigou) | Prevent 429 retry storms across AI agent fleets using priority admission and dynamic congestion pricing |
| [`weitzman`](https://github.com/david-engelmann/weitzman) | Order model and tool calls and stop early using Weitzman's Pandora's Box reservation prices |
| [`harsanyi`](https://github.com/david-engelmann/harsanyi) | Attribute credit and prune deadweight steps in multi-agent DAGs using Shapley values |
| [`vickrey`](https://github.com/david-engelmann/vickrey) | Pick the best agent bid and verify delivery using truthful VCG auctions and refundable deposits |
| [`kamenica`](https://github.com/david-engelmann/kamenica) | Compress agent telemetry and audit misleading summaries using rational inattention and Bayesian persuasion |
| [`walras`](https://github.com/david-engelmann/walras) | Allocate shared GPU, token, and review budgets across agent teams using Fisher market equilibrium |
| [`scalepan`](https://github.com/david-engelmann/scalepan) | Pre-registered benchmark suite comparing agent-economics libraries against strong simple baselines on shared random streams |

## License

MIT. Copyright (c) 2026 David Engelmann. See [LICENSE](https://github.com/david-engelmann/wald/blob/main/LICENSE).
