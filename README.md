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

`wald` uses sequential betting scores (`EProcess`) and live confidence intervals instead of fixed-horizon p-values. You can peek after **every single sample** and still guarantee false alarms stay below your stated limit (`5%`, `1%`, etc.) while cutting sample count by over half compared to fixed-horizon `N = 200` sweeps.

## Did It Actually Work?

**Verdict: Loss vs fixed-`p1` classic Wald SPRT on sample count (`3,013.1` vs `2,827.8` samples/sweep, `+185.3`, `-----`; accuracy tie `87.34%` vs `87.69%`), and Win vs 10-look Bonferroni group sequential (`3,137.8`, `-124.7`, `+++++`) and on `scalepan` Q3 unknown-rate drift delay (`54.9` vs `80.4` / `97.8`).**

![wald vs classic SPRT and 10-look group sequential baselines](https://raw.githubusercontent.com/david-engelmann/wald/main/assets/money-shot.svg)

In the pre-registered [`scalepan` v0.5 audit](https://github.com/david-engelmann/scalepan/blob/main/docs/results.md) (5 fixed SplitMix64 seeds on the 41-model sweep `H0: p <= 0.15`, `alpha = 0.05`, `N_max = 200` + 1,000 boundary streams at `p = 0.15`):

| Monitor (`p0=0.15`, `alpha=0.05`, 5-seed mean) | Samples / Sweep | Accuracy | Boundary FP (`p=0.15`) | Q3 Shift Delay (`0.05->0.18`) |
| :--- | :--- | :--- | :--- | :--- |
| **Classic Wald SPRT (`p1=0.30`, reject-only)** *(strongest fixed-`p1`)* | **2,827.8** | 87.69% | **3.54%** (PASS) | 97.8 samples |
| **`wald` (`EProcess` ONS, library reject-only)** | 3,013.1 | 87.34% | **2.56%** (PASS) | **54.9 samples** |
| **10-look Bonferroni Group Sequential** *(look every 20, `z>=2.58`)* | 3,137.8 | 89.03% | **3.04%** (PASS) | 80.4 samples |
| Fixed `N = 200` (single look at end) | 8,200.0 | **91.59%** | **4.56%** (PASS) | n/a |
| Naive Peeking Z-Test (uncorrected, `z>=1.645`) | 2,008.4 (seed 0) | n/a | **26.6%-48.5%** (FAIL) | inflates FP |

**Assumptions & honest trade-offs:**
- **Wald-Wolfowitz optimality (`+185.3` sample cost):** When you know the exact point alternative `p1 = 0.30` in advance, classic simple-vs-simple SPRT uses `6.5%` fewer samples than an adaptive composite `EProcess` (`2,827.8` vs `3,013.1`, `-----` across 5 seeds; two-bound SPRT with futility stops at `1,238.7` at `85.9%` acc).
- **Where `wald` wins:** Without knowing `p1` ahead of time, `wald` beats the 10-look Bonferroni corrected test (`3,013.1` vs `3,137.8`, `-124.7` samples, `+++++`), preserves anytime peeking at **every single sample** (`2.56%` boundary FP <= `5%`), and detects Q3 `0.05 -> 0.18` shifts nearly twice as fast (`54.9` vs `97.8` SPRT / `80.4` 10-look).

## 30-Second Quickstart

```sh
pip install wald-ai   # Python 3.9+ (library `import wald` + `wald` CLI)
cargo install wald    # Rust CLI (`cargo add wald` for library)
```

**CLI (JSONL pass/fail history to JSON verdict):**

```sh
printf '{"pass":false}\n%.0s' {1..20} | wald --null-rate 0.15 --alt-rate 0.30 --alpha 0.05
```

Output (exits `0` = `healthy`, `2` = `regressed`, `3` = `undecided`, `1` = error):

```json
{"verdict":"regressed","n":5,"test_used":"eprocess","null_rate":0.15,"alt_rate":0.3,"alpha":0.05,"statistic":36.57107989262072,"ci":[0.13,1.0]}
```

Supported CLI flags: `--test` (`eprocess` default, `eprocess-reject-only`, `sprt`, `group-seq`), `--null-rate`, `--alt-rate`, `--alpha`, `--beta`, `--field`, `--higher-is-failure`, `--higher-is-pass`, and `--max-n`. Accepts `{"pass": bool}`, `{"failed": bool}`, `{"score": float}`, or `{"value": float}` JSONL lines from a file path or stdin.

| Exit Code | Verdict | Meaning |
| :--- | :--- | :--- |
| `0` | `healthy` | Reverse e-process / SPRT accepted `p < alt_rate` within `beta` |
| `2` | `regressed` | Failure rate exceeded `null_rate` (`H0` rejected at level `alpha`) |
| `3` | `undecided` | Stream ended before either stopping boundary was crossed |
| `1` | error | Invalid arguments, missing file, or malformed JSONL record |

**Rust (covered by `cargo test --doc` in CI):**

```rust
use wald::{EProcess, Side, Strategy};

let mut auditor = EProcess::new(0.15, 0.05, Side::Greater, Strategy::Ons, 200).unwrap();
let status = auditor.update_batch(&[1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]).unwrap();
assert_eq!(status.n, 9);
assert!(status.rejected);
```

Full example (`cargo run -q -p wald --example quickstart`):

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
wald = "0.5"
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
