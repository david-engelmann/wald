<div align="center">

![wald — Anytime-Valid E-Processes & Sequential Auditing](./assets/banner.jpg)

# wald

**Anytime-valid betting supermartingales, nonparametric confidence sequences, and drift detectors for continuous agent evals.**

[![Crates.io](https://img.shields.io/crates/v/wald.svg?style=flat-square&logo=rust)](https://crates.io/crates/wald)
[![PyPI](https://img.shields.io/pypi/v/wald.svg?style=flat-square&logo=python&logoColor=white)](https://pypi.org/project/wald/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B%20(abi3)-3776AB?style=flat-square&logo=python&logoColor=white)](https://pypi.org/project/wald/)
[![unsafe forbidden](https://img.shields.io/badge/unsafe-forbidden-10B981?style=flat-square&logo=rust)](./crates/wald/src/lib.rs)
[![License: MIT](https://img.shields.io/badge/license-MIT-06B6D4?style=flat-square)](./LICENSE)

[**Quickstart**](#quickstart) · [**Money Shot & Benchmarks**](#benchmark-41-model-sequential-early-stopping) · [**Mathematical Spec**](#mathematical-specification) · [**API Reference**](#api-reference) · [**Agent Economics Suite**](#the-agent-economics-suite)

</div>

---

## Why `wald` Exists

Teams evaluating LLM agents and canary deployments face a painful statistical trap:
- **Fixed-sample evals** (e.g., running $N = 200$ rollouts on every candidate model) burn massive token budgets on obviously broken candidates.
- **Naive early stopping** (peeking at a $z$-test or $p$-value after every rollout) **shatters Type-I error guarantees**, inflating a nominal $\alpha = 5\%$ false-rejection rate to **26.6%+**.

Built on Ville's (1939) supermartingale inequality, `wald` turns bounded evaluation metrics $X_t \in [0, 1]$ into **nonnegative betting e-processes** ($M_t$). You can inspect `M_t` and its exact confidence sequence `[ci_low, ci_high]` **after every single observation**, stop the instant $M_t \ge 1/\alpha$, slash evaluation sample budgets by **63.6%**, and mathematically guarantee $P_{H_0}(\exists t \ge 1: M_t \ge 1/\alpha) \le \alpha$ with zero Gaussian approximations.

![wald sequential e-process money shot](./assets/money-shot.svg)

---

## Live Terminal Session

![wald live terminal session](./assets/demo.svg)

---

## Installation

### Python (`PyPI` — prebuilt `abi3` wheels)

```bash
pip install wald
# or with uv:
uv add wald
```

### Rust (`crates.io` — zero Python dependencies)

```bash
cargo add wald
```

---

## Quickstart

### Python

```python
from wald import EProcess, ResettingEProcess

# 1. Anytime-valid sequential hypothesis test & confidence sequence (H0: failure_rate <= 0.15)
auditor = EProcess(null_mean=0.15, alpha=0.05, side="greater", strategy="ons", cs_grid_size=200)

for rollout_failed in [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]:
    status = auditor.update(rollout_failed)
    print(f"n={status.n} e={status.e_value:.2f} CS=[{status.ci_low:.3f}, {status.ci_high:.3f}]")
    if status.rejected:
        print("Certified regression — halt evaluation early!")
        break

# 2. Production drift monitor (CUSUM-style resetting e-detector)
detector = ResettingEProcess(null_mean=0.15, threshold=20.0, side="greater", strategy="ons")
det = detector.update(1.0)
```

### Rust

```rust
use wald::{EProcess, ResettingEProcess, Side, Strategy};

fn main() -> Result<(), wald::WaldError> {
    let mut auditor = EProcess::new(0.15, 0.05, Side::Greater, Strategy::Ons, 200)?;
    let status = auditor.update_batch(&[0.0, 1.0, 1.0, 0.0, 1.0])?;
    assert!(status.ci_low <= status.ci_high);

    let mut detector = ResettingEProcess::new(0.15, 20.0, Side::Greater, Strategy::Ons)?;
    let _ = detector.update(1.0)?;
    Ok(())
}
```

### New in v0.3.0: Zero-Allocation SLA Mode (`cs_grid_size=0`)

```python
from wald import EProcess

sla = EProcess(null_mean=0.05, alpha=0.05, side="greater", strategy="ons", cs_grid_size=0)
st = sla.update_batch([0.0, 1.0, 0.0, 1.0, 1.0])
print(st.rejected, st.e_value)  # ci_low / ci_high are fixed at 0.0 / 1.0 in this mode
```

```rust
use wald::{EProcess, Side, Strategy};

let mut sla = EProcess::new(0.05, 0.05, Side::Greater, Strategy::Ons, 0).unwrap();
let st = sla.update_batch(&[0.0, 1.0, 0.0, 1.0, 1.0]).unwrap();
assert_eq!((st.ci_low, st.ci_high), (0.0, 1.0));
```

Use when you only need anytime-valid rejection (`e_value` / `rejected`). It skips allocating and updating the confidence-sequence grid. The e-process wealth is identical to the default mode.

---

## Architecture & Sequential Loop

```mermaid
flowchart LR
    X["Bounded Metric X_t ∈ [0, 1]"] --> BET["Predictable Bettor λ_t ∈ [0, 0.75/μ_0]<br/>(ONS · Plug-in Kelly · LogSumExp Mixture)"]
    BET --> W["Log-Wealth Update<br/>ln M_t = ln M_{t-1} + ln(1 + λ_t(X_t - μ_0))"]
    W --> STOP{"max_{s ≤ t} M_s ≥ 1/α?"}
    STOP -->|"Yes"| REJ["Reject H_0 Anytime<br/>Guaranteed FP ≤ α"]
    STOP -->|"No"| CS["Invert 201-Point Grid<br/>Exact [ci_low, ci_high]"]
```

---

## Mathematical Specification

For bounded sequential observations $X_t \in [0, 1]$ testing $H_0: \mathbb{E}[X_t \mid \mathcal{F}_{t-1}] \le \mu_0$ (`"greater"`), $\ge \mu_0$ (`"less"`), or $= \mu_0$ (`"two_sided"`):

1. **Upper Betting Supermartingale (`"greater"`):**
   $$\log M_t = \sum_{s=1}^t \ln\!\big(1 + \lambda_s(X_s - \mu_0)\big), \qquad \lambda_s \in \left[0, \frac{c}{\mu_0}\right], \; c = 0.75$$
   - **`"ons"` (Online Newton Step):** $z_s = \frac{X_s - \mu_0}{1 + \lambda_s(X_s - \mu_0)}$, $a_s = a_{s-1} + z_s^2$ ($a_0 = 1$), $\lambda_{s+1} = \operatorname{clamp}\!\left(\lambda_s + \frac{2}{2 - \ln 3}\frac{z_s}{a_s},\; 0,\; \frac{c}{\mu_0}\right)$, $\lambda_1 = 0$.
   - **`"kelly"`:** Predictable empirical Bernstein plug-in Kelly fraction from $\mathcal{F}_{s-1}$ moments, clamped to $[0, c/\mu_0]$.
   - **`"mixture"`:** Uniform log-sum-exp mixture over $K = 20$ bets $\lambda_j \in (0, c/\mu_0]$.
2. **Lower & Two-Sided Symmetry:**
   Lower tests transform $(X'_t, \mu'_0) = (1 - X_t, 1 - \mu_0)$; two-sided tests combine $M_t = 0.5 M_t^+ + 0.5 M_t^-$ in log-space. By Ville's inequality, $P_{H_0}(\exists t \ge 1: M_t \ge 1/\alpha) \le \alpha$.
3. **Anytime-Valid Confidence Sequence:**
   Parallel two-sided betting e-processes across $\mu \in \{0, 1/G, \dots, 1\}$ ($G = 200$) yield $\text{ci\_low} = \min\{\mu : M_t(\mu) < 1/\alpha\}$ and $\text{ci\_high} = \max\{\mu : M_t(\mu) < 1/\alpha\}$ with simultaneous coverage $\ge 1 - \alpha$ across all $t \ge 1$.
4. **CUSUM-Style Resetting E-Detector (`ResettingEProcess`):**
   $\log W_t = \max(0.0, \log W_{t-1}) + \ln(1 + \lambda_t(X_t - \mu_0))$, signaling an alarm when $W_t \ge \text{threshold}$.

---

## API Reference

| Type / Method | Signature | Description |
| :--- | :--- | :--- |
| `EProcess` | `(null_mean, alpha=0.05, side="greater", strategy="ons", cs_grid_size=200)` | Anytime-valid e-process auditor & monotonically shrinking intersection confidence sequence tracker (`cs_grid_size=0` disables the confidence sequence; `pickle`-able). |
| `proc.update` / `update_batch` / `update_until_reject` | `(value[s]) -> AuditStatus` | Consume $X_t \in [0, 1]$ (with dead-grid pruning & GIL release) and return `n`, `e_value`, `log_wealth`, `max_e_value`, `rejected`, `ci_low`, `ci_high`. |
| `LazyEProcess` | `(null_mean, alpha=0.05, side="greater", strategy="ons", cs_grid_size=200)` | Same auditor with a lazy confidence sequence. Updates are O(1) and buffer observations; the grid folds only when `status()` or `ci()` is called, and the interval is identical to the eager one. `pending_observations` reports the buffered count. |
| `merge_e_values` | `(e_values, rule="average") -> float` | Merge e-values into one. `"average"` is the arithmetic mean, valid under arbitrary dependence; `"product"` is valid under independence and returns `inf` on f64 overflow. |
| `TwoSampleEProcess` | `(null_margin=0.0, alpha=0.05, side="greater", strategy="ons", cs_grid_size=200)` | Anytime-valid sequential A/B test over paired rollouts `(baseline_a, candidate_b)` in $[0, 1]^2$ (`cs_grid_size=0` disables the confidence sequence). |
| `ResettingEProcess` / `ShiryaevRobertsDetector` | `(null_mean, threshold=..., side="greater", strategy="ons")` | Lorden CUSUM (`threshold=20.0`) and stationary ARL-optimal Shiryaev–Roberts (`threshold=500.0`) drift detectors. |
| `ebh_discoveries` | `(e_values, alpha=0.05) -> list[int]` | Wang & Ramdas (2022) False Discovery Rate control valid under arbitrary metric dependence. |

---

## Benchmark: 41-Model Sequential Early Stopping

Reproduce locally with `./.venv/bin/python benchmarks/bench_early_stopping.py`:

```text
wald Sequential Early-Stopping Benchmark (41 models x 25 reps, H0: p <= 0.15, alpha = 0.05)
--------------------------------------------------------------------------------------
Auditor                   Total Samples  Samples/Sweep    Accuracy    Null FP  p=0.15 FP
--------------------------------------------------------------------------------------
Fixed N = 200                    205000         8200.0      91.80%      0.00%      5.00%
Naive z-peeking                   50210         2008.4      94.34%      4.00%     26.60%
wald (ONS e-process)             74608         2984.3      87.32%      0.00%      1.40%
--------------------------------------------------------------------------------------
Sample reduction vs Fixed N=200: 63.61%
Lazy CS leg (20,000 obs, grid 500): eager updates 39.90 ms; lazy updates 5.13 ms; one-time fold 75.42 ms; intervals identical
```

<!-- bench-provenance:start -->
> **Library time:** median **355.17 ms** (IQR 353.93–449.70 ms) over 5 runs · wall time 3133.54 ms · AMD EPYC 9D25 (Muse VM, shared) · rustc 1.91.1 · Python 3.12.3 · measured at parent `88311e8` · outcome lines verified identical across all runs · [raw results](./benchmarks/results/latest.json)
<!-- bench-provenance:end -->

---

## Merging E-Values and Lazy Confidence Sequences (0.4.0)

`merge_e_values(e_values, rule)` combines e-values from several auditors into a single e-value. The `"average"` rule returns the arithmetic mean, which stays a valid e-value under arbitrary dependence between the inputs (Vovk and Wang), computed overflow-safely so huge e-values average to their representable mean rather than NaN. The `"product"` rule returns the product, computed in log space, and is valid when the inputs are independent. Under dependence the product can stop being an e-value at all, and the test suite pins an exact counterexample: for a fair coin, E = 1 + (X − 0.5) is an e-value, a perfect copy of E merged with itself by product has expectation exactly 1.25, while the average keeps expectation 1. Empty inputs and negative or non-finite entries are rejected with the offending index named.

`LazyEProcess` is the same auditor as `EProcess` with the confidence sequence evaluated on demand. The eager process updates every surviving grid point on every observation, so a wide grid taxes the hot path even when nobody reads the interval. The lazy process advances only the null e-process per update (O(1), with `is_rejected` and the e-value always current), buffers the observations, and folds the buffer into the grid only when `status()` or `ci()` is called. The fold replays the buffered observations through the identical grid update in the same order, so the reported interval equals the eager interval bit for bit, which the oracle suite asserts across strategies, sides, and grid sizes. The trade is memory for hot-path cost: the buffer holds every observation since the last evaluation, and the first evaluation after a long run pays the deferred grid work once. The benchmark leg above measures the split on a 20,000-observation stream over a 500-point grid. Snapshot support covers the unfolded buffer, so a lazy process can be persisted mid-stream and restored without losing or double-counting an observation.

---

## The Agent Economics Suite

`wald` is part of an eleven-library pure-Rust + Python microeconomic stack for reliable multi-agent systems:

| Library | Mechanism | Production Problem Solved |
| :--- | :--- | :--- |
| [**`assize`**](https://github.com/david-engelmann/assize) | Costly State Verification & Bellman Cascades | Routes noisy inspection tiers & Stackelberg spot audits (`-75.0%` cost vs. static cutoff). |
| **`wald`** *(this repo)* | Anytime-Valid Betting E-Processes & A/B | Sequential evals, drift detectors & `e-BH` FDR (`-63.6%` samples, valid $\alpha \le 5\%$). |
| [**`brierbook`**](https://github.com/david-engelmann/brierbook) | Cholesky Correlation LMSR & Truth Serum | Discounts correlated LLM judge clones + small-$N$ RBTS (`82.2%` vs. `63.0%` majority vote). |
| [**`kantor`**](https://github.com/david-engelmann/kantor) | Picard Min-Cut & Shadow-Price Context Compiler | Exact DAG ancestor closures with KV-cache & spam pricing (`100.3%` util @ `19.0%` cost). |
| [**`deror`**](https://github.com/david-engelmann/deror) | Karma Clearinghouse, Bundles & Cycle Netting | Non-monetary Gale-Shapley / Walrasian locks & deadlock swaps (`1.0 ep` p99, `0` lockouts). |
| [**`pigou`**](https://github.com/david-engelmann/pigou) | EIP-1559 Congestion Tolls & Naor Admission | Multi-resource token base-fees & queue tolls (`0` HTTP 429 storms, live `kantor` $\lambda_t$). |
| [**`weitzman`**](https://github.com/david-engelmann/weitzman) | Pandora's Box Optimal Sequential Search | Exact reservation-price Best-of-$N$ & DAG probing (`>55%` compute saved vs. fixed Best-of-$N$). |
| [**`myerson`**](https://github.com/david-engelmann/myerson) | Counterfactual DAG Shapley & Agent Pruning | Order-ideal Harsanyi attribution, synergy matrices & deadweight subagent pruning. |
| [**`vickrey`**](https://github.com/david-engelmann/vickrey) | Second-Score Auctions, VCG & Escrows | Multi-attribute subagent procurement & Holmström–Laffont anti-shirking bonds. |
| [**`kamenica`**](https://github.com/david-engelmann/kamenica) | Rational Inattention & Persuasion Auditing | Blahut–Arimoto telemetry compression & selective-disclosure sycophancy detection. |
| [**`walras`**](https://github.com/david-engelmann/walras) | Fisher DRF & Arrow–Debreu General Equilibrium | Multi-resource Eisenberg–Gale / Leontief DRF shadow prices & 11-crate full-stack clearing. |

---

## License

MIT License — Copyright (c) 2026 David Engelmann. See [LICENSE](./LICENSE).
