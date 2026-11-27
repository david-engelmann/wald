# ville

Deterministic anytime-valid betting e-processes, confidence sequences, and CUSUM-style sequential resetting detectors in pure Rust (`ville`) with Python bindings (`PyO3` + `maturin`).

## Mathematical Model

For bounded sequential observations $X_t \in [0, 1]$ testing $H_0: \mathbb{E}[X_t \mid \mathcal{F}_{t-1}] \le \mu_0$ (`"greater"`), $\ge \mu_0$ (`"less"`), or $= \mu_0$ (`"two_sided"`):

1. **Upper Betting Supermartingale (`"greater"`):**
   $$\log M_t = \sum_{s=1}^t \ln\!\big(1 + \lambda_s(X_s - \mu_0)\big), \qquad \lambda_s \in \left[0, \frac{c}{\mu_0}\right], \; c = 0.75$$
   where $\lambda_s$ is strictly $\mathcal{F}_{s-1}$-predictable:
   - **`"ons"` (Online Newton Step):** $z_s = \frac{X_s - \mu_0}{1 + \lambda_s(X_s - \mu_0)}$, $a_s = a_{s-1} + z_s^2$ ($a_0 = 1$), $\lambda_{s+1} = \operatorname{clamp}\!\left(\lambda_s + \frac{2}{2 - \ln 3}\frac{z_s}{a_s},\; 0,\; \frac{c}{\mu_0}\right)$, $\lambda_1 = 0$.
   - **`"kelly"`:** Predictable empirical plug-in Kelly fraction from $\mathcal{F}_{s-1}$ running moments, clamped to $[0, c/\mu_0]$.
   - **`"mixture"`:** Uniform log-sum-exp mixture over $K = 20$ fixed bets $\lambda_j \in (0, c/\mu_0]$.
2. **Lower (`"less"`) & Two-Sided (`"two_sided"`):**
   Lower tests transform $(X'_t, \mu'_0) = (1 - X_t, 1 - \mu_0)$; two-sided tests combine $M_t = 0.5 M_t^+ + 0.5 M_t^-$ in log-space. By Ville's inequality, rejecting once $\max_{s \le t} M_s \ge 1/\alpha$ satisfies $P_{H_0}(\exists t \ge 1: M_t \ge 1/\alpha) \le \alpha$.
3. **Anytime-Valid Confidence Sequence:**
   Parallel two-sided betting e-processes over $\mu \in \{0, 1/G, \dots, 1\}$ ($G = 200$) yield $\text{ci\_low} = \min\{\mu : M_t(\mu) < 1/\alpha\}$ and $\text{ci\_high} = \max\{\mu : M_t(\mu) < 1/\alpha\}$ with simultaneous coverage $\ge 1 - \alpha$.
4. **Sequential Resetting Detector (`ResettingEProcess`):**
   $\log W_t = \max(0.0, \log W_{t-1}) + \ln(1 + \lambda_t(X_t - \mu_0))$, signaling an alarm when $W_t \ge \text{threshold}$.

## Usage

### Rust

```rust
use ville::{EProcess, ResettingEProcess, Side, Strategy};

let mut auditor = EProcess::new(0.15, 0.05, Side::Greater, Strategy::Ons, 200)?;
let status = auditor.update_batch(&[0.0, 1.0, 1.0, 0.0, 1.0])?;

let mut detector = ResettingEProcess::new(0.15, 20.0, Side::Greater, Strategy::Ons)?;
let det_status = detector.update(1.0)?;
```

### Python

```python
from ville import EProcess, ResettingEProcess

auditor = EProcess(null_mean=0.15, alpha=0.05, side="greater", strategy="ons", cs_grid_size=200)
status = auditor.update_batch([0.0, 1.0, 1.0, 0.0, 1.0])

detector = ResettingEProcess(null_mean=0.15, threshold=20.0, side="greater", strategy="ons")
det_status = detector.update(1.0)
```

## Benchmark (`benchmarks/bench_early_stopping.py`)

Measured across 41 simulated models spanning 8%–65% failure rates against a 15% threshold ($\alpha = 0.05$, max $N = 200$, 25 deterministic replications = 1,025 model evaluations, plus 1,000 boundary streams at $p = 0.15$):

```text
ville Sequential Early-Stopping Benchmark (41 models x 25 reps, H0: p <= 0.15, alpha = 0.05)
Runtime: 2540.75 ms
--------------------------------------------------------------------------------------
Auditor                   Total Samples  Samples/Sweep    Accuracy    Null FP  p=0.15 FP
--------------------------------------------------------------------------------------
Fixed N = 200                    205000         8200.0      91.80%      0.00%      5.00%
Naive z-peeking                   50210         2008.4      94.34%      4.00%     26.60%
ville (ONS e-process)             74608         2984.3      87.32%      0.00%      1.40%
--------------------------------------------------------------------------------------
Sample reduction vs Fixed N=200: 63.61%
```

## License

MIT License — Copyright (c) 2026 David Engelmann.
