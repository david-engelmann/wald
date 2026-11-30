# Mathematical specification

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

The mermaid diagram below shows one step of the loop.

```mermaid
flowchart LR
    X["Bounded Metric X_t ∈ [0, 1]"] --> BET["Predictable Bettor λ_t ∈ [0, 0.75/μ_0]<br/>(ONS · Plug-in Kelly · LogSumExp Mixture)"]
    BET --> W["Log-Wealth Update<br/>ln M_t = ln M_{t-1} + ln(1 + λ_t(X_t - μ_0))"]
    W --> STOP{"max_{s ≤ t} M_s ≥ 1/α?"}
    STOP -->|"Yes"| REJ["Reject H_0 Anytime<br/>Guaranteed FP ≤ α"]
    STOP -->|"No"| CS["Invert 201-Point Grid<br/>Exact [ci_low, ci_high]"]
```
