# Drift detectors and e-BH

## Detectors

Both detectors watch a stream of observations in [0, 1] for a shift away from `mu_0`. They take `null_mean`, `threshold`, `side`, and `strategy`. The threshold must be finite and greater than 1. Each `update(x)` returns a `DetectorStatus` with `n`, `e_value`, `log_wealth`, `max_e_value`, and `alarm`. `alarm` is true while the current statistic is at or above the threshold. `reset()` returns a detector to its starting state.

| Detector | Recursion | Character |
| :--- | :--- | :--- |
| `ResettingEProcess` | `W_t = max(1, W_{t-1}) * E_t` | CUSUM style. Wealth never compounds from below 1, so it recovers quickly once a shift starts |
| `ShiryaevRobertsDetector` | `R_t = (1 + R_{t-1}) * E_t`, `R_0 = 0` | Sums evidence over all possible change points |

Here `E_t` is the one-step betting factor `1 + lambda_t (x_t - mu_0)`. For the Shiryaev-Roberts detector the crate documents the guarantee `E_H0[tau_alarm] >= threshold`, so the threshold sets a floor on the expected time to a false alarm when nothing has changed.

The README quickstart runs `ResettingEProcess` with threshold 20 and shows the alarm at the seventh observation.

## e-BH

`ebh_discoveries(e_values, alpha)` applies the e-BH procedure of Wang and Ramdas (2022). It sorts the K e-values in descending order, finds the largest rank `k` with `k * alpha * e_(k) >= K`, and returns the indices of the top `k` in ascending order. False discovery rate control at `alpha` holds under arbitrary dependence among the e-values. An empty input returns an empty list. A negative or non-finite e-value returns `WaldError::InvalidEValue`.

In the `ab_and_ebh` example, five e-values `[120, 3, 45, 0.8, 250]` at alpha 0.05 give discoveries `[0, 2, 4]`. The third-largest value, 45, qualifies because `3 * 0.05 * 45 = 6.75 >= 5`, and the fourth, 3, does not.
