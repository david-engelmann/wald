# E-processes

An e-process is the wealth of a bettor who starts with 1 and, before each observation, stakes a fraction of current wealth on the observation being above (or below) the null mean. Bets are chosen from past data only. Under the null hypothesis the wealth is a nonnegative supermartingale, so by Ville's inequality the chance it ever reaches `1 / alpha` is at most `alpha`. That is why the test may be checked after every observation and stopped at any time.

## One-sample test

```rust
EProcess::new(null_mean, alpha, side, strategy, cs_grid_size)
```

| Argument | Requirement | Meaning |
| :--- | :--- | :--- |
| `null_mean` | Finite, strictly between 0 and 1 | `mu_0` |
| `alpha` | Finite, strictly between 0 and 1 | Rejection happens when the e-value reaches `1 / alpha` |
| `side` | `Greater`, `Less`, or `TwoSided` | Null `E[X] <= mu_0`, `>= mu_0`, or `= mu_0` |
| `strategy` | `Ons`, `Kelly`, or `Mixture` | How the next bet is chosen |
| `cs_grid_size` | 0, or 2 to 100000 | Grid resolution for the confidence sequence. 0 turns it off |

Observations must be finite and in [0, 1]. Anything else returns `WaldError::InvalidObservation`.

| Method | Effect |
| :--- | :--- |
| `update(x)` | Consumes one observation and returns an `AuditStatus` |
| `update_batch(xs)` | Validates the whole slice first, then consumes it |
| `update_until_reject(xs)` | Consumes observations until the test rejects, then stops |
| `status()` | Returns the current `AuditStatus` without consuming anything |
| `is_rejected()` | Whether the e-value has ever reached `1 / alpha` |
| `predictable_bets()` | The bets that will be applied to the next observation |

`AuditStatus` carries `n`, `e_value`, `log_wealth`, `max_e_value`, `rejected`, `ci_low`, and `ci_high`. `rejected` is based on the running maximum, so once it is true it stays true.

## Sides

`Less` runs the same bettor on `1 - x` against `1 - mu_0`. `TwoSided` averages the upper and lower wealth processes with equal weight.

## Strategies

| Strategy | Bet rule |
| :--- | :--- |
| `Ons` | Online Newton Step, starting from a zero bet |
| `Kelly` | Plug-in Kelly fraction from the running mean and variance |
| `Mixture` | Equal-weight mixture of 20 fixed bets |

Every bet is clamped to `[0, 0.75 / mu_0]`, which keeps wealth strictly positive. The formulas are in [math.md](./math.md).

## Confidence sequence

With `cs_grid_size = G`, the library runs a two-sided test at each grid mean `0, 1/G, ..., 1` and reports the smallest and largest means not yet rejected. A mean, once rejected, stays out, so the interval only shrinks. The coverage is simultaneous over all times, which means the reported interval may be read at any stopping time.

## SLA mode

`cs_grid_size = 0` skips the grid. `e_value` and `rejected` are identical to the default mode, and `ci_low` and `ci_high` are fixed at 0 and 1. Use it when only the reject decision matters.

## Two-sample A/B

```rust
TwoSampleEProcess::new(null_margin, alpha, side, strategy, cs_grid_size)
```

Each update takes a pair `(baseline_a, candidate_b)`, both in [0, 1]. The pair is mapped to `(1 + b - a) / 2` and fed to a one-sample test at `(1 + null_margin) / 2`, so the null hypothesis is about the mean lift `E[B - A]`. `null_margin` must be strictly between -1 and 1. The returned `ci_low` and `ci_high` are mapped back to the lift scale [-1, 1].

```bash
cargo run -p wald --example ab_and_ebh
```

```text
pairs= 5 e_value=   2.489 lift CI=[-0.990, 0.990] rejected=false
pairs=10 e_value=  13.341 lift CI=[-0.140, 0.990] rejected=false
pairs=15 e_value=  71.501 lift CI=[0.060, 0.990] rejected=true
e-BH discoveries at alpha 0.05: [0, 2, 4]
```

## Snapshots

Every process has `to_bytes()` and `from_bytes()` for its configuration and live state. In Python the objects pickle through the same format.
