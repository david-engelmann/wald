# Merging e-values and lazy confidence sequences

## Merging e-values

`merge_e_values(e_values, rule)` combines e-values from several auditors into one e-value.

| `MergeRule` | Result | Valid when |
| :--- | :--- | :--- |
| `Average` | Arithmetic mean, computed so very large inputs do not overflow to NaN | Always, under arbitrary dependence between the inputs |
| `Product` | Product, computed in log space, `f64::INFINITY` when it exceeds the f64 range | The inputs are independent, or form a test martingale in sequence |

Under dependence the product can overstate the evidence, so use `Average` unless you know the inputs are independent. An empty slice returns `EmptyEValues`. A negative or non-finite entry returns `InvalidEValue` with its index. In Python the call is `merge_e_values(e_values, rule="average")` with `rule` set to `"average"` or `"product"`.

## Lazy confidence sequence

`LazyEProcess` takes the same constructor arguments as `EProcess` and reports the same e-value and rejection decision. The difference is when the confidence sequence is computed.

- `update`, `update_batch`, and `update_until_reject` advance the null e-process in O(1) per observation and buffer the observation. The grid is not touched, so `is_rejected()` and `n()` are always current.
- `status()` and `ci()` fold the buffered observations into the grid in order, through the same update `EProcess` runs eagerly, and return the result. The interval equals the eager interval for the same stream.
- `pending_observations()` reports how many observations are buffered. It is 0 right after `status()` or `ci()`.

The trade is memory for hot-path cost. The buffer holds every observation since the last read, and the first read after a long run pays the deferred grid work once. `to_bytes` and `from_bytes` include the buffer, so a lazy process can be saved mid-stream and restored.

## Run it

```bash
cargo run -q -p wald --example merge_and_lazy
```

```text
average merge = 11.500 (valid under any dependence)
product merge = 60.000 (valid only if independent)
lazy buffered observations = 2000
eager CI=[0.2100, 0.2920] rejected=true
lazy  CI=[0.2100, 0.2920] rejected=true
lazy buffered after status = 0
intervals identical = true
```

The stream has a failure every fourth observation, a rate of 0.25 against a null of 0.15. Both auditors reject and report the same interval. The lazy one did no grid work until `status()` was called.
