# wald examples

Every example here runs from a clone and prints the output shown below it. The Rust examples live in [crates/wald/examples](../crates/wald/examples); the Python examples are in this folder.

| Example | Shows | Run |
| :--- | :--- | :--- |
| [quickstart.rs](../crates/wald/examples/quickstart.rs) | A one-sample audit with its confidence sequence, then a resetting drift detector | `cargo run -p wald --example quickstart` |
| [ab_and_ebh.rs](../crates/wald/examples/ab_and_ebh.rs) | A paired A/B test on the lift, then e-BH over five e-values | `cargo run -p wald --example ab_and_ebh` |
| [merge_and_lazy.rs](../crates/wald/examples/merge_and_lazy.rs) | Merging e-values from several auditors, and a lazily evaluated confidence sequence | `cargo run -p wald --example merge_and_lazy` |
| [sla_and_snapshots.rs](../crates/wald/examples/sla_and_snapshots.rs) | SLA mode, stopping at the first rejection, the Shiryaev-Roberts detector, and a mid-stream snapshot | `cargo run -p wald --example sla_and_snapshots` |
| [peeking.rs](../crates/wald/examples/peeking.rs) | 1,000 true-null streams checked after every rollout, by a z-test and by an e-process | `cargo run -p wald --example peeking` |
| [strategies.rs](../crates/wald/examples/strategies.rs) | The `Ons`, `Kelly`, and `Mixture` betting strategies on the same two streams | `cargo run -p wald --example strategies` |
| [quickstart.py](./quickstart.py) | The Rust quickstart through the Python binding | `./.venv/bin/python examples/quickstart.py` |
| [ab_and_ebh.py](./ab_and_ebh.py) | The Rust ab_and_ebh example through the Python binding | `./.venv/bin/python examples/ab_and_ebh.py` |
| [merge_and_lazy.py](./merge_and_lazy.py) | The Rust merge_and_lazy example through the Python binding | `./.venv/bin/python examples/merge_and_lazy.py` |
| [sla_and_snapshots.py](./sla_and_snapshots.py) | The Rust sla_and_snapshots example through the Python binding | `./.venv/bin/python examples/sla_and_snapshots.py` |
| [peeking.py](./peeking.py) | The Rust peeking example through the Python binding | `./.venv/bin/python examples/peeking.py` |
| [strategies.py](./strategies.py) | The Rust strategies example through the Python binding | `./.venv/bin/python examples/strategies.py` |

## Rust

### quickstart

```bash
cargo run -p wald --example quickstart
```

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

The audit tests whether the failure rate is at most 0.15 at alpha 0.05. The e-value first reaches 1/alpha = 20 at t = 9, where the test rejects. The detector on the second stream raises its alarm at the seventh observation. The README's 30-second run walks through each line, and [assets/quickstart-demo.svg](../assets/quickstart-demo.svg) is a capture of this run.

### ab_and_ebh

```bash
cargo run -p wald --example ab_and_ebh
```

```text
pairs= 5 e_value=   2.489 lift CI=[-0.990, 0.990] rejected=false
pairs=10 e_value=  13.341 lift CI=[-0.140, 0.990] rejected=false
pairs=15 e_value=  71.501 lift CI=[0.060, 0.990] rejected=true
e-BH discoveries at alpha 0.05: [0, 2, 4]
```

The two-sample test rejects at 15 pairs, when the lower end of the lift's confidence sequence rises above zero. e-BH then calls three of the five e-values discoveries at a 5 percent false discovery rate.

### merge_and_lazy

```bash
cargo run -p wald --example merge_and_lazy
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

The average merge is valid under any dependence between auditors; the product merge needs independence. The lazy confidence sequence buffers observations until its status is read, then returns the same interval as the eager one. [docs/merging-and-lazy.md](../docs/merging-and-lazy.md) covers both.

### sla_and_snapshots

```bash
cargo run -p wald --example sla_and_snapshots
```

```text
with CS: e_value=832.306 CI=[0.290, 0.995]
SLA:     e_value=832.306 CI=[0.000, 1.000]
same e-value = true
update_until_reject: stopped after n=9 of 12 rejected=true
shiryaev-roberts n=1 statistic=1.000 alarm=false
shiryaev-roberts n=2 statistic=2.000 alarm=false
shiryaev-roberts n=3 statistic=3.000 alarm=false
shiryaev-roberts n=4 statistic=7.628 alarm=false
shiryaev-roberts n=5 statistic=20.142 alarm=true
shiryaev-roberts n=6 statistic=56.274 alarm=true
shiryaev-roberts n=7 statistic=168.122 alarm=true
snapshot of 19824 bytes after 6 observations; restored run matches = true
```

With `cs_grid_size = 0` the auditor skips the confidence sequence, so its interval stays at [0, 1], and its e-value is the same as the full auditor's. `update_until_reject` reads the 12-observation batch only up to the rejection at the ninth. The Shiryaev-Roberts statistic sums evidence over every possible change point instead of resetting, so on the same stream as the quickstart detector it crosses the threshold of 20 at the fifth observation rather than the seventh. The snapshot restores an auditor whose remaining run matches the original exactly. [docs/detectors-and-ebh.md](../docs/detectors-and-ebh.md) covers both detectors.

### peeking

```bash
cargo run -p wald --example peeking
```

```text
1000 streams of 200 rollouts, true failure rate 0.15, H0: p <= 0.15, alpha 0.05
z-test once at n=200             50 false alarms (5.00%)
z-test after every rollout      266 false alarms (26.60%)
e-process after every rollout    14 false alarms (1.40%)
at least half of the peeking false alarms fired by rollout 21
```

Every stream has a true failure rate of exactly 0.15, so each rejection is a false alarm. The z-test run once stays near alpha. Checked after every rollout it does not, while the e-process does. The streams use the same seeds as the boundary leg of the benchmark, so these rates match its `p=0.15 FP` column.

### strategies

```bash
cargo run -p wald --example strategies
```

```text
true rate 0.30: 103 failures in 300 rollouts
  Ons      first rejects at rollout    53   e-value after 300 = 1.979e14
  Kelly    first rejects at rollout    65   e-value after 300 = 3.878e10
  Mixture  first rejects at rollout    63   e-value after 300 = 9.870e13
true rate 0.20: 58 failures in 300 rollouts
  Ons      first rejects at rollout    37   e-value after 300 = 7.991e-1
  Kelly    first rejects at rollout never   e-value after 300 = 4.677e0
  Mixture  first rejects at rollout    37   e-value after 300 = 6.493e-1
```

On the 0.20 stream, `Ons` and `Mixture` reject at rollout 37 and their e-values later fall below 1. The rejection stands because it is decided by the running maximum of the e-value.

## Python

Build the extension first, as described in [docs/python-and-benchmark.md](../docs/python-and-benchmark.md):

```bash
python3 -m venv .venv
./.venv/bin/pip install maturin
./.venv/bin/maturin develop --release --manifest-path crates/wald-py/Cargo.toml
```

Then:

```bash
./.venv/bin/python examples/quickstart.py
```

```text
t= 1 x=1.0 -> M_t=  1.000 95% CS=[0.005, 1.000] rejected=False
t= 2 x=0.0 -> M_t=  0.836 95% CS=[0.005, 0.995] rejected=False
t= 3 x=1.0 -> M_t=  1.452 95% CS=[0.005, 0.995] rejected=False
t= 4 x=1.0 -> M_t=  3.196 95% CS=[0.005, 0.995] rejected=False
t= 5 x=0.0 -> M_t=  2.327 95% CS=[0.005, 0.995] rejected=False
t= 6 x=1.0 -> M_t=  5.498 95% CS=[0.005, 0.995] rejected=False
t= 7 x=1.0 -> M_t= 14.601 95% CS=[0.040, 0.995] rejected=False
t= 8 x=0.0 -> M_t=  9.691 95% CS=[0.040, 0.995] rejected=False
t= 9 x=1.0 -> M_t= 26.484 95% CS=[0.125, 0.995] rejected=True
t=10 x=1.0 -> M_t= 78.430 95% CS=[0.190, 0.995] rejected=True
t=11 x=1.0 -> M_t=248.299 95% CS=[0.245, 0.995] rejected=True
t=12 x=1.0 -> M_t=832.306 95% CS=[0.290, 0.995] rejected=True
detector n=1 W_t=1.000 alarm=False
detector n=2 W_t=1.000 alarm=False
detector n=3 W_t=1.000 alarm=False
detector n=4 W_t=1.931 alarm=False
detector n=5 W_t=4.564 alarm=False
detector n=6 W_t=12.302 alarm=False
detector n=7 W_t=36.571 alarm=True
```

The numbers match the Rust quickstart; only the labels differ.

```bash
./.venv/bin/python examples/ab_and_ebh.py
```

```text
pairs= 5 e_value=   2.489 lift CI=[-0.990, 0.990] rejected=False
pairs=10 e_value=  13.341 lift CI=[-0.140, 0.990] rejected=False
pairs=15 e_value=  71.501 lift CI=[0.060, 0.990] rejected=True
e-BH discoveries at alpha 0.05: [0, 2, 4]
```

```bash
./.venv/bin/python examples/merge_and_lazy.py
```

```text
average merge = 11.500 (valid under any dependence)
product merge = 60.000 (valid only if independent)
lazy buffered observations = 2000
eager CI=[0.2100, 0.2920] rejected=True
lazy  CI=[0.2100, 0.2920] rejected=True
lazy buffered after status = 0
intervals identical = True
```

```bash
./.venv/bin/python examples/sla_and_snapshots.py
```

```text
with CS: e_value=832.306 CI=[0.290, 0.995]
SLA:     e_value=832.306 CI=[0.000, 1.000]
same e-value = True
update_until_reject: stopped after n=9 of 12 rejected=True
shiryaev-roberts n=1 statistic=1.000 alarm=False
shiryaev-roberts n=2 statistic=2.000 alarm=False
shiryaev-roberts n=3 statistic=3.000 alarm=False
shiryaev-roberts n=4 statistic=7.628 alarm=False
shiryaev-roberts n=5 statistic=20.142 alarm=True
shiryaev-roberts n=6 statistic=56.274 alarm=True
shiryaev-roberts n=7 statistic=168.122 alarm=True
snapshot of 19824 bytes after 6 observations; restored run matches = True
```

```bash
./.venv/bin/python examples/peeking.py
```

```text
1000 streams of 200 rollouts, true failure rate 0.15, H0: p <= 0.15, alpha 0.05
z-test once at n=200             50 false alarms (5.00%)
z-test after every rollout      266 false alarms (26.60%)
e-process after every rollout    14 false alarms (1.40%)
at least half of the peeking false alarms fired by rollout 21
```

```bash
./.venv/bin/python examples/strategies.py
```

```text
true rate 0.30: 103 failures in 300 rollouts
  Ons      first rejects at rollout    53   e-value after 300 = 1.979e+14
  Kelly    first rejects at rollout    65   e-value after 300 = 3.878e+10
  Mixture  first rejects at rollout    63   e-value after 300 = 9.870e+13
true rate 0.20: 58 failures in 300 rollouts
  Ons      first rejects at rollout    37   e-value after 300 = 7.991e-01
  Kelly    first rejects at rollout never   e-value after 300 = 4.677e+00
  Mixture  first rejects at rollout    37   e-value after 300 = 6.493e-01
```

Each Python example prints the same lines as its Rust counterpart, apart from Python's `True` and `False` and, in `strategies.py`, Python's exponent format (`1.979e+14` where Rust prints `1.979e14`). In Python, `LazyEProcess.pending_observations` is a property, and `ShiryaevRobertsDetector` defaults to a threshold of 500, so the example passes 20.0 to match the Rust run.
