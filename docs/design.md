# Design: stopping an eval the moment the evidence is in

This page is the short version of why wald exists and what it measures. Every number below comes from a command on this page, run from a clone.

## The problem

A team evaluating an agent or model often runs rollouts in batches and looks at the failure rate after each batch. The natural rule is to stop as soon as a test says the failure rate is too high. With a classical test that rule is wrong. A z-test at alpha 0.05 promises a 5 percent false-alarm rate only if it is run once, at a sample size fixed in advance. Checking it after every rollout and stopping at the first rejection gives the test many chances to cross the line by luck, and the false-alarm rate climbs well past alpha.

The other option, waiting for a fixed budget, keeps the guarantee but spends the full budget even when a bad model is obvious after a few dozen rollouts.

## Why it matters now

Agent evaluations are often run as streams, with each rollout costing model calls, tool calls, or human review. That makes both costs above real. Peeking produces false alarms that block good releases, and fixed budgets spend rollouts on answers that were already clear. A test that may be checked at any time, without paying for it in false alarms, removes the trade-off.

## The mechanism

wald runs a betting e-process. A bettor starts with wealth 1 and, before each observation, stakes a fraction of current wealth on the next observation being above the null mean. The stake is chosen from past observations only. If the null hypothesis is true, the wealth is a nonnegative supermartingale, and by Ville's inequality the chance that it ever reaches 1/alpha is at most alpha. So the test can be checked after every observation, and stopped whenever it rejects, with the false-alarm rate still at or below alpha.

The bet size is the main design choice. `Strategy::Ons` uses Online Newton Step, `Strategy::Kelly` uses a plug-in Kelly fraction from the running mean and variance, and `Strategy::Mixture` averages 20 fixed bets. All three keep the guarantee. Running the same bettor at every point of a grid of null means and keeping the points that have not been rejected gives a confidence sequence, an interval that is valid at every time at once. [math.md](./math.md) has the formulas.

## Measured results

### One audit, checked after every rollout

```bash
cargo run -p wald --example quickstart
```

The first twelve lines of the output are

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
```

The null hypothesis is that the failure rate is at most 0.15, at alpha 0.05. The e-value first reaches 1/alpha = 20 at the ninth rollout, so the test rejects there.

### Peeking, measured directly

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

Every one of the 1,000 streams has a true failure rate of exactly 0.15, so every rejection is a false alarm. The z-test run once lands at 5.00 percent, as designed. Checking the same z-test after every rollout raises that to 26.60 percent. The e-process, checked just as often, stays at 1.40 percent.

### The benchmark

```bash
./.venv/bin/python benchmarks/bench_early_stopping.py
```

This needs the Python extension built first, as described in [python-and-benchmark.md](./python-and-benchmark.md). The script also prints timing lines, which vary from run to run and are left out here.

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

The sweep covers 41 simulated models with failure rates from 0.08 to 0.65, 25 seeded replications each, with a budget of 200 rollouts per model. The e-process uses 63.61 percent fewer rollouts than the fixed budget because it stops as soon as a bad model is clear, and it raises no false alarm on the null models in the sweep. The p=0.15 FP column is the same 1,000-stream boundary check as the peeking example above.

### Choosing a strategy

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

On the stream with a true rate of 0.30, all three strategies reject, Online Newton Step first. On the stream with a true rate of 0.20, Online Newton Step and the mixture reject at rollout 37 while Kelly does not reject within 300 rollouts. Their e-values later fall below 1, but the rejection stands, because it is decided by the running maximum and the guarantee covers the first time the wealth reaches 1/alpha.

## Costs and limits

- The guarantee is not free. In the benchmark the e-process classifies 87.32 percent of models correctly within the 200-rollout budget, against 91.80 percent for the fixed test. Because it raises no false alarm in the sweep, every one of those errors is a bad model it did not flag within the budget. A stream that never rejects also runs to the full budget.
- Observations must lie in [0, 1]. Pass or fail outcomes and normalized scores fit. Unbounded metrics need to be clipped or rescaled first.
- The guarantee assumes the bets use past data only, which the library enforces, and that the null hypothesis is about the conditional mean of each new observation given the past.

## Where to go next

- [e-processes.md](./e-processes.md) for the full one-sample and two-sample API.
- [detectors-and-ebh.md](./detectors-and-ebh.md) for drift detection after deployment and for testing many models at once.
- [../examples/README.md](../examples/README.md) for every runnable example with its output.
