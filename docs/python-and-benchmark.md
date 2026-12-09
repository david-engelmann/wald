# Python setup and benchmark

## Install

```sh
pip install wald-ai   # Python 3.9+ (imports as `import wald`)
```

## Build the extension

From a clone, with Python 3.9 or later and a Rust toolchain:

```bash
python3 -m venv .venv
./.venv/bin/pip install maturin
./.venv/bin/maturin develop --release --manifest-path crates/wald-py/Cargo.toml
./.venv/bin/python examples/quickstart.py
```

The last command prints the same numbers as the Rust quickstart, with Python labels:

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

In Python, `side` and `strategy` are strings (`"greater"`, `"less"`, `"two_sided"` and `"ons"`, `"kelly"`, `"mixture"`), and the objects pickle.

## Reproduce the benchmark

```bash
./.venv/bin/python benchmarks/bench_early_stopping.py
```

The script audits 41 simulated models with failure rates from 8 to 65 percent across 25 seeds, plus a 1,000-trial boundary null at exactly 0.15. It compares three auditors.

| Auditor | Rule |
| :--- | :--- |
| Fixed N = 200 | Run all 200 rollouts, then run one one-sided z-test |
| Naive z-peeking | From the tenth rollout on, run a one-sided z-test after every rollout and stop at the first rejection |
| wald (ONS e-process) | Stop when the e-value reaches 1/alpha |

The table and the sample-reduction line are deterministic and should match the README exactly. The runtime and wall time lines depend on the machine. [benchmarks/results/latest.json](../benchmarks/results/latest.json) records the machine, toolchain, and raw runs.

## Regenerate the demo images

`assets/quickstart-demo.svg` and `assets/demo.svg` are real terminal runs, rendered by [demo/capture.py](./demo/capture.py). The script runs a command, takes its standard output exactly as printed, and writes an SVG, so nothing in either image is typed by hand. It uses only the Python standard library. From the repository root, the quickstart image:

```bash
python3 docs/demo/capture.py --out assets/quickstart-demo.svg --title "wald quickstart" --shown-command "cargo run -p wald --example quickstart" -- cargo run -q -p wald --example quickstart
```

After the Python setup, the benchmark image:

```bash
./.venv/bin/python docs/demo/capture.py --out assets/demo.svg --title "wald sequential early-stopping benchmark" --shown-command "python benchmarks/bench_early_stopping.py" -- ./.venv/bin/python benchmarks/bench_early_stopping.py
```

The timing lines in the image depend on the machine. The table and the sample-reduction line are deterministic.
