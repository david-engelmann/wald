"""Reproducible sequential early-stopping benchmark for `wald`.

Evaluates 41 simulated models with failure rates spanning 8% to 65% against a
15% maximum tolerable failure threshold (`H_0: p <= 0.15`, `alpha = 0.05`,
maximum budget `N = 200` per model), replicated across 25 deterministic seeds
(1,025 model audits total), plus a 1,000-trial boundary null audit at p = 15%.
"""

from __future__ import annotations

import math
import time
from wald import EProcess, LazyEProcess


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def uniform(seed: int) -> float:
    return (splitmix64(seed) >> 11) / float(1 << 53)


def one_sided_z_reject(sum_x: float, n: int, mu_0: float, z_crit: float = 1.6448536269514722) -> bool:
    se = math.sqrt(mu_0 * (1.0 - mu_0) / n)
    return ((sum_x / n) - mu_0) / se >= z_crit


def main() -> None:
    t_wall0 = time.perf_counter()
    mu_0 = 0.15
    alpha = 0.05
    max_n = 200
    n_models = 41
    n_reps = 25
    rates = [0.08 + i * ((0.65 - 0.08) / (n_models - 1)) for i in range(n_models)]

    # Pre-generate deterministic streams outside timed auditor section
    sweep_streams: list[tuple[bool, list[float]]] = []
    for rep in range(n_reps):
        for m_idx, p_true in enumerate(rates):
            base_seed = (rep * 100_000) + (m_idx * 1_000) + 1
            xs = [1.0 if uniform(base_seed + t) < p_true else 0.0 for t in range(max_n)]
            sweep_streams.append((p_true > mu_0, xs))

    boundary_trials = 1_000
    boundary_streams: list[list[float]] = [
        [1.0 if uniform(80_000_000 + b * 500 + t) < mu_0 else 0.0 for t in range(max_n)]
        for b in range(boundary_trials)
    ]

    fixed_samples = 0
    fixed_correct = 0
    fixed_null_rejects = 0
    fixed_null_total = 0

    peek_samples = 0
    peek_correct = 0
    peek_null_rejects = 0

    wald_samples = 0
    wald_correct = 0
    wald_null_rejects = 0

    lib_s = 0.0
    for is_bad, xs in sweep_streams:
        # 1. Fixed-N = 200 evaluation
        fixed_samples += max_n
        rej_fixed = one_sided_z_reject(sum(xs), max_n, mu_0)
        if rej_fixed == is_bad:
            fixed_correct += 1
        if not is_bad:
            fixed_null_total += 1
            if rej_fixed:
                fixed_null_rejects += 1

        # 2. Naive sequential z-peeking (starts after 10 samples)
        run_sum = 0.0
        rej_peek = False
        used_peek = max_n
        for idx, x in enumerate(xs, start=1):
            run_sum += x
            if idx >= 10 and one_sided_z_reject(run_sum, idx, mu_0):
                rej_peek = True
                used_peek = idx
                break
        peek_samples += used_peek
        if rej_peek == is_bad:
            peek_correct += 1
        if not is_bad and rej_peek:
            peek_null_rejects += 1

        # 3. wald anytime-valid ONS e-process with dead-grid pruning & early halt
        t_lib = time.perf_counter()
        proc = EProcess(null_mean=mu_0, alpha=alpha, side="greater", strategy="ons", cs_grid_size=20)
        st = proc.update_until_reject(xs)
        lib_s += time.perf_counter() - t_lib
        rej_wald = st.rejected
        used_wald = st.n if rej_wald else max_n
        wald_samples += used_wald
        if rej_wald == is_bad:
            wald_correct += 1
        if not is_bad and rej_wald:
            wald_null_rejects += 1

    # Boundary Type-I error check directly at p = mu_0 = 0.15 across 1,000 streams of length 200
    fixed_b_fp = 0
    peek_b_fp = 0
    wald_b_fp = 0
    for xs in boundary_streams:
        if one_sided_z_reject(sum(xs), max_n, mu_0):
            fixed_b_fp += 1
        s = 0.0
        for idx, x in enumerate(xs, start=1):
            s += x
            if idx >= 10 and one_sided_z_reject(s, idx, mu_0):
                peek_b_fp += 1
                break
        t_lib = time.perf_counter()
        proc = EProcess(null_mean=mu_0, alpha=alpha, side="greater", strategy="ons", cs_grid_size=4)
        rej_b = proc.update_until_reject(xs).rejected
        lib_s += time.perf_counter() - t_lib
        if rej_b:
            wald_b_fp += 1

    elapsed_ms = lib_s * 1000.0
    wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    total_evals = n_models * n_reps

    print("wald Sequential Early-Stopping Benchmark (41 models x 25 reps, H0: p <= 0.15, alpha = 0.05)")
    print(f"Runtime: {elapsed_ms:.2f} ms")
    print(f"Wall time: {wall_ms:.2f} ms (incl. baselines & data generation)")
    print("-" * 86)
    print(
        f"{'Auditor':<24} {'Total Samples':>14} {'Samples/Sweep':>14} {'Accuracy':>11} {'Null FP':>10} {'p=0.15 FP':>10}"
    )
    print("-" * 86)
    print(
        f"{'Fixed N = 200':<24} "
        f"{fixed_samples:>14d} "
        f"{fixed_samples / n_reps:>14.1f} "
        f"{100.0 * fixed_correct / total_evals:>10.2f}% "
        f"{100.0 * fixed_null_rejects / fixed_null_total:>9.2f}% "
        f"{100.0 * fixed_b_fp / boundary_trials:>9.2f}%"
    )
    print(
        f"{'Naive z-peeking':<24} "
        f"{peek_samples:>14d} "
        f"{peek_samples / n_reps:>14.1f} "
        f"{100.0 * peek_correct / total_evals:>10.2f}% "
        f"{100.0 * peek_null_rejects / fixed_null_total:>9.2f}% "
        f"{100.0 * peek_b_fp / boundary_trials:>9.2f}%"
    )
    print(
        f"{'wald (ONS e-process)':<24} "
        f"{wald_samples:>14d} "
        f"{wald_samples / n_reps:>14.1f} "
        f"{100.0 * wald_correct / total_evals:>10.2f}% "
        f"{100.0 * wald_null_rejects / fixed_null_total:>9.2f}% "
        f"{100.0 * wald_b_fp / boundary_trials:>9.2f}%"
    )
    print("-" * 86)
    savings = 100.0 * (1.0 - wald_samples / fixed_samples)
    print(f"Sample reduction vs Fixed N=200: {savings:.2f}%")

    # Lazy confidence-sequence leg (0.4.0): a 20,000-observation stream
    # over a 500-point grid. The eager process pays the grid cost on
    # every update; the lazy process pays nothing until the first
    # status call folds the whole buffer at once. Both end with the
    # identical interval; the fold line shows the deferred cost is the
    # same work, paid once instead of per observation.
    stream = [uniform(777_000 + i) for i in range(20_000)]
    t0 = time.perf_counter()
    eager = EProcess(0.5, 0.05, "two_sided", "ons", 500)
    eager_status = eager.update_batch(stream)
    eager_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    lazy = LazyEProcess(0.5, 0.05, "two_sided", "ons", 500)
    lazy.update_batch(stream)
    lazy_update_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    lazy_status = lazy.status()
    lazy_fold_ms = (time.perf_counter() - t0) * 1000.0
    assert (lazy_status.ci_low, lazy_status.ci_high) == (
        eager_status.ci_low,
        eager_status.ci_high,
    )
    print(
        f"Lazy CS leg (20,000 obs, grid 500): eager updates {eager_ms:.2f} ms; "
        f"lazy updates {lazy_update_ms:.2f} ms; one-time fold {lazy_fold_ms:.2f} ms; "
        "intervals identical"
    )


if __name__ == "__main__":
    main()
