"""Why checking after every observation breaks a z-test but not an e-process.

The Python port of the Rust peeking example. 1,000 streams of 200 rollouts
with a true failure rate of exactly 0.15, so every rejection of
H0: p <= 0.15 is a false alarm.
"""

from __future__ import annotations

import math

from wald import EProcess

MASK = 0xFFFFFFFFFFFFFFFF


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return (x ^ (x >> 31)) & MASK


def uniform(seed: int) -> float:
    return (splitmix64(seed) >> 11) / float(1 << 53)


def z_rejects(total: float, n: int, mu_0: float) -> bool:
    se = math.sqrt(mu_0 * (1.0 - mu_0) / n)
    return ((total / n) - mu_0) / se >= 1.6448536269514722


def main() -> None:
    mu_0, alpha, max_n, trials = 0.15, 0.05, 200, 1_000
    fixed = peek = eproc = 0
    peek_stop_times: list[int] = []
    for b in range(trials):
        xs = [1.0 if uniform(80_000_000 + b * 500 + t) < mu_0 else 0.0 for t in range(max_n)]
        if z_rejects(sum(xs), max_n, mu_0):
            fixed += 1
        running = 0.0
        for n, x in enumerate(xs, start=1):
            running += x
            if n >= 10 and z_rejects(running, n, mu_0):
                peek += 1
                peek_stop_times.append(n)
                break
        auditor = EProcess(null_mean=mu_0, alpha=alpha, side="greater", strategy="ons", cs_grid_size=0)
        if auditor.update_until_reject(xs).rejected:
            eproc += 1

    print(f"{trials} streams of {max_n} rollouts, true failure rate 0.15, H0: p <= 0.15, alpha {alpha}")
    for label, k in [
        ("z-test once at n=200", fixed),
        ("z-test after every rollout", peek),
        ("e-process after every rollout", eproc),
    ]:
        print(f"{label:<30} {k:>4} false alarms ({100.0 * k / trials:.2f}%)")
    peek_stop_times.sort()
    if peek_stop_times:
        print(f"at least half of the peeking false alarms fired by rollout {peek_stop_times[len(peek_stop_times) // 2]}")


if __name__ == "__main__":
    main()
