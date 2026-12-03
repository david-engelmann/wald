"""The three betting strategies on the same failure streams.

The Python port of the Rust strategies example.
"""

from __future__ import annotations

from typing import Literal

from wald import EProcess

MASK = 0xFFFFFFFFFFFFFFFF


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return (x ^ (x >> 31)) & MASK


def stream(rate: float, seed: int, length: int) -> list[float]:
    return [1.0 if (splitmix64(seed + t) >> 11) / float(1 << 53) < rate else 0.0 for t in range(length)]


def main() -> None:
    for rate, seed in [(0.30, 1_000), (0.20, 2_000)]:
        xs = stream(rate, seed, 300)
        print(f"true rate {rate:.2f}: {int(sum(xs))} failures in {len(xs)} rollouts")
        strategies: list[tuple[str, Literal["ons", "kelly", "mixture"]]] = [
            ("Ons", "ons"),
            ("Kelly", "kelly"),
            ("Mixture", "mixture"),
        ]
        for name, strategy in strategies:
            auditor = EProcess(null_mean=0.15, alpha=0.05, side="greater", strategy=strategy, cs_grid_size=0)
            first_reject: int | None = None
            for n, x in enumerate(xs, start=1):
                if auditor.update(x).rejected and first_reject is None:
                    first_reject = n
            end = auditor.status()
            first = "never" if first_reject is None else str(first_reject)
            print(f"  {name:<8} first rejects at rollout {first:>5}   e-value after 300 = {end.e_value:.3e}")


if __name__ == "__main__":
    main()
