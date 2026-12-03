"""Merge e-values and audit a long stream lazily, the Python port of the Rust merge_and_lazy example."""

from __future__ import annotations

from wald import EProcess, LazyEProcess, merge_e_values


def main() -> None:
    # Three auditors watched the same model on different suites.
    e_values = [4.0, 30.0, 0.5]
    average = merge_e_values(e_values, rule="average")
    product = merge_e_values(e_values, rule="product")
    print(f"average merge = {average:.3f} (valid under any dependence)")
    print(f"product merge = {product:.3f} (valid only if independent)")

    # The same stream through an eager and a lazy auditor.
    stream = [1.0 if i % 4 == 0 else 0.0 for i in range(2000)]
    eager = EProcess(null_mean=0.15, alpha=0.05, side="greater", strategy="ons", cs_grid_size=500)
    lazy = LazyEProcess(null_mean=0.15, alpha=0.05, side="greater", strategy="ons", cs_grid_size=500)
    eager_status = eager.update_batch(stream)
    lazy.update_batch(stream)
    print(f"lazy buffered observations = {lazy.pending_observations}")
    lazy_status = lazy.status()
    print(f"eager CI=[{eager_status.ci_low:.4f}, {eager_status.ci_high:.4f}] rejected={eager_status.rejected}")
    print(f"lazy  CI=[{lazy_status.ci_low:.4f}, {lazy_status.ci_high:.4f}] rejected={lazy_status.rejected}")
    print(f"lazy buffered after status = {lazy.pending_observations}")
    identical = eager_status.ci_low == lazy_status.ci_low and eager_status.ci_high == lazy_status.ci_high
    print(f"intervals identical = {identical}")


if __name__ == "__main__":
    main()
