"""Paired A/B test and e-BH multiple testing, the Python port of the Rust ab_and_ebh example.

A candidate agent passes more paired tasks than the baseline. The two-sample
e-process tests E[B - A] <= 0 and reports a confidence sequence for the lift.
Then e-BH picks which of five e-values to call discoveries at a 5 percent
false discovery rate.
"""

from __future__ import annotations

from wald import TwoSampleEProcess, ebh_discoveries


def main() -> None:
    ab = TwoSampleEProcess(null_margin=0.0, alpha=0.05, side="greater", strategy="ons", cs_grid_size=200)
    pairs = [(0.0, 1.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0), (0.0, 1.0)]
    for _ in range(6):
        st = ab.update_batch(pairs)
        print(
            f"pairs={st.n:>2} e_value={st.e_value:>8.3f} "
            f"lift CI=[{st.ci_low:.3f}, {st.ci_high:.3f}] rejected={st.rejected}"
        )
        if st.rejected:
            break

    found = ebh_discoveries([120.0, 3.0, 45.0, 0.8, 250.0], alpha=0.05)
    print(f"e-BH discoveries at alpha 0.05: {found}")


if __name__ == "__main__":
    main()
