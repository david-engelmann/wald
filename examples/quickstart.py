"""30-second quickstart for `ville`."""

from __future__ import annotations

from ville import EProcess, ResettingEProcess


def main() -> None:
    auditor = EProcess(null_mean=0.15, alpha=0.05, side="greater", strategy="ons", cs_grid_size=200)
    stream = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]

    for x in stream:
        st = auditor.update(x)
        print(
            f"t={st.n:>2d} x={x:.1f} -> M_t={st.e_value:>7.3f} "
            f"95% CS=[{st.ci_low:.3f}, {st.ci_high:.3f}] rejected={st.rejected}"
        )

    detector = ResettingEProcess(null_mean=0.15, threshold=20.0, side="greater", strategy="ons")
    for x in [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]:
        det = detector.update(x)
        print(f"detector n={det.n} W_t={det.wealth:.3f} alarm={det.alarm}")


if __name__ == "__main__":
    main()
