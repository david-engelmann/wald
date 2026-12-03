"""SLA mode, stopping at the first rejection, the Shiryaev-Roberts detector, and a mid-stream snapshot.

The Python port of the Rust sla_and_snapshots example.
"""

from __future__ import annotations

from wald import EProcess, ShiryaevRobertsDetector


def main() -> None:
    stream = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]

    with_cs = EProcess(null_mean=0.15, alpha=0.05, side="greater", strategy="ons", cs_grid_size=200)
    sla = EProcess(null_mean=0.15, alpha=0.05, side="greater", strategy="ons", cs_grid_size=0)
    a = with_cs.update_batch(stream)
    b = sla.update_batch(stream)
    print(f"with CS: e_value={a.e_value:.3f} CI=[{a.ci_low:.3f}, {a.ci_high:.3f}]")
    print(f"SLA:     e_value={b.e_value:.3f} CI=[{b.ci_low:.3f}, {b.ci_high:.3f}]")
    print(f"same e-value = {a.e_value == b.e_value}")

    early = EProcess(null_mean=0.15, alpha=0.05, side="greater", strategy="ons", cs_grid_size=200)
    st = early.update_until_reject(stream)
    print(f"update_until_reject: stopped after n={st.n} of {len(stream)} rejected={st.rejected}")

    sr = ShiryaevRobertsDetector(null_mean=0.15, threshold=20.0, side="greater", strategy="ons")
    for obs in [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]:
        d = sr.update(obs)
        print(f"shiryaev-roberts n={d.n} statistic={d.e_value:.3f} alarm={d.alarm}")

    live = EProcess(null_mean=0.15, alpha=0.05, side="greater", strategy="ons", cs_grid_size=200)
    live.update_batch(stream[:6])
    data = live.to_bytes()
    restored = EProcess.from_bytes(data)
    x = live.update_batch(stream[6:])
    y = restored.update_batch(stream[6:])
    same = (x.n, x.e_value, x.max_e_value, x.rejected, x.ci_low, x.ci_high) == (
        y.n,
        y.e_value,
        y.max_e_value,
        y.rejected,
        y.ci_low,
        y.ci_high,
    )
    print(f"snapshot of {len(data)} bytes after 6 observations; restored run matches = {same}")


if __name__ == "__main__":
    main()
