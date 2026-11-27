from __future__ import annotations

import math
from typing import Literal
import pytest

import ville
from ville import EProcess, ResettingEProcess


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (x ^ (x >> 31)) & 0xFFFFFFFFFFFFFFFF


def uniform(seed: int) -> float:
    return (splitmix64(seed) >> 11) / float(1 << 53)


def bernoulli_stream(p: float, length: int, base_seed: int) -> list[float]:
    return [1.0 if uniform(base_seed + i) < p else 0.0 for i in range(length)]


def test_monte_carlo_null_anytime_false_rejection_rate() -> None:
    mu_0 = 0.15
    alpha = 0.05
    n_streams = 2_000
    horizon = 300
    false_rejections = 0

    for s in range(n_streams):
        stream = bernoulli_stream(mu_0, horizon, s * 1_000 + 17)
        proc = EProcess(null_mean=mu_0, alpha=alpha, side="greater", strategy="ons", cs_grid_size=4)
        st = proc.update_batch(stream)
        if st.rejected:
            false_rejections += 1

    empirical_type_i = false_rejections / n_streams
    # Ville's inequality guarantees P_{H_0}(exists t: M_t >= 1/alpha) <= alpha.
    assert empirical_type_i <= alpha + 0.012, f"Type-I rate {empirical_type_i:.4f} > {alpha}"


@pytest.mark.parametrize("strategy", ["ons", "kelly", "mixture"])
def test_strict_predictability_of_bets(strategy: Literal["ons", "kelly", "mixture"]) -> None:
    history = [0.0, 1.0, 0.3, 0.9, 0.2, 0.8, 0.7]
    mu_0 = 0.25

    ref = EProcess(null_mean=mu_0, alpha=0.05, side="greater", strategy=strategy, cs_grid_size=20)
    st_before = ref.update_batch(history)
    lam_before, neg_before = ref.predictable_bets()
    assert lam_before is not None and neg_before is None
    assert 0.0 <= lam_before <= 0.75 / mu_0

    # Feeding distinct X_t values after identical history must apply the exact same predictable bet lambda_t.
    for x_t in [0.0, 0.1, 0.5, 0.9, 1.0]:
        proc = EProcess(null_mean=mu_0, alpha=0.05, side="greater", strategy=strategy, cs_grid_size=20)
        st_hist = proc.update_batch(history)
        assert math.isclose(st_hist.log_wealth, st_before.log_wealth, rel_tol=0.0, abs_tol=1e-15)
        assert proc.predictable_bets()[0] == lam_before

        st_after = proc.update(x_t)
        wealth_ratio = math.exp(st_after.log_wealth - st_before.log_wealth)
        implied_bet = (wealth_ratio - 1.0) / (x_t - mu_0)
        assert math.isclose(implied_bet, lam_before, rel_tol=1e-12, abs_tol=1e-12)


def test_confidence_sequence_simultaneous_coverage() -> None:
    true_mu = 0.30
    alpha = 0.05
    n_streams = 300
    horizon = 300
    covered_all_steps = 0

    for s in range(n_streams):
        proc = EProcess(null_mean=0.50, alpha=alpha, side="two_sided", strategy="ons", cs_grid_size=200)
        stream = bernoulli_stream(true_mu, horizon, 5_000_000 + s * 500)
        ok = True
        for x in stream:
            st = proc.update(x)
            if not (st.ci_low - 1e-12 <= true_mu <= st.ci_high + 1e-12):
                ok = False
                break
        if ok:
            covered_all_steps += 1

    coverage = covered_all_steps / n_streams
    assert coverage >= (1.0 - alpha) - 0.025, f"Simultaneous CS coverage {coverage:.4f} too low"


def test_resetting_eprocess_detects_regime_shift_rapidly() -> None:
    # Shift from mu = 0.10 to mu = 0.35 at t = 150 against null_mean = 0.15
    delays: list[int] = []
    false_alarms_pre_shift = 0
    n_trials = 100

    for trial in range(n_trials):
        det = ResettingEProcess(null_mean=0.15, threshold=20.0, side="greater", strategy="ons")
        pre = bernoulli_stream(0.10, 150, 9_000_000 + trial * 1_000)
        post = bernoulli_stream(0.35, 150, 9_500_000 + trial * 1_000)

        pre_alarm = False
        for x in pre:
            if det.update(x).alarm:
                pre_alarm = True
                break
        if pre_alarm:
            false_alarms_pre_shift += 1
            det.reset()
            assert det.n == 0

        for idx, x in enumerate(post, start=1):
            st = det.update(x)
            if st.alarm:
                delays.append(idx)
                break

    assert false_alarms_pre_shift <= 5
    assert len(delays) >= 90
    mean_delay = sum(delays) / len(delays)
    assert mean_delay < 45.0


def test_batch_parity_and_lower_two_sided_alternatives() -> None:
    xs = bernoulli_stream(0.05, 120, 777)

    p1 = EProcess(null_mean=0.25, alpha=0.05, side="less", strategy="kelly", cs_grid_size=100)
    p2 = EProcess(null_mean=0.25, alpha=0.05, side="less", strategy="kelly", cs_grid_size=100)

    last = None
    for x in xs:
        last = p1.update(x)
    batch = p2.update_batch(xs)
    assert last is not None
    assert last.n == batch.n == 120
    assert math.isclose(last.log_wealth, batch.log_wealth, rel_tol=0.0, abs_tol=1e-14)
    assert last.rejected is True and batch.rejected is True
    assert batch.ci_high < 0.20


def test_validation_errors_mapped_to_value_error() -> None:
    for bad_mu in [0.0, 1.0, -0.1, 1.2, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            EProcess(null_mean=bad_mu)
    for bad_alpha in [0.0, 1.0, -0.05, float("nan")]:
        with pytest.raises(ValueError):
            EProcess(null_mean=0.5, alpha=bad_alpha)
    with pytest.raises(ValueError):
        EProcess(null_mean=0.5, side="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EProcess(null_mean=0.5, strategy="martingale")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        EProcess(null_mean=0.5, cs_grid_size=1)
    with pytest.raises(ValueError):
        ResettingEProcess(null_mean=0.5, threshold=1.0)

    proc = EProcess(null_mean=0.5)
    for bad_x in [-0.001, 1.001, float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(ValueError):
            proc.update(bad_x)

    # Atomic batch validation: invalid element does not mutate state
    assert proc.n == 0
    with pytest.raises(ValueError):
        proc.update_batch([0.2, 0.4, 1.5, 0.3])
    assert proc.n == 0


def test_boundary_zero_one_streams_and_two_sided_detector() -> None:
    p_zeros = EProcess(null_mean=0.5, alpha=0.05, side="less", strategy="ons")
    st_empty = p_zeros.update_batch([])
    assert st_empty.n == 0 and st_empty.ci_low == 0.0 and st_empty.ci_high == 1.0

    st_z = p_zeros.update_batch([0.0] * 25)
    assert st_z.ci_low == 0.0
    assert st_z.ci_high < 0.20
    assert st_z.rejected is True

    p_ones = EProcess(null_mean=0.5, alpha=0.05, side="greater", strategy="mixture")
    st_o = p_ones.update_batch([1.0] * 25)
    assert st_o.ci_high == 1.0
    assert st_o.ci_low >= 0.75
    assert st_o.rejected is True

    # Exact reflection symmetry of mixture confidence sequence under X -> 1 - X
    p_mix_zeros = EProcess(null_mean=0.5, alpha=0.05, side="less", strategy="mixture")
    st_mz = p_mix_zeros.update_batch([0.0] * 25)
    assert math.isclose(st_mz.ci_high, 1.0 - st_o.ci_low, rel_tol=0.0, abs_tol=1e-12)

    det2 = ResettingEProcess(null_mean=0.5, threshold=20.0, side="two_sided", strategy="kelly")
    last_det = det2.update(0.0)
    for _ in range(30):
        last_det = det2.update(0.0)
    assert last_det.alarm is True
    assert "DetectorStatus(" in repr(last_det)


def test_public_exports() -> None:
    assert set(ville.__all__) == {
        "AuditStatus",
        "DetectorStatus",
        "EProcess",
        "ResettingEProcess",
    }
