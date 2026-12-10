from __future__ import annotations

import math
import pickle
import random
from pathlib import Path
from typing import Literal
import pytest

import wald
from wald import (
    EProcess,
    LazyEProcess,
    ResettingEProcess,
    ShiryaevRobertsDetector,
    TwoSampleEProcess,
    ebh_discoveries,
    merge_e_values,
)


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
        st = proc.update_until_reject(stream)
        if st.rejected:
            false_rejections += 1

    empirical_type_i = false_rejections / n_streams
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

    for x_t in [0.0, 0.1, 0.5, 0.9, 1.0]:
        proc = EProcess(null_mean=mu_0, alpha=0.05, side="greater", strategy=strategy, cs_grid_size=20)
        st_hist = proc.update_batch(history)
        assert math.isclose(st_hist.log_wealth, st_before.log_wealth, rel_tol=0.0, abs_tol=1e-15)
        assert proc.predictable_bets()[0] == lam_before

        st_after = proc.update(x_t)
        wealth_ratio = math.exp(st_after.log_wealth - st_before.log_wealth)
        implied_bet = (wealth_ratio - 1.0) / (x_t - mu_0)
        assert math.isclose(implied_bet, lam_before, rel_tol=1e-12, abs_tol=1e-12)


def test_confidence_sequence_simultaneous_coverage_and_monotonicity() -> None:
    true_mu = 0.30
    alpha = 0.05
    n_streams = 300
    horizon = 300
    covered_all_steps = 0

    for s in range(n_streams):
        proc = EProcess(null_mean=0.50, alpha=alpha, side="two_sided", strategy="ons", cs_grid_size=200)
        stream = bernoulli_stream(true_mu, horizon, 5_000_000 + s * 500)
        ok = True
        prev_low, prev_high = 0.0, 1.0
        for x in stream:
            st = proc.update(x)
            assert st.ci_low >= prev_low - 1e-15
            assert st.ci_high <= prev_high + 1e-15
            prev_low, prev_high = st.ci_low, st.ci_high
            if not (st.ci_low - 1e-12 <= true_mu <= st.ci_high + 1e-12):
                ok = False
                break
        if ok:
            covered_all_steps += 1

    coverage = covered_all_steps / n_streams
    assert coverage >= (1.0 - alpha) - 0.025, f"Simultaneous CS coverage {coverage:.4f} too low"


def test_resetting_and_shiryaev_roberts_detect_regime_shift() -> None:
    delays: list[int] = []
    sr_delays: list[int] = []
    false_alarms_pre_shift = 0
    n_trials = 100

    for trial in range(n_trials):
        det = ResettingEProcess(null_mean=0.15, threshold=20.0, side="greater", strategy="ons")
        sr = ShiryaevRobertsDetector(null_mean=0.15, threshold=500.0, side="greater", strategy="ons")
        pre = bernoulli_stream(0.10, 150, 9_000_000 + trial * 1_000)
        post = bernoulli_stream(0.35, 150, 9_500_000 + trial * 1_000)

        pre_alarm = False
        for x in pre:
            sr.update(x)
            if det.update(x).alarm:
                pre_alarm = True
                break
        if pre_alarm:
            false_alarms_pre_shift += 1
            det.reset()
            sr.reset()
            assert det.n == 0 and sr.n == 0

        got_det = False
        got_sr = False
        for idx, x in enumerate(post, start=1):
            if not got_det and det.update(x).alarm:
                delays.append(idx)
                got_det = True
            if not got_sr and sr.update(x).alarm:
                sr_delays.append(idx)
                got_sr = True
            if got_det and got_sr:
                break

    assert false_alarms_pre_shift <= 5
    assert len(delays) >= 90 and len(sr_delays) >= 90
    assert (sum(delays) / len(delays)) < 45.0


def test_two_sample_ab_eprocess_and_ebh_fdr() -> None:
    # Null A/B: both models have 0.25 success rate
    false_pos = 0
    for s in range(300):
        ab = TwoSampleEProcess(null_margin=0.0, alpha=0.05, side="greater", strategy="ons", cs_grid_size=40)
        a_xs = bernoulli_stream(0.25, 120, 30_000_000 + s * 400)
        b_xs = bernoulli_stream(0.25, 120, 30_000_200 + s * 400)
        if ab.update_batch(list(zip(a_xs, b_xs))).rejected:
            false_pos += 1
    assert false_pos / 300 <= 0.065

    # Superior Candidate B (0.65 vs 0.25)
    ab_win = TwoSampleEProcess(null_margin=0.0, alpha=0.05, side="greater", strategy="ons", cs_grid_size=100)
    st_win = ab_win.update_batch(
        list(zip(bernoulli_stream(0.25, 80, 111), bernoulli_stream(0.65, 80, 222)))
    )
    assert st_win.rejected is True
    assert st_win.ci_low > 0.05

    # e-BH discoveries at alpha = 0.05 across K = 5 correlated monitors
    # Sorted: 120.0 (rank 1 -> 1*0.05*120=6>=5), 55.0 (rank 2 -> 2*0.05*55=5.5>=5),
    # 34.0 (rank 3 -> 3*0.05*34=5.1>=5), 10.0 (rank 4 -> 2.0<5), 0.3
    hits = ebh_discoveries([0.3, 55.0, 10.0, 120.0, 34.0], alpha=0.05)
    assert hits == [1, 3, 4]
    assert ebh_discoveries([], alpha=0.05) == []


def test_pickle_and_snapshot_roundtrips() -> None:
    p = EProcess(null_mean=0.2, alpha=0.05, side="two_sided", strategy="mixture", cs_grid_size=50)
    p.update_batch([0.0, 1.0, 0.5, 1.0, 1.0])
    p_restored = pickle.loads(pickle.dumps(p))
    assert math.isclose(p.update(0.8).log_wealth, p_restored.update(0.8).log_wealth, abs_tol=1e-15)

    ab = TwoSampleEProcess(null_margin=0.05, alpha=0.05)
    ab.update(0.1, 0.9)
    ab2 = pickle.loads(pickle.dumps(ab))
    assert math.isclose(ab.update(0.2, 0.8).log_wealth, ab2.update(0.2, 0.8).log_wealth, abs_tol=1e-15)

    # Zero-allocation pure sequential test mode (cs_grid_size=0)
    fast_p = EProcess(null_mean=0.15, alpha=0.05, cs_grid_size=0)
    st_fast = fast_p.update_batch([0.4, 0.9, 1.0, 0.8, 1.0])
    assert st_fast.ci_low == 0.0 and st_fast.ci_high == 1.0
    fast_restored = pickle.loads(pickle.dumps(fast_p))
    assert math.isclose(fast_p.status().log_wealth, fast_restored.status().log_wealth, abs_tol=1e-15)

    with pytest.raises(ValueError):
        EProcess.from_bytes(b"corrupted")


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
    for bad_margin in [-1.0, 1.0, -1.5, float("nan")]:
        with pytest.raises(ValueError):
            TwoSampleEProcess(null_margin=bad_margin)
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
    with pytest.raises(ValueError):
        ebh_discoveries([1.0, -0.1], alpha=0.05)

    proc = EProcess(null_mean=0.5)
    for bad_x in [-0.001, 1.001, float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(ValueError):
            proc.update(bad_x)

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
    assert set(wald.__all__) == {
        "AuditStatus",
        "DetectorStatus",
        "EProcess",
        "LazyEProcess",
        "ResettingEProcess",
        "ShiryaevRobertsDetector",
        "TwoSampleEProcess",
        "ebh_discoveries",
        "merge_e_values",
    }


def test_type_i_spot_and_power_python() -> None:
    # Null stream at exactly mu0: e-value should stay modest.
    ep = wald.EProcess(0.5, 0.05, "greater", "mixture", 0)
    rng = random.Random(7)
    rejected = False
    for _ in range(200):
        st = ep.update(1.0 if rng.random() < 0.5 else 0.0)
        rejected = rejected or st.rejected
    assert not rejected
    # Strong alternative: certain rejection well before 500 ones.
    ep2 = wald.EProcess(0.4, 0.05, "greater", "kelly", 0)
    st2 = ep2.update_until_reject([1.0] * 500)
    assert st2.rejected and st2.n < 500


def test_ebh_python() -> None:
    assert wald.ebh_discoveries([100.0, 50.0, 3.0, 1.0, 0.5], 0.05) == [0, 1]
    assert wald.ebh_discoveries([0.1, 0.2], 0.05) == []
    assert wald.ebh_discoveries([], 0.05) == []


def test_grid_invariance_python() -> None:
    stream = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0] * 6
    results = []
    for grid in (0, 2, 50):
        ep = wald.EProcess(0.4, 0.05, "two_sided", "ons", grid)
        st = ep.update_batch(stream)
        results.append((st.e_value, st.log_wealth, st.rejected))
    assert results[0] == results[1] == results[2]


def test_snapshot_continue_python() -> None:
    stream = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0] * 10
    whole = wald.EProcess(0.45, 0.05, "two_sided", "mixture", 32)
    want = whole.update_batch(stream)
    split = wald.EProcess(0.45, 0.05, "two_sided", "mixture", 32)
    split.update_batch(stream[:40])
    restored = wald.EProcess.from_bytes(split.to_bytes())
    got = restored.update_batch(stream[40:])
    assert got.e_value == want.e_value
    assert got.ci_low == want.ci_low and got.ci_high == want.ci_high


def test_merge_e_values_python() -> None:
    assert merge_e_values([2.0, 4.0, 9.0]) == 5.0
    assert merge_e_values([2.0, 4.0, 9.0], "average") == 5.0
    assert abs(merge_e_values([2.0, 4.0, 9.0], "product") - 72.0) < 1e-9
    assert merge_e_values([0.0, 5.0], "product") == 0.0
    with pytest.raises(ValueError):
        merge_e_values([], "average")
    with pytest.raises(ValueError):
        merge_e_values([1.0, -1.0], "product")
    with pytest.raises(ValueError):
        merge_e_values([1.0], "median")  # type: ignore[arg-type]


def test_lazy_eprocess_matches_eager_python() -> None:
    stream = [uniform(9000 + i) for i in range(300)]
    eager = EProcess(0.5, 0.05, "two_sided", "kelly", 64)
    lazy = LazyEProcess(0.5, 0.05, "two_sided", "kelly", 64)
    for chunk_start in range(0, 300, 60):
        chunk = stream[chunk_start : chunk_start + 60]
        lazy.update_batch(chunk)
        assert lazy.pending_observations == 60
        want = eager.update_batch(chunk)
        got = lazy.status()
        assert lazy.pending_observations == 0
        assert got.n == want.n
        assert got.e_value == want.e_value
        assert got.max_e_value == want.max_e_value
        assert got.rejected == want.rejected
        assert got.ci_low == want.ci_low and got.ci_high == want.ci_high
        assert lazy.ci() == (want.ci_low, want.ci_high)


def test_lazy_pickle_roundtrip_with_pending() -> None:
    lazy = LazyEProcess(0.5, 0.05, "greater", "ons", 32)
    lazy.update_batch([uniform(4242 + i) for i in range(25)])
    assert lazy.pending_observations == 25
    restored = pickle.loads(pickle.dumps(lazy))
    assert restored.pending_observations == 25
    assert restored.status().e_value == lazy.status().e_value
    assert restored.status().ci_low == lazy.status().ci_low

def test_version_and_repr() -> None:
    import wald
    assert wald.__version__ == "0.5.1"
    assert "EProcess(" in repr(wald.EProcess(0.5))
    assert "LazyEProcess(" in repr(wald.LazyEProcess(0.5))
    assert "TwoSampleEProcess(" in repr(wald.TwoSampleEProcess())
    assert "ResettingEProcess(" in repr(wald.ResettingEProcess(0.5))
    assert "ShiryaevRobertsDetector(" in repr(wald.ShiryaevRobertsDetector(0.5))


def test_cli_jsonl_exit_codes(tmp_path: Path) -> None:
    from wald import cli
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"pass": false}\n' * 25, encoding="utf-8")
    assert cli.main(["--null-rate", "0.15", "--alpha", "0.05", str(bad)]) == 2
    good = tmp_path / "good.jsonl"
    good.write_text('{"pass": true}\n' * 80, encoding="utf-8")
    assert cli.main(["--null-rate", "0.15", "--alt-rate", "0.30", str(good)]) == 0
    short = tmp_path / "short.jsonl"
    short.write_text('{"failed": false}\n{"failed": true}\n', encoding="utf-8")
    assert cli.main([str(short)]) == 3
