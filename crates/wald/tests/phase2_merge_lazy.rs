//! Phase 2 oracles: e-value merging (Vovk-Wang average validity under
//! arbitrary dependence, product validity under independence, and an
//! exact counterexample showing the product is not an e-value under
//! dependence) and the lazy confidence sequence (bit-exact agreement
//! with the eager [`EProcess`], pending-buffer accounting, snapshot
//! round-trip mid-buffer).
use wald::{merge_e_values, EProcess, LazyEProcess, MergeRule, Side, Strategy, WaldError};

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn next_f64(state: &mut u64) -> f64 {
    *state = splitmix64(*state);
    ((*state >> 11) as f64) / ((1_u64 << 53) as f64)
}

fn bernoulli(state: &mut u64, p: f64) -> f64 {
    if next_f64(state) < p {
        1.0
    } else {
        0.0
    }
}

#[test]
fn merge_exact_values_and_errors() {
    assert_eq!(
        merge_e_values(&[2.0, 4.0, 9.0], MergeRule::Average).unwrap(),
        5.0
    );
    // Log-space product: exact to rounding, not bit-exact (see the
    // single-element identity below).
    assert!((merge_e_values(&[2.0, 4.0, 9.0], MergeRule::Product).unwrap() - 72.0).abs() < 1e-9);
    assert_eq!(merge_e_values(&[7.5], MergeRule::Average).unwrap(), 7.5);
    // The product is computed in log space, so identity holds to
    // rounding, not bit-exactly.
    assert!((merge_e_values(&[7.5], MergeRule::Product).unwrap() - 7.5).abs() < 1e-12);
    assert_eq!(
        merge_e_values(&[0.0, 5.0], MergeRule::Product).unwrap(),
        0.0
    );
    assert_eq!(
        merge_e_values(&[0.0, 5.0], MergeRule::Average).unwrap(),
        2.5
    );
    // Product overflow saturates to +inf, the honest f64 answer.
    assert_eq!(
        merge_e_values(&[1e308, 1e308], MergeRule::Product).unwrap(),
        f64::INFINITY
    );
    assert_eq!(
        merge_e_values(&[], MergeRule::Average),
        Err(WaldError::EmptyEValues)
    );
    assert_eq!(
        merge_e_values(&[], MergeRule::Product),
        Err(WaldError::EmptyEValues)
    );
    assert_eq!(
        merge_e_values(&[1.0, -0.5], MergeRule::Average),
        Err(WaldError::InvalidEValue {
            index: 1,
            value: -0.5
        })
    );
    assert!(matches!(
        merge_e_values(&[f64::NAN], MergeRule::Product),
        Err(WaldError::InvalidEValue { index: 0, .. })
    ));
    assert!(matches!(
        merge_e_values(&[1.0, f64::INFINITY], MergeRule::Average),
        Err(WaldError::InvalidEValue { index: 1, .. })
    ));
    assert_eq!("average".parse::<MergeRule>(), Ok(MergeRule::Average));
    assert_eq!("product".parse::<MergeRule>(), Ok(MergeRule::Product));
    assert!(matches!(
        "median".parse::<MergeRule>(),
        Err(WaldError::InvalidMergeRule(_))
    ));
}

#[test]
fn average_merge_is_valid_under_arbitrary_dependence() {
    // Four e-processes watch the SAME stream (strong dependence:
    // different sides and strategies over one realization, all at
    // the true null mean so every one of them is a valid e-value
    // under the simulated null). The arithmetic mean of their
    // e-values must still be an e-value: over null streams,
    // P(mean >= 1/alpha) <= alpha (Ville), checked with a Monte
    // Carlo margin of 4 standard errors.
    let trials = 2_000_u32;
    let alpha = 0.05_f64;
    let mut exceed = 0_u32;
    for t in 0..trials {
        let mut state = 0xA11CE_u64 ^ u64::from(t).wrapping_mul(0x51_7c_c1_b7);
        let mut procs = [
            EProcess::new(0.5, alpha, Side::Greater, Strategy::Ons, 0).unwrap(),
            EProcess::new(0.5, alpha, Side::Greater, Strategy::Kelly, 0).unwrap(),
            EProcess::new(0.5, alpha, Side::Less, Strategy::Ons, 0).unwrap(),
            EProcess::new(0.5, alpha, Side::TwoSided, Strategy::Mixture, 0).unwrap(),
        ];
        for _ in 0..120 {
            let x = bernoulli(&mut state, 0.5);
            for p in &mut procs {
                p.update(x).unwrap();
            }
        }
        let evs: Vec<f64> = procs.iter().map(|p| p.status().e_value).collect();
        let merged = merge_e_values(&evs, MergeRule::Average).unwrap();
        if merged >= 1.0 / alpha {
            exceed += 1;
        }
    }
    let rate = f64::from(exceed) / f64::from(trials);
    let se = (alpha * (1.0 - alpha) / f64::from(trials)).sqrt();
    assert!(
        rate <= alpha + 4.0 * se,
        "dependent average merge exceeded at rate {rate} (bound {})",
        alpha + 4.0 * se
    );
}

#[test]
fn product_merge_valid_under_independence() {
    let trials = 2_000_u32;
    let alpha = 0.05_f64;
    let threshold = 1.0 / alpha;
    let mut exceed_indep = 0_u32;
    for t in 0..trials {
        // Four processes, four independent streams.
        let mut evs = Vec::new();
        for k in 0..4_u64 {
            let mut state = 0xB0B_u64 ^ (u64::from(t) * 8 + k).wrapping_mul(0x27_9d_2d_51);
            let mut p = EProcess::new(0.5, alpha, Side::Greater, Strategy::Ons, 0).unwrap();
            for _ in 0..120 {
                let x = bernoulli(&mut state, 0.5);
                p.update(x).unwrap();
            }
            evs.push(p.status().e_value);
        }
        if merge_e_values(&evs, MergeRule::Product).unwrap() >= threshold {
            exceed_indep += 1;
        }
    }
    let rate_indep = f64::from(exceed_indep) / f64::from(trials);
    let se = (alpha * (1.0 - alpha) / f64::from(trials)).sqrt();
    assert!(
        rate_indep <= alpha + 4.0 * se,
        "independent product merge exceeded at rate {rate_indep} (bound {})",
        alpha + 4.0 * se
    );
}

#[test]
fn product_merge_breaks_under_dependence_exact_counterexample() {
    // One fair coin under the null. E = 1 + (X - 0.5) in {0.5, 1.5}
    // is an exact e-value: E[E] = 1. Merge a perfect copy of E with
    // itself (maximal dependence). The average is E again (valid);
    // the product is E^2 in {0.25, 2.25} with expectation exactly
    // 1.25 > 1, so the product of dependent e-values is NOT an
    // e-value. Deterministic: no Monte Carlo anywhere in this leg.
    let outcomes = [0.5_f64, 1.5_f64];
    let avg_mean: f64 = outcomes
        .iter()
        .map(|&e| merge_e_values(&[e, e], MergeRule::Average).unwrap())
        .sum::<f64>()
        / 2.0;
    let prod_mean: f64 = outcomes
        .iter()
        .map(|&e| merge_e_values(&[e, e], MergeRule::Product).unwrap())
        .sum::<f64>()
        / 2.0;
    assert_eq!(avg_mean, 1.0);
    assert!(
        (prod_mean - 1.25).abs() < 1e-12,
        "dependent product expectation should be exactly 1.25, got {prod_mean}"
    );
}

#[test]
fn lazy_matches_eager_exactly_across_configs() {
    let configs = [
        (Side::Greater, Strategy::Ons, 200_usize),
        (Side::TwoSided, Strategy::Kelly, 17),
        (Side::Less, Strategy::Mixture, 64),
        (Side::Greater, Strategy::Mixture, 2),
        (Side::TwoSided, Strategy::Ons, 0),
    ];
    for (ci, &(side, strategy, grid)) in configs.iter().enumerate() {
        let mut state = 0x1A22_u64.wrapping_add(ci as u64);
        let mut eager = EProcess::new(0.5, 0.05, side, strategy, grid).unwrap();
        let mut lazy = LazyEProcess::new(0.5, 0.05, side, strategy, grid).unwrap();
        let n = 400;
        let mut fed = 0_usize;
        while fed < n {
            let chunk = 37.min(n - fed);
            let mut values = Vec::with_capacity(chunk);
            for _ in 0..chunk {
                values.push(next_f64(&mut state));
            }
            lazy.update_batch(&values).unwrap();
            for &v in &values {
                eager.update(v).unwrap();
            }
            fed += chunk;
            assert_eq!(
                lazy.pending_observations(),
                if grid >= 2 { chunk } else { 0 },
                "config {ci}: pending accounting after batch of {chunk}"
            );
            let ls = lazy.status();
            let es = eager.status();
            assert_eq!(lazy.pending_observations(), 0, "config {ci}: fold drains");
            assert_eq!(ls.n, es.n, "config {ci} n at {fed}");
            assert_eq!(ls.e_value, es.e_value, "config {ci} e_value at {fed}");
            assert_eq!(ls.log_wealth, es.log_wealth, "config {ci} log at {fed}");
            assert_eq!(ls.max_e_value, es.max_e_value, "config {ci} max at {fed}");
            assert_eq!(ls.rejected, es.rejected, "config {ci} rejected at {fed}");
            assert_eq!(ls.ci_low, es.ci_low, "config {ci} ci_low at {fed}");
            assert_eq!(ls.ci_high, es.ci_high, "config {ci} ci_high at {fed}");
            assert_eq!(lazy.ci(), (es.ci_low, es.ci_high), "config {ci} ci()");
        }
    }
}

#[test]
fn lazy_snapshot_roundtrip_with_pending_buffer() {
    let mut state = 0x50A9_u64;
    let mut lazy = LazyEProcess::new(0.5, 0.05, Side::TwoSided, Strategy::Ons, 50).unwrap();
    for _ in 0..53 {
        lazy.update(next_f64(&mut state)).unwrap();
    }
    assert_eq!(lazy.pending_observations(), 53);
    let bytes = lazy.to_bytes();
    let mut restored = LazyEProcess::from_bytes(&bytes).unwrap();
    assert_eq!(restored.pending_observations(), 53);
    assert_eq!(restored.status(), lazy.status());
    // Continue both on the same continuation stream: still identical.
    for _ in 0..41 {
        let v = next_f64(&mut state);
        lazy.update(v).unwrap();
        restored.update(v).unwrap();
    }
    assert_eq!(restored.status(), lazy.status());
    // Mutated snapshots never panic the parser.
    let mut rng = 0x9A7A_u64;
    for _ in 0..2_000 {
        let mut mutated = bytes.clone();
        let idx = (next_f64(&mut rng) * mutated.len() as f64) as usize;
        let bit = (next_f64(&mut rng) * 256.0) as u8;
        mutated[idx] ^= bit;
        let _ = LazyEProcess::from_bytes(&mutated);
    }
}

#[test]
fn lazy_validation_and_grid_zero() {
    assert!(matches!(
        LazyEProcess::new(0.5, 0.05, Side::Greater, Strategy::Ons, 1),
        Err(WaldError::InvalidGridSize(1))
    ));
    assert!(matches!(
        LazyEProcess::new(1.5, 0.05, Side::Greater, Strategy::Ons, 10),
        Err(WaldError::InvalidNullMean(_))
    ));
    let mut lazy = LazyEProcess::new(0.5, 0.05, Side::Greater, Strategy::Ons, 0).unwrap();
    lazy.update_batch(&[0.2, 0.9, 0.4]).unwrap();
    assert_eq!(lazy.pending_observations(), 0);
    let st = lazy.status();
    assert_eq!((st.ci_low, st.ci_high), (0.0, 1.0));
    assert!(matches!(
        lazy.update(1.5),
        Err(WaldError::InvalidObservation(_))
    ));
    // update_batch is atomic: a bad tail applies nothing.
    let before = lazy.n();
    assert!(lazy.update_batch(&[0.5, -0.1]).is_err());
    assert_eq!(lazy.n(), before);
}

#[test]
fn merge_average_is_overflow_safe() {
    // The raw sum overflows f64 for these inputs, but every mean is
    // representable; a Neumaier sum alone returns NaN here (sum to
    // +inf, compensation to -inf).
    assert_eq!(
        merge_e_values(&[1e308, 1e308], MergeRule::Average).unwrap(),
        1e308
    );
    assert_eq!(
        merge_e_values(&[f64::MAX, f64::MAX], MergeRule::Average).unwrap(),
        f64::MAX
    );
    let m = merge_e_values(&[1e308, 1e308, 1e308], MergeRule::Average).unwrap();
    assert!((m / 1e308 - 1.0).abs() < 1e-12, "mean of 3 x 1e308: {m}");
    assert_eq!(
        merge_e_values(&[f64::MAX, 0.0], MergeRule::Average).unwrap(),
        f64::MAX / 2.0
    );
    // The ordinary path is unchanged bit-for-bit.
    assert_eq!(
        merge_e_values(&[2.0, 4.0, 9.0], MergeRule::Average).unwrap(),
        5.0
    );
}

#[test]
fn restored_snapshot_objects_are_safe_to_use() {
    // Regression test (red team): a single-bit flip in a serialized
    // candidate mean used to restore cleanly and then panic on
    // first use, because read_from never range-checked mu_0. The
    // fuzz therefore USES every successfully restored object.
    let mut state = 0x5AFE_u64;
    let mut eager = EProcess::new(0.5, 0.05, Side::TwoSided, Strategy::Kelly, 24).unwrap();
    let mut lazy = LazyEProcess::new(0.5, 0.05, Side::TwoSided, Strategy::Kelly, 24).unwrap();
    for _ in 0..40 {
        let v = next_f64(&mut state);
        eager.update(v).unwrap();
        lazy.update(v).unwrap();
    }
    let eager_bytes = eager.to_bytes();
    let lazy_bytes = lazy.to_bytes();
    let mut rng = 0xB17F_u64;
    for _ in 0..10_000 {
        let mut m = eager_bytes.clone();
        let idx = (next_f64(&mut rng) * m.len() as f64) as usize;
        m[idx] ^= (next_f64(&mut rng) * 256.0) as u8;
        if let Ok(mut restored) = EProcess::from_bytes(&m) {
            let _ = restored.status();
            let _ = restored.update(0.5);
            let _ = restored.status();
        }
        let mut m = lazy_bytes.clone();
        let idx = (next_f64(&mut rng) * m.len() as f64) as usize;
        m[idx] ^= (next_f64(&mut rng) * 256.0) as u8;
        if let Ok(mut restored) = LazyEProcess::from_bytes(&m) {
            let _ = restored.status();
            let _ = restored.update(0.5);
            let _ = restored.status();
        }
    }
}

#[test]
fn serde_restore_enforces_invariants() {
    // The binary path validates on restore; the serde path must too
    // (both process types route through validating TryFrom shadows).
    let mut eager = EProcess::new(0.5, 0.05, Side::TwoSided, Strategy::Ons, 8).unwrap();
    eager.update_batch(&[0.2, 0.9, 0.4, 0.7]).unwrap();
    let json = serde_json::to_string(&eager).unwrap();
    let restored: EProcess = serde_json::from_str(&json).unwrap();
    // serde_json's default float parser can land one ulp off on a
    // round trip, so compare the observable status and the
    // re-serialized value (same parser both sides), not raw structs.
    assert_eq!(restored.status(), eager.status());
    let base: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(serde_json::to_value(&restored).unwrap(), base);
    let mut v = base.clone();
    v["active_hi"] = serde_json::json!(9999);
    assert!(serde_json::from_value::<EProcess>(v).is_err());
    let mut v = base.clone();
    v["null_mean"] = serde_json::json!(5.0);
    assert!(serde_json::from_value::<EProcess>(v).is_err());
    let mut v = base.clone();
    v["interior_grid"][0]["pos"]["mu_0"] = serde_json::json!(-0.5);
    assert!(serde_json::from_value::<EProcess>(v).is_err());
    let mut v = base.clone();
    v["fallback_mu"] = serde_json::json!(-3.0);
    assert!(serde_json::from_value::<EProcess>(v).is_err());

    let mut lazy = LazyEProcess::new(0.5, 0.05, Side::Greater, Strategy::Ons, 8).unwrap();
    lazy.update_batch(&[0.2, 0.9, 0.4]).unwrap();
    let json = serde_json::to_string(&lazy).unwrap();
    let mut restored: LazyEProcess = serde_json::from_str(&json).unwrap();
    assert_eq!(restored.pending_observations(), lazy.pending_observations());
    let base: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(serde_json::to_value(&restored).unwrap(), base);
    assert_eq!(restored.status(), lazy.status());
    let mut v = base.clone();
    v["interior_grid"] = serde_json::json!([]);
    assert!(serde_json::from_value::<LazyEProcess>(v).is_err());
    let mut v = base.clone();
    v["pending"] = serde_json::json!([2.0]);
    assert!(serde_json::from_value::<LazyEProcess>(v).is_err());
    let mut v = base.clone();
    v["pending"] = serde_json::json!([0.5, 0.5, 0.5, 0.5]);
    assert!(serde_json::from_value::<LazyEProcess>(v).is_err());
    let mut v = base;
    v["fallback_mu"] = serde_json::json!(42.0);
    assert!(serde_json::from_value::<LazyEProcess>(v).is_err());
}
