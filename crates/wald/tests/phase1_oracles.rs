//! Phase 1 correctness hardening (brief §5, gates G1-G4) for `wald`.
//!
//! Oracles: anytime Type-I error control of the e-process across
//! 2,000 seeds x strategies x sides under the null (Ville's
//! inequality), confidence-sequence coverage of the true parameter,
//! `cs_grid_size` invariance of the wealth path, e-BH discovery
//! sets against the defining step-up condition, batch/sequential
//! and snapshot/continue equivalence, and a 10,000-mutation
//! `from_bytes` fuzz that must never panic.

use wald::{ebh_discoveries, EProcess, Side, Strategy, TwoSampleEProcess};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn bernoulli(&mut self, p: f64) -> f64 {
        if self.unit() < p {
            1.0
        } else {
            0.0
        }
    }
}

const STRATEGIES: [Strategy; 3] = [Strategy::Ons, Strategy::Kelly, Strategy::Mixture];
const SIDES: [Side; 3] = [Side::Greater, Side::Less, Side::TwoSided];

#[test]
fn type_i_error_controlled_across_strategies_and_sides() {
    // Under H0 (Bernoulli(mu0) streams), an e-process rejects with
    // probability at most alpha (Ville). 2,000 seeds per cell; the
    // assertion bound is alpha + 4 Monte Carlo standard errors.
    let alpha = 0.05_f64;
    let seeds = 2_000_usize;
    let sd = (alpha * (1.0 - alpha) / seeds as f64).sqrt();
    let bound = alpha + 4.0 * sd;
    for (si, strat) in STRATEGIES.iter().enumerate() {
        for (di, side) in SIDES.iter().enumerate() {
            let mu0 = 0.4;
            let mut rejects = 0usize;
            let mut rng = SplitMix64(0xAE88_1000 + (si * 977 + di * 131) as u64);
            for _ in 0..seeds {
                let mut ep = EProcess::new(mu0, alpha, *side, *strat, 0).unwrap();
                let mut rejected = false;
                for _ in 0..150 {
                    let x = rng.bernoulli(mu0);
                    if ep.update(x).unwrap().rejected {
                        rejected = true;
                        break;
                    }
                }
                if rejected {
                    rejects += 1;
                }
            }
            let rate = rejects as f64 / seeds as f64;
            assert!(
                rate <= bound,
                "strategy {strat:?} side {side:?}: Type-I rate {rate:.4} exceeds {bound:.4}"
            );
        }
    }
}

#[test]
fn confidence_sequence_covers_true_parameter() {
    // The anytime CS from a two-sided process must contain the true
    // Bernoulli parameter at the final time in >= 1 - alpha of
    // trials (in fact simultaneously over all times).
    let alpha = 0.05;
    let trials = 120;
    for (ti, &p) in [0.2_f64, 0.5, 0.8].iter().enumerate() {
        let mut covered = 0usize;
        let mut rng = SplitMix64(0xAE88_2000 + ti as u64);
        for _ in 0..trials {
            let mut ep = EProcess::new(0.5, alpha, Side::TwoSided, Strategy::Mixture, 32).unwrap();
            let mut status = ep.status();
            for _ in 0..120 {
                status = ep.update(rng.bernoulli(p)).unwrap();
            }
            if status.ci_low - 1e-12 <= p && p <= status.ci_high + 1e-12 {
                covered += 1;
            }
        }
        let frac = covered as f64 / trials as f64;
        assert!(
            frac >= 0.88,
            "p {p}: coverage {frac:.3} below 0.88 (nominal 0.95)"
        );
    }
}

#[test]
fn cs_grid_size_invariance_of_wealth_path() {
    let mut rng = SplitMix64(0xAE88_3000);
    let stream: Vec<f64> = (0..120).map(|_| rng.bernoulli(0.55)).collect();
    for strat in STRATEGIES {
        let mut reference = None;
        for grid in [0_usize, 2, 17, 200] {
            let mut ep = EProcess::new(0.4, 0.05, Side::TwoSided, strat, grid).unwrap();
            let status = ep.update_batch(&stream).unwrap();
            assert!(status.ci_low >= 0.0 && status.ci_high <= 1.0);
            assert!(status.ci_low <= status.ci_high);
            match &reference {
                None => reference = Some((status.e_value, status.log_wealth, status.rejected)),
                Some((e, lw, r)) => {
                    assert_eq!(status.e_value, *e, "grid {grid} changed the e-value");
                    assert_eq!(status.log_wealth, *lw);
                    assert_eq!(status.rejected, *r);
                }
            }
        }
    }
}

#[test]
fn ebh_matches_step_up_definition() {
    // e-BH: largest k with k * alpha * e_(k) >= K over e sorted desc.
    let e = vec![100.0, 50.0, 3.0, 1.0, 0.5];
    // alpha 0.05, K 5: k=1: 5 >= 5 ok; k=2: 2*.05*50=5 >= 5 ok;
    // k=3: 3*.05*3=0.45 < 5. Discoveries = top 2.
    let d = ebh_discoveries(&e, 0.05).unwrap();
    assert_eq!(d, vec![0, 1]);
    // All tiny: no discoveries.
    assert!(ebh_discoveries(&[0.1, 0.2, 0.3], 0.05).unwrap().is_empty());
    // One enormous: exactly that one.
    assert_eq!(ebh_discoveries(&[1.0, 1e6, 1.0], 0.05).unwrap(), vec![1]);
    // Monotonicity: scaling e-values up never loses a discovery;
    // raising alpha never loses one either.
    let base = ebh_discoveries(&e, 0.05).unwrap();
    let scaled: Vec<f64> = e.iter().map(|v| v * 4.0).collect();
    let grown = ebh_discoveries(&scaled, 0.05).unwrap();
    for idx in &base {
        assert!(grown.contains(idx));
    }
    let looser = ebh_discoveries(&e, 0.2).unwrap();
    for idx in &base {
        assert!(looser.contains(idx));
    }
    assert!(ebh_discoveries(&[], 0.05).unwrap().is_empty());
    assert!(ebh_discoveries(&[f64::NAN], 0.05).is_err());
    assert!(ebh_discoveries(&[-1.0], 0.05).is_err());
    assert!(ebh_discoveries(&[1.0], 1.0).is_err());
}

#[test]
fn wealth_accounting_and_batch_equivalence() {
    let mut rng = SplitMix64(0xAE88_4000);
    let stream: Vec<f64> = (0..200).map(|_| rng.bernoulli(0.6)).collect();
    let mut seq = EProcess::new(0.4, 0.05, Side::Greater, Strategy::Ons, 50).unwrap();
    let mut last = seq.status();
    for &x in &stream {
        last = seq.update(x).unwrap();
        assert!((last.log_wealth - last.e_value.ln()).abs() <= 1e-9);
        assert!(last.max_e_value >= last.e_value);
    }
    let mut batch = EProcess::new(0.4, 0.05, Side::Greater, Strategy::Ons, 50).unwrap();
    let done = batch.update_batch(&stream).unwrap();
    assert_eq!(done.e_value, last.e_value);
    assert_eq!(done.n, last.n);
    // update_until_reject stops exactly at the first rejection.
    let mut strong = EProcess::new(0.4, 0.05, Side::Greater, Strategy::Kelly, 0).unwrap();
    let ones = vec![1.0; 500];
    let st = strong.update_until_reject(&ones).unwrap();
    assert!(st.rejected);
    assert!(
        st.n < 500,
        "must stop at first rejection, consumed {}",
        st.n
    );
    let mut replay = EProcess::new(0.4, 0.05, Side::Greater, Strategy::Kelly, 0).unwrap();
    for (i, &x) in ones.iter().enumerate().take(st.n) {
        let s = replay.update(x).unwrap();
        assert_eq!(
            s.rejected,
            i + 1 == st.n,
            "rejection timing mismatch at {}",
            i + 1
        );
    }
}

#[test]
fn two_sample_process_detects_shift_not_identity() {
    let mut rng = SplitMix64(0xAE88_5000);
    // Identical distributions: e-value stays near 1, no rejection.
    let mut same = TwoSampleEProcess::new(0.0, 0.05, Side::TwoSided, Strategy::Mixture, 0).unwrap();
    let mut st = same.status();
    for _ in 0..400 {
        let a = rng.bernoulli(0.5);
        let b = rng.bernoulli(0.5);
        st = same.update(a, b).unwrap();
    }
    assert!(
        !st.rejected,
        "identical streams rejected: e = {}",
        st.e_value
    );
    // Shifted distributions: rejection is eventually certain.
    let mut diff = TwoSampleEProcess::new(0.0, 0.05, Side::Greater, Strategy::Mixture, 0).unwrap();
    let mut rejected = false;
    for _ in 0..2_000 {
        let a = rng.bernoulli(0.3);
        let b = rng.bernoulli(0.7);
        if diff.update(a, b).unwrap().rejected {
            rejected = true;
            break;
        }
    }
    assert!(rejected, "0.3 vs 0.7 shift never detected");
}

#[test]
fn snapshot_continue_equivalence() {
    let mut rng = SplitMix64(0xAE88_6000);
    let stream: Vec<f64> = (0..160).map(|_| rng.bernoulli(0.5)).collect();
    let mut whole = EProcess::new(0.45, 0.05, Side::TwoSided, Strategy::Mixture, 64).unwrap();
    let want = whole.update_batch(&stream).unwrap();
    let mut split = EProcess::new(0.45, 0.05, Side::TwoSided, Strategy::Mixture, 64).unwrap();
    split.update_batch(&stream[..80]).unwrap();
    let mut restored = EProcess::from_bytes(&split.to_bytes()).unwrap();
    let got = restored.update_batch(&stream[80..]).unwrap();
    assert_eq!(got.e_value, want.e_value);
    assert_eq!(got.ci_low, want.ci_low);
    assert_eq!(got.ci_high, want.ci_high);
    assert_eq!(restored.to_bytes(), whole.to_bytes());
}

#[test]
fn from_bytes_mutation_fuzz_never_panics() {
    let mut rng = SplitMix64(0xAE88_7000);
    let mut ep = EProcess::new(0.4, 0.05, Side::TwoSided, Strategy::Ons, 32).unwrap();
    for _ in 0..50 {
        let x = rng.bernoulli(0.45);
        ep.update(x).unwrap();
    }
    let original = ep.to_bytes();
    assert!(EProcess::from_bytes(&original).is_ok());
    for _ in 0..10_000 {
        let mut mutated = original.clone();
        match rng.next_u64() % 3 {
            0 => {
                let pos = (rng.next_u64() as usize) % mutated.len();
                mutated[pos] ^= 1u8 << (rng.next_u64() % 8);
            }
            1 => {
                let cut = (rng.next_u64() as usize) % mutated.len();
                mutated.truncate(cut);
            }
            _ => {
                let pos = (rng.next_u64() as usize) % mutated.len();
                mutated[pos] = rng.next_u64() as u8;
            }
        }
        let _ = EProcess::from_bytes(&mutated);
    }
    for len in 0..48 {
        let junk: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
        let _ = EProcess::from_bytes(&junk);
    }
}

#[test]
fn validation_errors_are_structured() {
    assert!(EProcess::new(0.0, 0.05, Side::Greater, Strategy::Ons, 0).is_err());
    assert!(EProcess::new(1.0, 0.05, Side::Greater, Strategy::Ons, 0).is_err());
    assert!(EProcess::new(0.5, 0.0, Side::Greater, Strategy::Ons, 0).is_err());
    assert!(EProcess::new(0.5, 1.0, Side::Greater, Strategy::Ons, 0).is_err());
    assert!(EProcess::new(0.5, 0.05, Side::Greater, Strategy::Ons, 1).is_err());
    assert!(EProcess::new(0.5, 0.05, Side::Greater, Strategy::Ons, 100_001).is_err());
    let mut ep = EProcess::new(0.5, 0.05, Side::Greater, Strategy::Ons, 0).unwrap();
    assert!(ep.update(-0.1).is_err());
    assert!(ep.update(1.1).is_err());
    assert!(ep.update(f64::NAN).is_err());
    assert!("sideways".parse::<Side>().is_err());
    assert!("aggressive".parse::<Strategy>().is_err());
}

#[test]
fn snapshot_rejects_inflated_grid_size_header() {
    let ep = EProcess::new(0.5, 0.05, Side::Greater, Strategy::Ons, 16).unwrap();
    let mut bytes = ep.to_bytes();
    // Overwrite cs_grid_size (at offset 4 + 8 + 8 + 1 + 1 = 22) with 99_999 and truncate grid bytes.
    bytes[22..30].copy_from_slice(&99_999_u64.to_le_bytes());
    bytes.truncate(128);
    assert!(EProcess::from_bytes(&bytes).is_err());
}
