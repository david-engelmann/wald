//! Why checking after every observation breaks a z-test but not an e-process.
//!
//! Generates 1,000 failure streams of 200 rollouts each whose true failure
//! rate is exactly 0.15, so the null hypothesis `p <= 0.15` is true in every
//! stream and every rejection is a false alarm. Three auditors look at each
//! stream at alpha 0.05:
//!
//! * a one-sided z-test run once at n = 200,
//! * the same z-test checked after every rollout from n = 10 on, stopping at
//!   the first rejection,
//! * a `wald` ONS e-process, also checked after every rollout.
//!
//! The streams use the same SplitMix64 seeds as the boundary leg of
//! `benchmarks/bench_early_stopping.py`, so the rates printed here match the
//! `p=0.15 FP` column of that benchmark.
//!
//! Run with `cargo run -p wald --example peeking`.

use wald::{EProcess, Side, Strategy};

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn uniform(seed: u64) -> f64 {
    (splitmix64(seed) >> 11) as f64 / (1u64 << 53) as f64
}

fn z_rejects(sum: f64, n: usize, mu_0: f64) -> bool {
    let se = (mu_0 * (1.0 - mu_0) / n as f64).sqrt();
    ((sum / n as f64) - mu_0) / se >= 1.644_853_626_951_472_2
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mu_0, alpha, max_n, trials) = (0.15, 0.05, 200usize, 1_000u64);
    let (mut fixed, mut peek, mut eproc) = (0u32, 0u32, 0u32);
    let mut peek_stop_times = Vec::new();

    for b in 0..trials {
        let xs: Vec<f64> = (0..max_n as u64)
            .map(|t| {
                if uniform(80_000_000 + b * 500 + t) < mu_0 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();

        if z_rejects(xs.iter().sum(), max_n, mu_0) {
            fixed += 1;
        }

        let mut sum = 0.0;
        for (idx, &x) in xs.iter().enumerate() {
            sum += x;
            let n = idx + 1;
            if n >= 10 && z_rejects(sum, n, mu_0) {
                peek += 1;
                peek_stop_times.push(n);
                break;
            }
        }

        let mut auditor = EProcess::new(mu_0, alpha, Side::Greater, Strategy::Ons, 0)?;
        if auditor.update_until_reject(&xs)?.rejected {
            eproc += 1;
        }
    }

    let pct = |k: u32| 100.0 * f64::from(k) / trials as f64;
    println!("{trials} streams of {max_n} rollouts, true failure rate 0.15, H0: p <= 0.15, alpha {alpha}");
    for (label, k) in [
        ("z-test once at n=200", fixed),
        ("z-test after every rollout", peek),
        ("e-process after every rollout", eproc),
    ] {
        println!("{label:<30} {k:>4} false alarms ({:.2}%)", pct(k));
    }
    peek_stop_times.sort_unstable();
    if let Some(&mid) = peek_stop_times.get(peek_stop_times.len() / 2) {
        println!("at least half of the peeking false alarms fired by rollout {mid}");
    }
    Ok(())
}
