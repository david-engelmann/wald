//! The three betting strategies on the same failure streams.
//!
//! `Strategy` picks how the e-process sizes each bet from past data. All three
//! keep the same false-alarm guarantee; they differ in how fast they grow
//! wealth when the null hypothesis is false. This example audits two seeded
//! streams of 300 rollouts against `H0: p <= 0.15` at alpha 0.05, one with a
//! true failure rate of 0.30 and one with 0.20, and prints the rollout at which
//! each strategy first rejects and its e-value after the whole stream.
//!
//! Run with `cargo run -p wald --example strategies`.

use wald::{EProcess, Side, Strategy};

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn stream(rate: f64, seed: u64, len: u64) -> Vec<f64> {
    (0..len)
        .map(|t| {
            let u = (splitmix64(seed + t) >> 11) as f64 / (1u64 << 53) as f64;
            if u < rate {
                1.0
            } else {
                0.0
            }
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for (rate, seed) in [(0.30, 1_000u64), (0.20, 2_000u64)] {
        let xs = stream(rate, seed, 300);
        let failures = xs.iter().filter(|&&x| x == 1.0).count();
        println!(
            "true rate {rate:.2}: {failures} failures in {} rollouts",
            xs.len()
        );
        for (name, strategy) in [
            ("Ons", Strategy::Ons),
            ("Kelly", Strategy::Kelly),
            ("Mixture", Strategy::Mixture),
        ] {
            let mut auditor = EProcess::new(0.15, 0.05, Side::Greater, strategy, 0)?;
            let mut first_reject = None;
            for (idx, &x) in xs.iter().enumerate() {
                if auditor.update(x)?.rejected && first_reject.is_none() {
                    first_reject = Some(idx + 1);
                }
            }
            let end = auditor.status();
            let first = first_reject.map_or_else(|| "never".to_string(), |n| n.to_string());
            println!(
                "  {name:<8} first rejects at rollout {first:>5}   e-value after 300 = {:.3e}",
                end.e_value
            );
        }
    }
    Ok(())
}
