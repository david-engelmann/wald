//! Merge e-values from several auditors, and audit a long stream with a
//! lazily evaluated confidence sequence.

use wald::{merge_e_values, EProcess, LazyEProcess, MergeRule, Side, Strategy};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Three auditors watched the same model on different suites.
    let e_values = [4.0, 30.0, 0.5];
    let average = merge_e_values(&e_values, MergeRule::Average)?;
    let product = merge_e_values(&e_values, MergeRule::Product)?;
    println!("average merge = {average:.3} (valid under any dependence)");
    println!("product merge = {product:.3} (valid only if independent)");

    // The same stream through an eager and a lazy auditor.
    let stream: Vec<f64> = (0..2_000)
        .map(|i| if i % 4 == 0 { 1.0 } else { 0.0 })
        .collect();
    let mut eager = EProcess::new(0.15, 0.05, Side::Greater, Strategy::Ons, 500)?;
    let mut lazy = LazyEProcess::new(0.15, 0.05, Side::Greater, Strategy::Ons, 500)?;
    let mut last = None;
    for &x in &stream {
        last = Some(eager.update(x)?);
    }
    lazy.update_batch(&stream)?;
    println!(
        "lazy buffered observations = {}",
        lazy.pending_observations()
    );
    let eager_status = last.expect("non-empty stream");
    let lazy_status = lazy.status();
    println!(
        "eager CI=[{:.4}, {:.4}] rejected={}",
        eager_status.ci_low, eager_status.ci_high, eager_status.rejected
    );
    println!(
        "lazy  CI=[{:.4}, {:.4}] rejected={}",
        lazy_status.ci_low, lazy_status.ci_high, lazy_status.rejected
    );
    println!(
        "lazy buffered after status = {}",
        lazy.pending_observations()
    );
    println!(
        "intervals identical = {}",
        eager_status.ci_low == lazy_status.ci_low && eager_status.ci_high == lazy_status.ci_high
    );
    Ok(())
}
