//! SLA mode, stopping at the first rejection, the Shiryaev-Roberts
//! detector, and saving and restoring an auditor mid-stream.
//!
//! An auditor built with `cs_grid_size = 0` skips the confidence sequence
//! and reports the same e-value as one that tracks it. `update_until_reject`
//! stops reading a batch as soon as the test rejects. A byte snapshot taken
//! mid-stream restores an auditor that continues exactly where it left off.
//!
//! Run with `cargo run -p wald --example sla_and_snapshots`.

use wald::{EProcess, ShiryaevRobertsDetector, Side, Strategy};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stream = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0];

    let mut with_cs = EProcess::new(0.15, 0.05, Side::Greater, Strategy::Ons, 200)?;
    let mut sla = EProcess::new(0.15, 0.05, Side::Greater, Strategy::Ons, 0)?;
    let a = with_cs.update_batch(&stream)?;
    let b = sla.update_batch(&stream)?;
    println!(
        "with CS: e_value={:.3} CI=[{:.3}, {:.3}]",
        a.e_value, a.ci_low, a.ci_high
    );
    println!(
        "SLA:     e_value={:.3} CI=[{:.3}, {:.3}]",
        b.e_value, b.ci_low, b.ci_high
    );
    println!("same e-value = {}", a.e_value == b.e_value);

    let mut early = EProcess::new(0.15, 0.05, Side::Greater, Strategy::Ons, 200)?;
    let st = early.update_until_reject(&stream)?;
    println!(
        "update_until_reject: stopped after n={} of {} rejected={}",
        st.n,
        stream.len(),
        st.rejected
    );

    let mut sr = ShiryaevRobertsDetector::new(0.15, 20.0, Side::Greater, Strategy::Ons)?;
    for &x in &[0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0] {
        let d = sr.update(x)?;
        println!(
            "shiryaev-roberts n={} statistic={:.3} alarm={}",
            d.n, d.e_value, d.alarm
        );
    }

    let mut live = EProcess::new(0.15, 0.05, Side::Greater, Strategy::Ons, 200)?;
    live.update_batch(&stream[..6])?;
    let bytes = live.to_bytes();
    let mut restored = EProcess::from_bytes(&bytes)?;
    let x = live.update_batch(&stream[6..])?;
    let y = restored.update_batch(&stream[6..])?;
    println!(
        "snapshot of {} bytes after 6 observations; restored run matches = {}",
        bytes.len(),
        x == y
    );
    Ok(())
}
