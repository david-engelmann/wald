//! Paired A/B test and e-BH multiple testing.
//!
//! A candidate agent passes more paired tasks than the baseline. The
//! two-sample e-process tests `E[B - A] <= 0` and reports a confidence
//! sequence for the lift. Then e-BH picks which of five e-values to call
//! discoveries at a 5 percent false discovery rate.
//!
//! Run with `cargo run -p wald --example ab_and_ebh`.

use wald::{ebh_discoveries, Side, Strategy, TwoSampleEProcess};

fn main() -> Result<(), wald::WaldError> {
    let mut ab = TwoSampleEProcess::new(0.0, 0.05, Side::Greater, Strategy::Ons, 200)?;
    let pairs = [(0.0, 1.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0), (0.0, 1.0)];
    for _ in 0..6 {
        let st = ab.update_batch(&pairs)?;
        println!(
            "pairs={:>2} e_value={:>8.3} lift CI=[{:.3}, {:.3}] rejected={}",
            st.n, st.e_value, st.ci_low, st.ci_high, st.rejected
        );
        if st.rejected {
            break;
        }
    }

    let e_values = [120.0, 3.0, 45.0, 0.8, 250.0];
    let found = ebh_discoveries(&e_values, 0.05)?;
    println!("e-BH discoveries at alpha 0.05: {found:?}");
    Ok(())
}
