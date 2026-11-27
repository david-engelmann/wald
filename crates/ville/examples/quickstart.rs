use ville::{EProcess, ResettingEProcess, Side, Strategy};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut auditor = EProcess::new(0.15, 0.05, Side::Greater, Strategy::Ons, 200)?;
    let stream = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0];

    for (idx, &x) in stream.iter().enumerate() {
        let st = auditor.update(x)?;
        println!(
            "t={:>2} x={:.1} -> e_value={:>7.3} CI=[{:.3}, {:.3}] rejected={}",
            idx + 1,
            x,
            st.e_value,
            st.ci_low,
            st.ci_high,
            st.rejected
        );
    }

    let mut detector = ResettingEProcess::new(0.15, 20.0, Side::Greater, Strategy::Ons)?;
    for &x in &[0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0] {
        let d = detector.update(x)?;
        println!(
            "detector n={} wealth={:.3} alarm={}",
            d.n, d.e_value, d.alarm
        );
    }
    Ok(())
}
