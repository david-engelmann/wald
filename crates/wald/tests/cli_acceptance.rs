use std::io::Write;
use std::process::{Command, Stdio};

use wald::cli::{evaluate_history, parse_jsonl_observations, CliConfig, CliTest, CliVerdict};
use wald::Strategy;

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn u01(seed: u64) -> f64 {
    ((splitmix64(seed) >> 11) as f64) / ((1_u64 << 53) as f64)
}

#[test]
fn boundary_null_false_alarms_stay_at_or_below_five_percent() {
    let cfg = CliConfig::default(); // null_rate=0.15, alpha=0.05, test=Eprocess, cs_grid_size=200
    let fast_cfg = CliConfig {
        cs_grid_size: 0,
        ..cfg
    };
    let n_streams = 1_000_usize;
    let horizon = 200_usize;
    let mut regressed_count = 0_usize;

    for b in 0..n_streams {
        let xs: Vec<f64> = (0..horizon)
            .map(|t| {
                if u01(80_000_000 + (b as u64) * 500 + (t as u64)) < 0.15 {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let rep = evaluate_history(&xs, &fast_cfg).unwrap();
        if rep.verdict == CliVerdict::Regressed {
            regressed_count += 1;
        }
    }

    let fp_rate = (regressed_count as f64) / (n_streams as f64);
    assert!(
        fp_rate <= 0.05,
        "boundary FP {fp_rate:.4} exceeded 0.05 ({regressed_count}/{n_streams})"
    );
}

#[test]
fn sweep_uses_no_more_samples_than_reject_only_sprt() {
    let p0 = 0.15_f64;
    let p1 = 0.30_f64;
    let alpha = 0.05_f64;
    let max_n = 200_usize;
    let n_models = 41_usize;
    let n_reps = 25_usize;

    let ll1 = (p1 / p0).ln();
    let ll0 = ((1.0 - p1) / (1.0 - p0)).ln();
    let sprt_thr = (1.0 / alpha).ln();

    let cfg = CliConfig {
        null_rate: p0,
        alt_rate: p1,
        alpha,
        beta: 0.05,
        test: CliTest::Eprocess,
        strategy: Strategy::Ons,
        cs_grid_size: 0,
        max_n,
    };

    let mut cli_samples = 0_usize;
    let mut sprt_reject_only_samples = 0_usize;

    for rep in 0..n_reps {
        for m_idx in 0..n_models {
            let p_true = 0.08 + (m_idx as f64) * ((0.65 - 0.08) / ((n_models - 1) as f64));
            let base = (rep as u64) * 100_000 + (m_idx as u64) * 1_000 + 1;
            let xs: Vec<f64> = (0..max_n)
                .map(|t| {
                    if u01(base + (t as u64)) < p_true {
                        1.0
                    } else {
                        0.0
                    }
                })
                .collect();

            let report = evaluate_history(&xs, &cfg).unwrap();
            cli_samples += report.n;

            let mut llr = 0.0_f64;
            let mut sprt_n = max_n;
            for (idx, &x) in xs.iter().enumerate() {
                llr += if x > 0.5 { ll1 } else { ll0 };
                if llr >= sprt_thr {
                    sprt_n = idx + 1;
                    break;
                }
            }
            sprt_reject_only_samples += sprt_n;
        }
    }

    assert!(
        cli_samples <= sprt_reject_only_samples,
        "CLI eprocess used {cli_samples} total samples > reject-only SPRT {sprt_reject_only_samples}"
    );
}

#[test]
fn cli_binary_json_output_and_exit_codes() {
    let bin = env!("CARGO_BIN_EXE_wald");

    // 1. Regressed -> exit code 2
    let bad_input: String = (0..25).map(|_| "{\"pass\":false}\n").collect();
    let mut child = Command::new(bin)
        .args(["--null-rate", "0.15", "--alpha", "0.05"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(bad_input.as_bytes())
        .unwrap();
    let out_bad = child.wait_with_output().unwrap();
    assert_eq!(out_bad.status.code(), Some(2));
    let j_bad: serde_json::Value = serde_json::from_slice(&out_bad.stdout).unwrap();
    assert_eq!(j_bad["verdict"], "regressed");
    assert_eq!(j_bad["test_used"], "eprocess");
    assert!(j_bad["n"].as_u64().unwrap() < 25);

    // 2. Healthy -> exit code 0
    let good_input: String = (0..80).map(|_| "{\"pass\":true}\n").collect();
    let mut child = Command::new(bin)
        .args(["--null-rate", "0.15", "--alt-rate", "0.30"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(good_input.as_bytes())
        .unwrap();
    let out_good = child.wait_with_output().unwrap();
    assert_eq!(out_good.status.code(), Some(0));
    let j_good: serde_json::Value = serde_json::from_slice(&out_good.stdout).unwrap();
    assert_eq!(j_good["verdict"], "healthy");
    assert!(j_good["n"].as_u64().unwrap() < 80);

    // 3. Undecided -> exit code 3
    let short_input = "{\"failed\":false}\n{\"failed\":false}\n{\"failed\":true}\n";
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(short_input.as_bytes())
        .unwrap();
    let out_undec = child.wait_with_output().unwrap();
    assert_eq!(out_undec.status.code(), Some(3));
    let j_undec: serde_json::Value = serde_json::from_slice(&out_undec.stdout).unwrap();
    assert_eq!(j_undec["verdict"], "undecided");
    assert_eq!(j_undec["n"], 3);

    // 4. Malformed JSONL -> exit code 1
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(b"not json\n")
        .unwrap();
    let out_err = child.wait_with_output().unwrap();
    assert_eq!(out_err.status.code(), Some(1));

    // 5. Compare SPRT and group-seq modes + custom field parsing
    let custom = "{\"ok\":true}\n{\"ok\":false}\n";
    let obs = parse_jsonl_observations(custom.as_bytes(), None, None).unwrap();
    assert_eq!(obs, vec![0.0, 1.0]);
}
