//! Command-line evaluation helpers for streaming JSONL pass/fail audits.

use std::io::BufRead;

use serde::{Deserialize, Serialize};

use crate::{EProcess, Side, Strategy, WaldError};

/// Statistical test mode supported by the `wald` CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CliTest {
    /// Anytime-valid ONS e-process with symmetric reverse-eprocess futility stop.
    Eprocess,
    /// Anytime-valid ONS e-process without futility early stop (`healthy` never stops early).
    EprocessRejectOnly,
    /// Classic fixed-alternative Wald SPRT (`p0` vs `p1`).
    Sprt,
    /// 10-look Bonferroni-corrected one-sided normal group sequential z-test.
    GroupSeq,
}

impl CliTest {
    /// Canonical kebab-case identifier printed in JSON output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eprocess => "eprocess",
            Self::EprocessRejectOnly => "eprocess-reject-only",
            Self::Sprt => "sprt",
            Self::GroupSeq => "group-seq",
        }
    }
}

/// Terminal verdict produced by the CLI evaluator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CliVerdict {
    /// Evidence strongly favors an acceptable failure rate (`p <= null_rate`). Exit code `0`.
    Healthy,
    /// Failure rate exceeded the null boundary (`H0` rejected at level `alpha`). Exit code `2`.
    Regressed,
    /// Insufficient evidence to trigger either boundary within the supplied history. Exit code `3`.
    Undecided,
}

impl CliVerdict {
    /// Documented process exit code (`0` healthy, `2` regressed, `3` undecided).
    #[must_use]
    pub const fn exit_code(self) -> i32 {
        match self {
            Self::Healthy => 0,
            Self::Regressed => 2,
            Self::Undecided => 3,
        }
    }
}

/// Configuration for [`evaluate_history`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CliConfig {
    /// Null failure-rate boundary `p0` in `(0, 1)`.
    pub null_rate: f64,
    /// Alternative unacceptable failure rate `p1` in `(null_rate, 1)`.
    pub alt_rate: f64,
    /// Target Type-I false-alarm rate under `p0`.
    pub alpha: f64,
    /// Target Type-II error bound under `alt_rate` for futility/`healthy` stopping.
    pub beta: f64,
    /// Sequential test procedure to run.
    pub test: CliTest,
    /// Betting strategy when running an `EProcess` mode.
    pub strategy: Strategy,
    /// Confidence sequence grid size for `eprocess` CI bounds (`0` disables grid).
    pub cs_grid_size: usize,
    /// Planning horizon used to space the 10 looks in `group-seq` mode.
    pub max_n: usize,
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            null_rate: 0.15,
            alt_rate: 0.30,
            alpha: 0.05,
            beta: 0.05,
            test: CliTest::Eprocess,
            strategy: Strategy::Ons,
            cs_grid_size: 200,
            max_n: 200,
        }
    }
}

/// Structured JSON verdict emitted by the `wald` CLI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CliReport {
    /// Decision verdict (`regressed`, `healthy`, or `undecided`).
    pub verdict: CliVerdict,
    /// Number of observations processed before stopping (or total length if `undecided`).
    pub n: usize,
    /// Test procedure name (`eprocess`, `eprocess-reject-only`, `sprt`, or `group-seq`).
    pub test_used: String,
    /// Null boundary failure rate `p0`.
    pub null_rate: f64,
    /// Alternative failure rate `p1`.
    pub alt_rate: f64,
    /// Nominal false-alarm threshold `alpha`.
    pub alpha: f64,
    /// Final or stopping upper e-value / likelihood ratio (or max z-stat in `group-seq`).
    pub statistic: f64,
    /// Running confidence sequence `[ci_low, ci_high]` when available.
    pub ci: [f64; 2],
}

/// Evaluates an observation stream (`0.0` = pass, `1.0` = fail, or scores in `[0, 1]`).
pub fn evaluate_history(observations: &[f64], cfg: &CliConfig) -> Result<CliReport, WaldError> {
    if !cfg.alt_rate.is_finite() || !(cfg.null_rate < cfg.alt_rate && cfg.alt_rate < 1.0) {
        return Err(WaldError::InvalidNullMean(cfg.alt_rate));
    }
    if !cfg.beta.is_finite() || cfg.beta <= 0.0 || cfg.beta >= 1.0 {
        return Err(WaldError::InvalidAlpha(cfg.beta));
    }
    for &x in observations {
        if !x.is_finite() || !(0.0..=1.0).contains(&x) {
            return Err(WaldError::InvalidObservation(x));
        }
    }

    match cfg.test {
        CliTest::Eprocess | CliTest::EprocessRejectOnly => {
            let mut upper = EProcess::new(
                cfg.null_rate,
                cfg.alpha,
                Side::Greater,
                cfg.strategy,
                cfg.cs_grid_size,
            )?;
            let use_futility = cfg.test == CliTest::Eprocess;
            let mut lower = if use_futility {
                Some(EProcess::new(
                    cfg.alt_rate,
                    cfg.beta,
                    Side::Less,
                    cfg.strategy,
                    0,
                )?)
            } else {
                None
            };

            let mut verdict = CliVerdict::Undecided;
            for &x in observations {
                let st_u = upper.update(x)?;
                if st_u.rejected {
                    verdict = CliVerdict::Regressed;
                    break;
                }
                if let Some(low) = lower.as_mut() {
                    if low.update(x)?.rejected {
                        verdict = CliVerdict::Healthy;
                        break;
                    }
                }
            }
            let st = upper.status();
            Ok(CliReport {
                verdict,
                n: st.n,
                test_used: cfg.test.as_str().to_string(),
                null_rate: cfg.null_rate,
                alt_rate: cfg.alt_rate,
                alpha: cfg.alpha,
                statistic: st.e_value,
                ci: [st.ci_low, st.ci_high],
            })
        }
        CliTest::Sprt => {
            let _check = EProcess::new(cfg.null_rate, cfg.alpha, Side::Greater, cfg.strategy, 0)?;
            let ll1 = (cfg.alt_rate / cfg.null_rate).ln();
            let ll0 = ((1.0 - cfg.alt_rate) / (1.0 - cfg.null_rate)).ln();
            let upper_thr = (1.0 / cfg.alpha).ln();
            let lower_thr = (cfg.beta / (1.0 - cfg.alpha)).ln();
            let mut llr = 0.0_f64;
            let mut verdict = CliVerdict::Undecided;
            let mut n = 0_usize;
            for (idx, &x) in observations.iter().enumerate() {
                n = idx + 1;
                llr += x * ll1 + (1.0 - x) * ll0;
                if llr >= upper_thr {
                    verdict = CliVerdict::Regressed;
                    break;
                }
                if llr <= lower_thr {
                    verdict = CliVerdict::Healthy;
                    break;
                }
            }
            Ok(CliReport {
                verdict,
                n,
                test_used: cfg.test.as_str().to_string(),
                null_rate: cfg.null_rate,
                alt_rate: cfg.alt_rate,
                alpha: cfg.alpha,
                statistic: llr.exp(),
                ci: [0.0, 1.0],
            })
        }
        CliTest::GroupSeq => {
            let _check = EProcess::new(cfg.null_rate, cfg.alpha, Side::Greater, cfg.strategy, 0)?;
            let horizon = cfg.max_n.max(10);
            let step = (horizon / 10).max(1);
            // Two-sided normal inverse for alpha/10 = 0.005 when alpha = 0.05; fallback general probit approx
            let z_crit = inv_normal_upper(cfg.alpha / 10.0);
            let mut sum_x = 0.0_f64;
            let mut max_z = f64::NEG_INFINITY;
            let mut verdict = CliVerdict::Undecided;
            let mut n = 0_usize;
            for (idx, &x) in observations.iter().enumerate() {
                n = idx + 1;
                sum_x += x;
                if n.is_multiple_of(step) || n == observations.len() {
                    let se = (cfg.null_rate * (1.0 - cfg.null_rate) / (n as f64)).sqrt();
                    let z = ((sum_x / (n as f64)) - cfg.null_rate) / se;
                    if z > max_z {
                        max_z = z;
                    }
                    if n.is_multiple_of(step) && z >= z_crit {
                        verdict = CliVerdict::Regressed;
                        break;
                    }
                }
            }
            if !max_z.is_finite() {
                max_z = 0.0;
            }
            Ok(CliReport {
                verdict,
                n,
                test_used: cfg.test.as_str().to_string(),
                null_rate: cfg.null_rate,
                alt_rate: cfg.alt_rate,
                alpha: cfg.alpha,
                statistic: max_z,
                ci: [0.0, 1.0],
            })
        }
    }
}

/// Parses JSONL records into failure observations in `[0.0, 1.0]`.
///
/// Accepts lines such as `{"pass": true}`, `{"failed": false}`, `{"value": 1.0}`, or
/// `{"score": 0.0}`. When `field` is `None`, auto-detects boolean fail/pass keys then numeric keys.
pub fn parse_jsonl_observations<R: BufRead>(
    reader: R,
    field: Option<&str>,
    higher_is_failure: Option<bool>,
) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res.map_err(|e| format!("failed to read line {}: {e}", line_idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .map_err(|e| format!("invalid JSON on line {}: {e}", line_idx + 1))?;
        let obj = val
            .as_object()
            .ok_or_else(|| format!("line {} must be a JSON object", line_idx + 1))?;

        let obs = if let Some(key) = field {
            let v = obj
                .get(key)
                .ok_or_else(|| format!("line {} missing field '{key}'", line_idx + 1))?;
            value_to_obs(v, key, higher_is_failure, line_idx + 1)?
        } else if let Some((k, v)) = ["failed", "fail", "error", "regressed"]
            .iter()
            .find_map(|k| obj.get(*k).map(|v| (*k, v)))
        {
            value_to_obs(v, k, Some(true), line_idx + 1)?
        } else if let Some((k, v)) = ["pass", "passed", "ok", "success"]
            .iter()
            .find_map(|k| obj.get(*k).map(|v| (*k, v)))
        {
            value_to_obs(v, k, higher_is_failure.or(Some(false)), line_idx + 1)?
        } else if let Some((k, v)) = ["failure", "x", "value", "score"]
            .iter()
            .find_map(|k| obj.get(*k).map(|v| (*k, v)))
        {
            value_to_obs(v, k, higher_is_failure.or(Some(true)), line_idx + 1)?
        } else {
            return Err(format!(
                "line {} missing recognized key (pass/failed/score/value); use --field",
                line_idx + 1
            ));
        };

        out.push(obs);
    }
    if out.is_empty() {
        return Err("input JSONL stream is empty".to_string());
    }
    Ok(out)
}

fn value_to_obs(
    v: &serde_json::Value,
    key: &str,
    higher_is_failure: Option<bool>,
    line_no: usize,
) -> Result<f64, String> {
    let raw = match v {
        serde_json::Value::Bool(b) => {
            let pass_style = matches!(key, "pass" | "passed" | "ok" | "success");
            let fail_is_one = higher_is_failure.unwrap_or(!pass_style);
            if fail_is_one {
                if *b {
                    1.0
                } else {
                    0.0
                }
            } else if *b {
                0.0
            } else {
                1.0
            }
        }
        serde_json::Value::Number(num) => {
            let x = num
                .as_f64()
                .ok_or_else(|| format!("line {line_no} field '{key}' is not a valid float"))?;
            if !x.is_finite() || !(0.0..=1.0).contains(&x) {
                return Err(format!(
                    "line {line_no} field '{key}'={x} must lie in [0, 1]"
                ));
            }
            if higher_is_failure == Some(false) {
                1.0 - x
            } else {
                x
            }
        }
        _ => {
            return Err(format!(
                "line {line_no} field '{key}' must be bool or float in [0, 1]"
            ));
        }
    };
    Ok(raw)
}

/// Acklam rational inverse normal CDF for upper tail `p in (0, 0.5]`.
fn inv_normal_upper(p: f64) -> f64 {
    let q = (p.clamp(1e-12, 0.5)).ln() * -2.0;
    let t = q.sqrt();
    // Beasley-Springer / Abramowitz-Stegun 26.2.23 high-accuracy rational approx
    const C0: f64 = 2.515_517;
    const C1: f64 = 0.802_853;
    const C2: f64 = 0.010_328;
    const D1: f64 = 1.432_788;
    const D2: f64 = 0.189_269;
    const D3: f64 = 0.001_308;
    t - (C0 + C1 * t + C2 * t * t) / (1.0 + D1 * t + D2 * t * t + D3 * t * t * t)
}
