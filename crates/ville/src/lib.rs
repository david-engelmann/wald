#![forbid(unsafe_code)]
//! Anytime-valid betting e-processes, confidence sequences, and sequential resetting detectors.
//!
//! `ville` constructs nonnegative test supermartingales (`M_t`) for bounded observations
//! `X_t in [0, 1]` using strictly predictable betting fractions (`ons`, `kelly`, `mixture`),
//! guaranteeing `P_{H_0}(exists t >= 1 : M_t >= 1 / alpha) <= alpha` by Ville's inequality.
//!
//! # Quickstart
//!
//! ```rust
//! use ville::{EProcess, ResettingEProcess, Side, Strategy};
//!
//! let mut auditor = EProcess::new(0.15, 0.05, Side::Greater, Strategy::Ons, 200).unwrap();
//! let status = auditor.update_batch(&[0.0, 1.0, 1.0, 1.0, 0.0, 1.0]).unwrap();
//! assert!(status.e_value >= 1.0);
//! assert!(status.ci_low <= status.ci_high);
//!
//! let mut detector = ResettingEProcess::new(0.15, 20.0, Side::Greater, Strategy::Ons).unwrap();
//! let det = detector.update(1.0).unwrap();
//! assert_eq!(det.n, 1);
//! ```

use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

const BET_CAP_C: f64 = 0.75;
const MIXTURE_K: usize = 20;

/// Errors returned by `ville` constructors and sequential update routines.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum VilleError {
    #[error("invalid null_mean: {0} (must be finite and strictly in (0, 1))")]
    InvalidNullMean(f64),
    #[error("invalid alpha: {0} (must be finite and strictly in (0, 1))")]
    InvalidAlpha(f64),
    #[error("invalid threshold: {0} (must be finite and > 1.0)")]
    InvalidThreshold(f64),
    #[error("invalid cs_grid_size: {0} (must be in [2, 100000])")]
    InvalidGridSize(usize),
    #[error("invalid side: '{0}' (expected 'greater', 'less', or 'two_sided')")]
    InvalidSide(String),
    #[error("invalid strategy: '{0}' (expected 'ons', 'kelly', or 'mixture')")]
    InvalidStrategy(String),
    #[error("invalid observation: {0} (must be finite and in [0, 1])")]
    InvalidObservation(f64),
}

/// Hypothesis test direction for [`EProcess`] and [`ResettingEProcess`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    /// Tests `H_0: E[X_t | F_{t-1}] <= mu_0` against upper alternatives `> mu_0`.
    Greater,
    /// Tests `H_0: E[X_t | F_{t-1}] >= mu_0` against lower alternatives `< mu_0`.
    Less,
    /// Tests `H_0: E[X_t | F_{t-1}] = mu_0` against two-sided alternatives `!= mu_0`.
    TwoSided,
}

impl Side {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Greater => "greater",
            Self::Less => "less",
            Self::TwoSided => "two_sided",
        }
    }
}

impl FromStr for Side {
    type Err = VilleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "greater" => Ok(Self::Greater),
            "less" => Ok(Self::Less),
            "two_sided" => Ok(Self::TwoSided),
            other => Err(VilleError::InvalidSide(other.to_owned())),
        }
    }
}

/// Predictable betting strategy for supermartingale construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Strategy {
    Ons,
    Kelly,
    Mixture,
}

impl Strategy {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ons => "ons",
            Self::Kelly => "kelly",
            Self::Mixture => "mixture",
        }
    }
}

impl FromStr for Strategy {
    type Err = VilleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "ons" => Ok(Self::Ons),
            "kelly" => Ok(Self::Kelly),
            "mixture" => Ok(Self::Mixture),
            other => Err(VilleError::InvalidStrategy(other.to_owned())),
        }
    }
}

/// Anytime-valid sequential audit snapshot returned by [`EProcess`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditStatus {
    pub n: usize,
    pub e_value: f64,
    pub log_wealth: f64,
    pub max_e_value: f64,
    pub rejected: bool,
    pub ci_low: f64,
    pub ci_high: f64,
}

/// Sequential change-detection snapshot returned by [`ResettingEProcess`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectorStatus {
    pub n: usize,
    pub e_value: f64,
    pub log_wealth: f64,
    pub max_e_value: f64,
    pub alarm: bool,
}

fn log_sum_exp(values: &[f64]) -> f64 {
    let mut max_val = f64::NEG_INFINITY;
    for &v in values {
        if v > max_val {
            max_val = v;
        }
    }
    if !max_val.is_finite() {
        return max_val;
    }
    let sum_exp: f64 = values.iter().map(|&v| (v - max_val).exp()).sum();
    max_val + sum_exp.ln()
}

fn log_avg_two(a: f64, b: f64) -> f64 {
    if a == f64::INFINITY || b == f64::INFINITY {
        return f64::INFINITY;
    }
    if a == f64::NEG_INFINITY && b == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln() - std::f64::consts::LN_2
}

fn ons_step_coeff() -> f64 {
    2.0 / (2.0 - 3.0_f64.ln())
}

#[derive(Debug, Clone)]
struct MixtureState {
    lambdas: [f64; MIXTURE_K],
    comp_log_wealth: [f64; MIXTURE_K],
}

#[derive(Debug, Clone)]
enum BettorState {
    Ons {
        lambda: f64,
        a: f64,
    },
    Kelly {
        lambda: f64,
        count: usize,
        sum_x: f64,
        sum_sq_dev: f64,
    },
    Mixture(Box<MixtureState>),
}

impl BettorState {
    fn new(strategy: Strategy, mu_0: f64) -> Self {
        let max_lambda = BET_CAP_C / mu_0;
        match strategy {
            Strategy::Ons => Self::Ons {
                lambda: 0.0,
                a: 1.0,
            },
            Strategy::Kelly => Self::Kelly {
                lambda: 0.0,
                count: 0,
                sum_x: 0.0,
                sum_sq_dev: 0.0,
            },
            Strategy::Mixture => {
                let mut lambdas = [0.0; MIXTURE_K];
                for (i, slot) in lambdas.iter_mut().enumerate() {
                    *slot = ((i + 1) as f64 / (MIXTURE_K as f64)) * max_lambda;
                }
                Self::Mixture(Box::new(MixtureState {
                    lambdas,
                    comp_log_wealth: [0.0; MIXTURE_K],
                }))
            }
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Ons { lambda, a } => {
                *lambda = 0.0;
                *a = 1.0;
            }
            Self::Kelly {
                lambda,
                count,
                sum_x,
                sum_sq_dev,
            } => {
                *lambda = 0.0;
                *count = 0;
                *sum_x = 0.0;
                *sum_sq_dev = 0.0;
            }
            Self::Mixture(state) => {
                state.comp_log_wealth = [0.0; MIXTURE_K];
            }
        }
    }

    /// Predictable bet `lambda_t in [0, c / mu_0]` determined strictly prior to seeing `X_t`.
    fn current_bet(&self) -> f64 {
        match self {
            Self::Ons { lambda, .. } | Self::Kelly { lambda, .. } => *lambda,
            Self::Mixture(state) => {
                let lse = log_sum_exp(&state.comp_log_wealth);
                state
                    .lambdas
                    .iter()
                    .zip(state.comp_log_wealth.iter())
                    .map(|(&lam, &lw)| (lw - lse).exp() * lam)
                    .sum()
            }
        }
    }

    /// Apply observation `x in [0, 1]` against upper null `mu_0` and return new log-wealth increment.
    fn step(&mut self, x: f64, mu_0: f64) -> f64 {
        let max_lambda = BET_CAP_C / mu_0;
        let diff = x - mu_0;
        match self {
            Self::Ons { lambda, a } => {
                let lam_t = *lambda;
                let inc = (lam_t * diff).ln_1p();
                let z = diff / (1.0 + lam_t * diff);
                *a += z * z;
                *lambda = (lam_t + ons_step_coeff() * (z / *a)).clamp(0.0, max_lambda);
                inc
            }
            Self::Kelly {
                lambda,
                count,
                sum_x,
                sum_sq_dev,
            } => {
                let lam_t = *lambda;
                let inc = (lam_t * diff).ln_1p();

                // Update predictable empirical Bernstein / plug-in Kelly statistics for step t + 1.
                let prev_mean = if *count == 0 {
                    mu_0
                } else {
                    (*sum_x + mu_0) / ((*count + 1) as f64)
                };
                *count += 1;
                *sum_x += x;
                let new_reg_mean = (*sum_x + mu_0) / ((*count + 1) as f64);
                *sum_sq_dev += (x - prev_mean) * (x - new_reg_mean);

                let denom_n = (*count + 1) as f64;
                let reg_var = (0.25 + *sum_sq_dev) / denom_n;
                let drift = new_reg_mean - mu_0;
                let raw_kelly = drift / (reg_var + drift * drift);
                *lambda = raw_kelly.clamp(0.0, max_lambda);
                inc
            }
            Self::Mixture(state) => {
                let prev_lse = log_sum_exp(&state.comp_log_wealth);
                for (lam, lw) in state.lambdas.iter().zip(state.comp_log_wealth.iter_mut()) {
                    *lw += (lam * diff).ln_1p();
                }
                let next_lse = log_sum_exp(&state.comp_log_wealth);
                next_lse - prev_lse
            }
        }
    }
}

#[derive(Debug, Clone)]
struct UpperProcess {
    mu_0: f64,
    log_wealth: f64,
    bettor: BettorState,
}

impl UpperProcess {
    fn new(mu_0: f64, strategy: Strategy) -> Self {
        Self {
            mu_0,
            log_wealth: 0.0,
            bettor: BettorState::new(strategy, mu_0),
        }
    }

    fn current_bet(&self) -> f64 {
        self.bettor.current_bet()
    }

    fn update(&mut self, x: f64) -> f64 {
        let inc = self.bettor.step(x, self.mu_0);
        self.log_wealth += inc;
        self.log_wealth
    }
}

#[derive(Debug, Clone)]
struct InteriorGridPoint {
    mu: f64,
    pos: UpperProcess,
    neg: UpperProcess,
}

impl InteriorGridPoint {
    fn update(&mut self, x: f64) {
        self.pos.update(x);
        self.neg.update(1.0 - x);
    }

    fn log_wealth(&self) -> f64 {
        log_avg_two(self.pos.log_wealth, self.neg.log_wealth)
    }
}

/// Anytime-valid sequential e-process auditor and confidence sequence tracker.
#[derive(Debug, Clone)]
pub struct EProcess {
    null_mean: f64,
    alpha: f64,
    log_threshold: f64,
    side: Side,
    strategy: Strategy,
    cs_grid_size: usize,
    n: usize,
    pos_proc: Option<UpperProcess>,
    neg_proc: Option<UpperProcess>,
    log_wealth: f64,
    max_log_wealth: f64,
    zero_rejected: bool,
    one_rejected: bool,
    interior_grid: Vec<InteriorGridPoint>,
}

impl EProcess {
    /// Construct a new [`EProcess`].
    pub fn new(
        null_mean: f64,
        alpha: f64,
        side: Side,
        strategy: Strategy,
        cs_grid_size: usize,
    ) -> Result<Self, VilleError> {
        if !null_mean.is_finite() || null_mean <= 0.0 || null_mean >= 1.0 {
            return Err(VilleError::InvalidNullMean(null_mean));
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(VilleError::InvalidAlpha(alpha));
        }
        if !(2..=100_000).contains(&cs_grid_size) {
            return Err(VilleError::InvalidGridSize(cs_grid_size));
        }

        let pos_proc = match side {
            Side::Greater | Side::TwoSided => Some(UpperProcess::new(null_mean, strategy)),
            Side::Less => None,
        };
        let neg_proc = match side {
            Side::Less | Side::TwoSided => Some(UpperProcess::new(1.0 - null_mean, strategy)),
            Side::Greater => None,
        };

        let mut interior_grid = Vec::with_capacity(cs_grid_size - 1);
        for g in 1..cs_grid_size {
            let mu = (g as f64) / (cs_grid_size as f64);
            interior_grid.push(InteriorGridPoint {
                mu,
                pos: UpperProcess::new(mu, strategy),
                neg: UpperProcess::new(1.0 - mu, strategy),
            });
        }

        Ok(Self {
            null_mean,
            alpha,
            log_threshold: -alpha.ln(),
            side,
            strategy,
            cs_grid_size,
            n: 0,
            pos_proc,
            neg_proc,
            log_wealth: 0.0,
            max_log_wealth: 0.0,
            zero_rejected: false,
            one_rejected: false,
            interior_grid,
        })
    }

    #[must_use]
    pub const fn null_mean(&self) -> f64 {
        self.null_mean
    }

    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    #[must_use]
    pub const fn side(&self) -> Side {
        self.side
    }

    #[must_use]
    pub const fn strategy(&self) -> Strategy {
        self.strategy
    }

    #[must_use]
    pub const fn cs_grid_size(&self) -> usize {
        self.cs_grid_size
    }

    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Return the strictly `F_{t-1}`-predictable betting fraction(s) `(lambda_pos, lambda_neg)`
    /// that will be applied to the next observation `X_t`.
    #[must_use]
    pub fn predictable_bets(&self) -> (Option<f64>, Option<f64>) {
        (
            self.pos_proc.as_ref().map(UpperProcess::current_bet),
            self.neg_proc.as_ref().map(UpperProcess::current_bet),
        )
    }

    fn step_unchecked(&mut self, value: f64) {
        self.n += 1;
        let lw = match (&mut self.pos_proc, &mut self.neg_proc) {
            (Some(pos), None) => pos.update(value),
            (None, Some(neg)) => neg.update(1.0 - value),
            (Some(pos), Some(neg)) => log_avg_two(pos.update(value), neg.update(1.0 - value)),
            (None, None) => unreachable!(),
        };
        self.log_wealth = lw;
        if lw > self.max_log_wealth {
            self.max_log_wealth = lw;
        }
        if value > 0.0 {
            self.zero_rejected = true;
        }
        if value < 1.0 {
            self.one_rejected = true;
        }
        for gp in &mut self.interior_grid {
            gp.update(value);
        }
    }

    /// Return the current [`AuditStatus`] without consuming a new observation.
    #[must_use]
    pub fn status(&self) -> AuditStatus {
        let mut low: Option<f64> = None;
        let mut high: Option<f64> = None;
        let mut min_lw = f64::INFINITY;
        let mut min_mu = self.null_mean;

        if !self.zero_rejected {
            low = Some(0.0);
            high = Some(0.0);
            min_lw = 0.0;
            min_mu = 0.0;
        }

        for gp in &self.interior_grid {
            let lw = gp.log_wealth();
            if lw < min_lw {
                min_lw = lw;
                min_mu = gp.mu;
            }
            if lw < self.log_threshold {
                if low.is_none() {
                    low = Some(gp.mu);
                }
                high = Some(gp.mu);
            }
        }

        if !self.one_rejected {
            if 0.0 < min_lw {
                min_mu = 1.0;
            }
            if low.is_none() {
                low = Some(1.0);
            }
            high = Some(1.0);
        }

        let (ci_low, ci_high) = match (low, high) {
            (Some(l), Some(h)) => (l, h),
            _ => (min_mu, min_mu),
        };

        AuditStatus {
            n: self.n,
            e_value: self.log_wealth.exp(),
            log_wealth: self.log_wealth,
            max_e_value: self.max_log_wealth.exp(),
            rejected: self.max_log_wealth >= self.log_threshold,
            ci_low,
            ci_high,
        }
    }

    /// Update the e-process and confidence sequence with a single observation `value in [0, 1]`.
    pub fn update(&mut self, value: f64) -> Result<AuditStatus, VilleError> {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(VilleError::InvalidObservation(value));
        }
        self.step_unchecked(value);
        Ok(self.status())
    }

    /// Atomically update the e-process with a slice of observations `values` in `[0, 1]`.
    pub fn update_batch(&mut self, values: &[f64]) -> Result<AuditStatus, VilleError> {
        for &v in values {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(VilleError::InvalidObservation(v));
            }
        }
        for &v in values {
            self.step_unchecked(v);
        }
        Ok(self.status())
    }
}

#[derive(Debug, Clone)]
struct ResettingUpper {
    mu_0: f64,
    log_wealth: f64,
    bettor: BettorState,
}

impl ResettingUpper {
    fn new(mu_0: f64, strategy: Strategy) -> Self {
        Self {
            mu_0,
            log_wealth: 0.0,
            bettor: BettorState::new(strategy, mu_0),
        }
    }

    fn reset(&mut self) {
        self.log_wealth = 0.0;
        self.bettor.reset();
    }

    fn update(&mut self, x: f64) -> f64 {
        let base = self.log_wealth.max(0.0);
        let lam_before = self.bettor.current_bet();
        let inc = self.bettor.step(x, self.mu_0);
        let next_lw = base + inc;
        self.log_wealth = next_lw;

        // If excursion fell below 1.0 (log_wealth < 0) or has not yet started (lam_before == 0 && x <= mu_0),
        // reset predictable excursion statistics so pre-change baseline noise never dilutes sensitivity.
        if next_lw < 0.0 || (base == 0.0 && lam_before == 0.0 && x <= self.mu_0) {
            self.bettor.reset();
        }
        self.log_wealth
    }
}

/// CUSUM-style sequential resetting e-detector for regime-shift monitoring.
#[derive(Debug, Clone)]
pub struct ResettingEProcess {
    null_mean: f64,
    threshold: f64,
    log_threshold: f64,
    side: Side,
    strategy: Strategy,
    n: usize,
    pos: Option<ResettingUpper>,
    neg: Option<ResettingUpper>,
    log_wealth: f64,
    max_log_wealth: f64,
}

impl ResettingEProcess {
    /// Construct a new [`ResettingEProcess`].
    pub fn new(
        null_mean: f64,
        threshold: f64,
        side: Side,
        strategy: Strategy,
    ) -> Result<Self, VilleError> {
        if !null_mean.is_finite() || null_mean <= 0.0 || null_mean >= 1.0 {
            return Err(VilleError::InvalidNullMean(null_mean));
        }
        if !threshold.is_finite() || threshold <= 1.0 {
            return Err(VilleError::InvalidThreshold(threshold));
        }

        let pos = match side {
            Side::Greater | Side::TwoSided => Some(ResettingUpper::new(null_mean, strategy)),
            Side::Less => None,
        };
        let neg = match side {
            Side::Less | Side::TwoSided => Some(ResettingUpper::new(1.0 - null_mean, strategy)),
            Side::Greater => None,
        };

        Ok(Self {
            null_mean,
            threshold,
            log_threshold: threshold.ln(),
            side,
            strategy,
            n: 0,
            pos,
            neg,
            log_wealth: 0.0,
            max_log_wealth: 0.0,
        })
    }

    #[must_use]
    pub const fn null_mean(&self) -> f64 {
        self.null_mean
    }

    #[must_use]
    pub const fn threshold(&self) -> f64 {
        self.threshold
    }

    #[must_use]
    pub const fn side(&self) -> Side {
        self.side
    }

    #[must_use]
    pub const fn strategy(&self) -> Strategy {
        self.strategy
    }

    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Reset detector wealth and excursion statistics to initial baseline (`W_0 = 1.0`).
    pub fn reset(&mut self) {
        self.n = 0;
        self.log_wealth = 0.0;
        self.max_log_wealth = 0.0;
        if let Some(pos) = &mut self.pos {
            pos.reset();
        }
        if let Some(neg) = &mut self.neg {
            neg.reset();
        }
    }

    /// Update the resetting e-detector with a single observation `value in [0, 1]`.
    pub fn update(&mut self, value: f64) -> Result<DetectorStatus, VilleError> {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(VilleError::InvalidObservation(value));
        }
        self.n += 1;
        let lw = match (&mut self.pos, &mut self.neg) {
            (Some(pos), None) => pos.update(value),
            (None, Some(neg)) => neg.update(1.0 - value),
            (Some(pos), Some(neg)) => log_avg_two(pos.update(value), neg.update(1.0 - value)),
            (None, None) => unreachable!(),
        };
        self.log_wealth = lw;
        if lw > self.max_log_wealth {
            self.max_log_wealth = lw;
        }
        Ok(DetectorStatus {
            n: self.n,
            e_value: lw.exp(),
            log_wealth: lw,
            max_e_value: self.max_log_wealth.exp(),
            alarm: lw >= self.log_threshold,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn splitmix64(mut x: u64) -> u64 {
        x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    fn rand_u01(state: &mut u64) -> f64 {
        *state = state.wrapping_add(1);
        let z = splitmix64(*state);
        ((z >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    #[test]
    fn strict_predictability_across_strategies() {
        let history = [0.0, 1.0, 0.2, 0.8, 0.4, 0.9, 0.1];
        for strat in [Strategy::Ons, Strategy::Kelly, Strategy::Mixture] {
            let mut base = EProcess::new(0.30, 0.05, Side::Greater, strat, 50).unwrap();
            base.update_batch(&history).unwrap();
            let prev_lw = base.status().log_wealth;
            let (Some(lam_pred), None) = base.predictable_bets() else {
                panic!("expected positive predictable bet");
            };

            for x_probe in [0.0, 0.15, 0.50, 0.85, 1.0] {
                let mut cloned = base.clone();
                // Predictable bet before update is identical regardless of upcoming x_probe.
                assert_eq!(cloned.predictable_bets().0, Some(lam_pred));
                let st = cloned.update(x_probe).unwrap();
                let ratio = (st.log_wealth - prev_lw).exp();
                let implied_lam = (ratio - 1.0) / (x_probe - 0.30);
                assert!((implied_lam - lam_pred).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn monte_carlo_anytime_type_i_error_control() {
        let mu_0 = 0.20;
        let alpha = 0.05;
        let n_streams = 2_000;
        let horizon = 300;
        let mut rng = 42_u64;
        let mut false_rejections = 0_usize;

        for _ in 0..n_streams {
            // Test core supermartingale directly via compact CS grid to keep unit tests fast.
            let mut proc = EProcess::new(mu_0, alpha, Side::Greater, Strategy::Ons, 10).unwrap();
            for _ in 0..horizon {
                let x = if rand_u01(&mut rng) < mu_0 { 1.0 } else { 0.0 };
                let st = proc.update(x).unwrap();
                if st.rejected {
                    false_rejections += 1;
                    break;
                }
            }
        }
        let rate = (false_rejections as f64) / (n_streams as f64);
        assert!(
            rate <= alpha + 0.015,
            "anytime false rejection rate too high: {rate}"
        );
    }

    #[test]
    fn confidence_sequence_simultaneous_coverage() {
        let true_mu = 0.35;
        let alpha = 0.05;
        let n_streams = 400;
        let horizon = 300;
        let mut rng = 9_999_u64;
        let mut covered_all_t = 0_usize;

        for _ in 0..n_streams {
            let mut proc = EProcess::new(0.50, alpha, Side::TwoSided, Strategy::Ons, 200).unwrap();
            let mut ok = true;
            for _ in 0..horizon {
                let x = if rand_u01(&mut rng) < true_mu {
                    1.0
                } else {
                    0.0
                };
                let st = proc.update(x).unwrap();
                if true_mu < st.ci_low - 1e-12 || true_mu > st.ci_high + 1e-12 {
                    ok = false;
                    break;
                }
            }
            if ok {
                covered_all_t += 1;
            }
        }
        let coverage = (covered_all_t as f64) / (n_streams as f64);
        assert!(
            coverage >= 1.0 - alpha - 0.02,
            "simultaneous coverage below 1 - alpha: {coverage}"
        );
    }

    #[test]
    fn resetting_detector_catches_mid_stream_shift() {
        let mut det = ResettingEProcess::new(0.15, 20.0, Side::Greater, Strategy::Ons).unwrap();
        let mut rng = 123_456_u64;
        let mut alarm_step: Option<usize> = None;

        for t in 1..=300 {
            let p = if t <= 150 { 0.10 } else { 0.40 };
            let x = if rand_u01(&mut rng) < p { 1.0 } else { 0.0 };
            let st = det.update(x).unwrap();
            if st.alarm && alarm_step.is_none() {
                alarm_step = Some(t);
                break;
            }
        }
        let detected_at = alarm_step.expect("detector should trigger after regime shift");
        assert!(
            detected_at > 150 && detected_at <= 230,
            "detected_at={detected_at}"
        );
    }
}
