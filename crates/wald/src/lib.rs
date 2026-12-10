#![forbid(unsafe_code)]
#![warn(missing_docs)]
//! Anytime-valid betting e-processes, intersection confidence sequences, two-sample sequential
//! A/B auditors, CUSUM & Shiryaev-Roberts drift detectors, and e-BH FDR control.
//!
//! `wald` constructs nonnegative test supermartingales (`M_t`) for bounded observations
//! `X_t in [0, 1]` using strictly predictable betting fractions (`ons`, `kelly`, `mixture`),
//! guaranteeing `P_{H_0}(exists t >= 1 : M_t >= 1 / alpha) <= alpha` by Ville's inequality.
//!
//! # Install
//!
//! ```sh
//! cargo add wald
//! ```
//!
//! Python bindings are available via `pip install wald-ai` (`import wald`).
//!
//! # Quickstart
//!
//! ```rust
//! use wald::{ebh_discoveries, EProcess, ResettingEProcess, Side, Strategy, TwoSampleEProcess};
//!
//! let mut auditor = EProcess::new(0.15, 0.05, Side::Greater, Strategy::Ons, 200).unwrap();
//! let status = auditor.update_batch(&[0.0, 1.0, 1.0, 1.0, 0.0, 1.0]).unwrap();
//! assert!(status.e_value >= 1.0);
//! assert!(status.ci_low <= status.ci_high);
//!
//! let mut ab = TwoSampleEProcess::new(0.0, 0.05, Side::Greater, Strategy::Ons, 100).unwrap();
//! let ab_st = ab.update(0.2, 0.9).unwrap();
//! assert!(ab_st.ci_low <= ab_st.ci_high);
//!
//! let mut detector = ResettingEProcess::new(0.15, 20.0, Side::Greater, Strategy::Ons).unwrap();
//! assert_eq!(detector.update(1.0).unwrap().n, 1);
//!
//! let hits = ebh_discoveries(&[0.4, 45.0, 1.2, 60.0], 0.05).unwrap();
//! assert_eq!(hits, vec![1, 3]);
//! ```

use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub mod cli;

#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
mod readme_doctests {}

const BET_CAP_C: f64 = 0.75;
const MIXTURE_K: usize = 20;
const SNAP_EPROC: &[u8; 4] = b"VLE2";
const SNAP_LAZY: &[u8; 4] = b"VLL2";
const SNAP_RESET: &[u8; 4] = b"VLR2";
const SNAP_SR: &[u8; 4] = b"VLS2";
const SNAP_TWOSAMP: &[u8; 4] = b"VLT2";

/// Errors returned by `wald` constructors, sequential updates, multiple testing, and snapshots.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum WaldError {
    /// `null_mean` is not finite or not strictly between 0 and 1.
    #[error("invalid null_mean: {0} (must be finite and strictly in (0, 1))")]
    InvalidNullMean(f64),
    /// `null_margin` is not finite or not strictly between -1 and 1.
    #[error("invalid null_margin: {0} (must be finite and strictly in (-1, 1))")]
    InvalidNullMargin(f64),
    /// `alpha` is not finite or not strictly between 0 and 1.
    #[error("invalid alpha: {0} (must be finite and strictly in (0, 1))")]
    InvalidAlpha(f64),
    /// A detector threshold is not finite or not greater than 1.
    #[error("invalid threshold: {0} (must be finite and > 1.0)")]
    InvalidThreshold(f64),
    /// `cs_grid_size` is neither 0 nor between 2 and 100000.
    #[error("invalid cs_grid_size: {0} (must be 0 or in [2, 100000])")]
    InvalidGridSize(usize),
    /// A side string is not `"greater"`, `"less"`, or `"two_sided"`.
    #[error("invalid side: '{0}' (expected 'greater', 'less', or 'two_sided')")]
    InvalidSide(String),
    /// A strategy string is not `"ons"`, `"kelly"`, or `"mixture"`.
    #[error("invalid strategy: '{0}' (expected 'ons', 'kelly', or 'mixture')")]
    InvalidStrategy(String),
    /// An observation is not finite or lies outside [0, 1].
    #[error("invalid observation: {0} (must be finite and in [0, 1])")]
    InvalidObservation(f64),
    /// An e-value passed to [`ebh_discoveries`] or [`merge_e_values`] is negative or not finite.
    #[error("invalid e-value at index {index}: {value} (must be finite and >= 0)")]
    InvalidEValue {
        /// Position of the offending e-value in the input slice.
        index: usize,
        /// The offending value.
        value: f64,
    },
    /// A merge rule string is not `"average"` or `"product"`.
    #[error("invalid merge rule: '{0}' (expected 'average' or 'product')")]
    InvalidMergeRule(String),
    /// [`merge_e_values`] was given an empty slice.
    #[error("cannot merge an empty set of e-values")]
    EmptyEValues,
    /// A binary snapshot could not be decoded, with the reason given.
    #[error("invalid or corrupted binary snapshot: {0}")]
    InvalidSnapshot(&'static str),
}

/// Hypothesis test direction for [`EProcess`], [`TwoSampleEProcess`], [`ResettingEProcess`], and [`ShiryaevRobertsDetector`].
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
    /// Lowercase name, the same string that `from_str` accepts.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Greater => "greater",
            Self::Less => "less",
            Self::TwoSided => "two_sided",
        }
    }

    const fn to_tag(self) -> u8 {
        match self {
            Self::Greater => 0,
            Self::Less => 1,
            Self::TwoSided => 2,
        }
    }

    const fn from_tag(tag: u8) -> Result<Self, WaldError> {
        match tag {
            0 => Ok(Self::Greater),
            1 => Ok(Self::Less),
            2 => Ok(Self::TwoSided),
            _ => Err(WaldError::InvalidSnapshot("unknown Side tag")),
        }
    }
}

impl FromStr for Side {
    type Err = WaldError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "greater" => Ok(Self::Greater),
            "less" => Ok(Self::Less),
            "two_sided" => Ok(Self::TwoSided),
            other => Err(WaldError::InvalidSide(other.to_owned())),
        }
    }
}

/// Predictable betting strategy for supermartingale construction.
///
/// Every strategy sizes the next bet from past observations only, so all three keep the
/// same false-alarm guarantee. They differ in how quickly wealth grows when the null is
/// false. `examples/strategies.rs` runs all three on the same seeded streams and prints
/// the rollout at which each first rejects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Strategy {
    /// Online Newton Step updates to the bet after each observation.
    Ons,
    /// Plug-in Kelly fraction from the running mean and variance of past observations.
    Kelly,
    /// Equal-weight mixture over 20 fixed bets spread up to the bet cap.
    Mixture,
}

impl Strategy {
    /// Lowercase name, the same string that `from_str` accepts.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ons => "ons",
            Self::Kelly => "kelly",
            Self::Mixture => "mixture",
        }
    }

    const fn to_tag(self) -> u8 {
        match self {
            Self::Ons => 0,
            Self::Kelly => 1,
            Self::Mixture => 2,
        }
    }

    const fn from_tag(tag: u8) -> Result<Self, WaldError> {
        match tag {
            0 => Ok(Self::Ons),
            1 => Ok(Self::Kelly),
            2 => Ok(Self::Mixture),
            _ => Err(WaldError::InvalidSnapshot("unknown Strategy tag")),
        }
    }
}

impl FromStr for Strategy {
    type Err = WaldError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "ons" => Ok(Self::Ons),
            "kelly" => Ok(Self::Kelly),
            "mixture" => Ok(Self::Mixture),
            other => Err(WaldError::InvalidStrategy(other.to_owned())),
        }
    }
}

/// Rule for merging a set of e-values into a single e-value
/// ([`merge_e_values`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MergeRule {
    /// Arithmetic mean: a valid e-value under arbitrary dependence
    /// between the merged e-values (Vovk & Wang, 2021).
    Average,
    /// Product: a valid e-value when the merged e-values are
    /// independent (more generally, when they form a test martingale
    /// in sequence). Under dependence the product can overstate the
    /// evidence; use [`MergeRule::Average`] when in doubt.
    Product,
}

impl MergeRule {
    /// The rule's string form, `"average"` or `"product"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Average => "average",
            Self::Product => "product",
        }
    }
}

impl FromStr for MergeRule {
    type Err = WaldError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "average" => Ok(Self::Average),
            "product" => Ok(Self::Product),
            other => Err(WaldError::InvalidMergeRule(other.to_owned())),
        }
    }
}

/// Neumaier compensated floating-point accumulator preventing `O(T * eps)` drift over long streams.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    #[inline]
    fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.comp += (self.sum - t) + value;
        } else {
            self.comp += (value - t) + self.sum;
        }
        self.sum = t;
    }

    #[inline]
    fn total(self) -> f64 {
        self.sum + self.comp
    }

    #[inline]
    fn reset(&mut self) {
        self.sum = 0.0;
        self.comp = 0.0;
    }
}

/// Anytime-valid sequential audit snapshot returned by [`EProcess`] and [`TwoSampleEProcess`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditStatus {
    /// Number of observations consumed so far.
    pub n: usize,
    /// Current e-process value `M_t`.
    ///
    /// It can fall again after the test rejects. That does not undo the rejection, which is
    /// decided by `max_e_value`. Ville's inequality bounds the chance that the wealth ever
    /// reaches `1 / alpha` under the null, so the first crossing is a valid stopping point.
    pub e_value: f64,
    /// Natural log of `e_value`.
    pub log_wealth: f64,
    /// Largest e-process value seen at any time so far.
    pub max_e_value: f64,
    /// Whether `max_e_value` has reached `1 / alpha`. Once true it stays true.
    pub rejected: bool,
    /// Lower end of the anytime-valid confidence sequence. Fixed at 0 when `cs_grid_size` is 0.
    pub ci_low: f64,
    /// Upper end of the anytime-valid confidence sequence. Fixed at 1 when `cs_grid_size` is 0.
    pub ci_high: f64,
}

/// Sequential change-detection snapshot returned by [`ResettingEProcess`] and [`ShiryaevRobertsDetector`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectorStatus {
    /// Number of observations since construction or the last reset.
    pub n: usize,
    /// Current detector statistic.
    pub e_value: f64,
    /// Natural log of `e_value`.
    pub log_wealth: f64,
    /// Largest detector statistic seen since construction or the last reset.
    pub max_e_value: f64,
    /// Whether the current statistic is at or above the threshold.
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

#[inline]
fn log_avg_two(a: f64, b: f64) -> f64 {
    if a == f64::INFINITY || b == f64::INFINITY {
        return f64::INFINITY;
    }
    if a == f64::NEG_INFINITY && b == f64::NEG_INFINITY {
        return f64::NEG_INFINITY;
    }
    let m = a.max(b);
    m + (1.0 + (-(a - b).abs()).exp()).ln() - std::f64::consts::LN_2
}

/// Compute `ln(1 + exp(x))` without overflow (`softplus`).
#[inline]
fn log_1p_exp(x: f64) -> f64 {
    if x == f64::NEG_INFINITY {
        0.0
    } else if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
fn ons_step_coeff() -> f64 {
    2.0 / (2.0 - 3.0_f64.ln())
}

// ---------------------------------------------------------------------------
// Compact binary snapshot reader/writer (zero external dependencies)
// ---------------------------------------------------------------------------
struct ByteWriter {
    buf: Vec<u8>,
}

impl ByteWriter {
    fn with_magic(magic: &[u8; 4]) -> Self {
        let mut buf = Vec::with_capacity(128);
        buf.extend_from_slice(magic);
        Self { buf }
    }
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }
    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }
    fn f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn sum(&mut self, s: NeumaierSum) {
        self.f64(s.sum);
        self.f64(s.comp);
    }
    fn bytes(&mut self, b: &[u8]) {
        self.usize(b.len());
        self.buf.extend_from_slice(b);
    }
}

struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8], expected_magic: &[u8; 4]) -> Result<Self, WaldError> {
        if buf.len() < 4 || &buf[..4] != expected_magic {
            return Err(WaldError::InvalidSnapshot("bad magic header"));
        }
        Ok(Self { buf, pos: 4 })
    }
    fn u8(&mut self) -> Result<u8, WaldError> {
        if self.pos >= self.buf.len() {
            return Err(WaldError::InvalidSnapshot("unexpected EOF"));
        }
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }
    fn bool(&mut self) -> Result<bool, WaldError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(WaldError::InvalidSnapshot("invalid bool byte")),
        }
    }
    fn u64(&mut self) -> Result<u64, WaldError> {
        if self.pos + 8 > self.buf.len() {
            return Err(WaldError::InvalidSnapshot("unexpected EOF reading u64"));
        }
        let mut arr = [0_u8; 8];
        arr.copy_from_slice(&self.buf[self.pos..self.pos + 8]);
        self.pos += 8;
        Ok(u64::from_le_bytes(arr))
    }
    fn usize(&mut self) -> Result<usize, WaldError> {
        usize::try_from(self.u64()?)
            .map_err(|_| WaldError::InvalidSnapshot("usize overflow on platform"))
    }
    fn finite_f64(&mut self) -> Result<f64, WaldError> {
        let bits = self.u64()?;
        let v = f64::from_bits(bits);
        if !v.is_finite() {
            return Err(WaldError::InvalidSnapshot("non-finite float in snapshot"));
        }
        Ok(v)
    }
    fn any_f64(&mut self) -> Result<f64, WaldError> {
        let bits = self.u64()?;
        let v = f64::from_bits(bits);
        if v.is_nan() {
            return Err(WaldError::InvalidSnapshot("NaN float in snapshot"));
        }
        Ok(v)
    }
    fn sum(&mut self) -> Result<NeumaierSum, WaldError> {
        Ok(NeumaierSum {
            sum: self.finite_f64()?,
            comp: self.finite_f64()?,
        })
    }
    fn bytes(&mut self) -> Result<&'a [u8], WaldError> {
        let len = self.usize()?;
        if self.pos + len > self.buf.len() {
            return Err(WaldError::InvalidSnapshot("unexpected EOF reading blob"));
        }
        let out = &self.buf[self.pos..self.pos + len];
        self.pos += len;
        Ok(out)
    }
    fn finish(&self) -> Result<(), WaldError> {
        if self.pos != self.buf.len() {
            return Err(WaldError::InvalidSnapshot("trailing bytes in snapshot"));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Core Betting Engines
// ---------------------------------------------------------------------------
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct MixtureState {
    lambdas: [f64; MIXTURE_K],
    comp_log_wealth: [NeumaierSum; MIXTURE_K],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
enum BettorState {
    Ons {
        lambda: f64,
        a: f64,
    },
    Kelly {
        lambda: f64,
        count: usize,
        sum_x: NeumaierSum,
        sum_sq_dev: NeumaierSum,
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
                sum_x: NeumaierSum::default(),
                sum_sq_dev: NeumaierSum::default(),
            },
            Strategy::Mixture => {
                let mut lambdas = [0.0; MIXTURE_K];
                for (i, slot) in lambdas.iter_mut().enumerate() {
                    *slot = ((i + 1) as f64 / (MIXTURE_K as f64)) * max_lambda;
                }
                Self::Mixture(Box::new(MixtureState {
                    lambdas,
                    comp_log_wealth: [NeumaierSum::default(); MIXTURE_K],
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
                sum_x.reset();
                sum_sq_dev.reset();
            }
            Self::Mixture(state) => {
                state.comp_log_wealth = [NeumaierSum::default(); MIXTURE_K];
            }
        }
    }

    /// Predictable bet `lambda_t in [0, c / mu_0]` determined strictly prior to seeing `X_t`.
    fn current_bet(&self) -> f64 {
        match self {
            Self::Ons { lambda, .. } | Self::Kelly { lambda, .. } => *lambda,
            Self::Mixture(state) => {
                let totals = state.comp_log_wealth.map(NeumaierSum::total);
                let lse = log_sum_exp(&totals);
                state
                    .lambdas
                    .iter()
                    .zip(totals.iter())
                    .map(|(&lam, &lw)| (lw - lse).exp() * lam)
                    .sum()
            }
        }
    }

    /// Apply observation `x in [0, 1]` against upper null `mu_0` and return new log-wealth increment.
    #[inline]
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

                let prev_mean = if *count == 0 {
                    mu_0
                } else {
                    (sum_x.total() + mu_0) / ((*count + 1) as f64)
                };
                *count += 1;
                sum_x.add(x);
                let new_reg_mean = (sum_x.total() + mu_0) / ((*count + 1) as f64);
                sum_sq_dev.add((x - prev_mean) * (x - new_reg_mean));

                let denom_n = (*count + 1) as f64;
                let reg_var = (0.25 + sum_sq_dev.total().max(0.0)) / denom_n;
                let drift = new_reg_mean - mu_0;
                let raw_kelly = drift / (reg_var + drift * drift);
                *lambda = raw_kelly.clamp(0.0, max_lambda);
                inc
            }
            Self::Mixture(state) => {
                let prev_totals = state.comp_log_wealth.map(NeumaierSum::total);
                let prev_lse = log_sum_exp(&prev_totals);
                for (lam, lw) in state.lambdas.iter().zip(state.comp_log_wealth.iter_mut()) {
                    lw.add((lam * diff).ln_1p());
                }
                let next_totals = state.comp_log_wealth.map(NeumaierSum::total);
                let next_lse = log_sum_exp(&next_totals);
                next_lse - prev_lse
            }
        }
    }

    fn write_to(&self, w: &mut ByteWriter) {
        match self {
            Self::Ons { lambda, a } => {
                w.u8(0);
                w.f64(*lambda);
                w.f64(*a);
            }
            Self::Kelly {
                lambda,
                count,
                sum_x,
                sum_sq_dev,
            } => {
                w.u8(1);
                w.f64(*lambda);
                w.usize(*count);
                w.sum(*sum_x);
                w.sum(*sum_sq_dev);
            }
            Self::Mixture(st) => {
                w.u8(2);
                for &lam in &st.lambdas {
                    w.f64(lam);
                }
                for &s in &st.comp_log_wealth {
                    w.sum(s);
                }
            }
        }
    }

    fn read_from(r: &mut ByteReader<'_>, expected_strategy: Strategy) -> Result<Self, WaldError> {
        let tag = r.u8()?;
        if tag != expected_strategy.to_tag() {
            return Err(WaldError::InvalidSnapshot("bettor strategy mismatch"));
        }
        match tag {
            0 => Ok(Self::Ons {
                lambda: r.finite_f64()?,
                a: r.finite_f64()?,
            }),
            1 => Ok(Self::Kelly {
                lambda: r.finite_f64()?,
                count: r.usize()?,
                sum_x: r.sum()?,
                sum_sq_dev: r.sum()?,
            }),
            2 => {
                let mut lambdas = [0.0; MIXTURE_K];
                for slot in &mut lambdas {
                    *slot = r.finite_f64()?;
                }
                let mut comp_log_wealth = [NeumaierSum::default(); MIXTURE_K];
                for slot in &mut comp_log_wealth {
                    *slot = r.sum()?;
                }
                Ok(Self::Mixture(Box::new(MixtureState {
                    lambdas,
                    comp_log_wealth,
                })))
            }
            _ => Err(WaldError::InvalidSnapshot("invalid bettor tag")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct UpperProcess {
    mu_0: f64,
    log_wealth: NeumaierSum,
    bettor: BettorState,
}

impl UpperProcess {
    fn new(mu_0: f64, strategy: Strategy) -> Self {
        Self {
            mu_0,
            log_wealth: NeumaierSum::default(),
            bettor: BettorState::new(strategy, mu_0),
        }
    }

    fn current_bet(&self) -> f64 {
        self.bettor.current_bet()
    }

    #[inline]
    fn update(&mut self, x: f64) -> f64 {
        let inc = self.bettor.step(x, self.mu_0);
        self.log_wealth.add(inc);
        self.log_wealth.total()
    }

    fn write_to(&self, w: &mut ByteWriter) {
        w.f64(self.mu_0);
        w.sum(self.log_wealth);
        self.bettor.write_to(w);
    }

    fn read_from(r: &mut ByteReader<'_>, strategy: Strategy) -> Result<Self, WaldError> {
        let mu_0 = r.finite_f64()?;
        if mu_0 <= 0.0 || mu_0 >= 1.0 {
            // A crafted snapshot with mu_0 outside (0, 1) would
            // otherwise restore fine and panic on first use, when
            // the bettor clamps against BET_CAP_C / mu_0.
            return Err(WaldError::InvalidSnapshot("candidate mean out of range"));
        }
        Ok(Self {
            mu_0,
            log_wealth: r.sum()?,
            bettor: BettorState::read_from(r, strategy)?,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct InteriorGridPoint {
    mu: f64,
    pos: UpperProcess,
    neg: UpperProcess,
    max_log_wealth: f64,
    rejected: bool,
}

impl InteriorGridPoint {
    #[inline]
    fn update(&mut self, x: f64, log_threshold: f64) {
        let lp = self.pos.update(x);
        let ln = self.neg.update(1.0 - x);
        let lw = log_avg_two(lp, ln);
        if lw > self.max_log_wealth {
            self.max_log_wealth = lw;
            if lw >= log_threshold {
                self.rejected = true;
            }
        }
    }

    fn write_to(&self, w: &mut ByteWriter) {
        w.f64(self.mu);
        self.pos.write_to(w);
        self.neg.write_to(w);
        w.f64(self.max_log_wealth);
        w.bool(self.rejected);
    }

    fn read_from(r: &mut ByteReader<'_>, strategy: Strategy) -> Result<Self, WaldError> {
        Ok(Self {
            mu: r.finite_f64()?,
            pos: UpperProcess::read_from(r, strategy)?,
            neg: UpperProcess::read_from(r, strategy)?,
            max_log_wealth: r.finite_f64()?,
            rejected: r.bool()?,
        })
    }
}

/// Build the confidence sequence's interior grid of candidate means
/// for `cs_grid_size` (empty when the sequence is disabled).
fn build_interior_grid(cs_grid_size: usize, strategy: Strategy) -> Vec<InteriorGridPoint> {
    let mut interior_grid = Vec::with_capacity(cs_grid_size.saturating_sub(1));
    if cs_grid_size >= 2 {
        for g in 1..cs_grid_size {
            let mu = (g as f64) / (cs_grid_size as f64);
            interior_grid.push(InteriorGridPoint {
                mu,
                pos: UpperProcess::new(mu, strategy),
                neg: UpperProcess::new(1.0 - mu, strategy),
                max_log_wealth: 0.0,
                rejected: false,
            });
        }
    }
    interior_grid
}

/// Advance the interior grid by one observation: update surviving
/// candidate means inside `[active_lo, active_hi)`, track the
/// least-rejected mean as the fallback, and shrink the active window
/// past rejected endpoints. Shared by the eager [`EProcess`] (per
/// observation) and [`LazyEProcess`] (per buffered observation at
/// fold time) so the two can never drift apart.
fn grid_advance(
    grid: &mut [InteriorGridPoint],
    active_lo: &mut usize,
    active_hi: &mut usize,
    fallback_mu: &mut f64,
    value: f64,
    log_threshold: f64,
) {
    if *active_lo < *active_hi {
        let mut min_lw = f64::INFINITY;
        let mut min_mu = *fallback_mu;
        for gp in &mut grid[*active_lo..*active_hi] {
            if !gp.rejected {
                gp.update(value, log_threshold);
                if gp.max_log_wealth < min_lw {
                    min_lw = gp.max_log_wealth;
                    min_mu = gp.mu;
                }
            }
        }
        if min_lw.is_finite() {
            *fallback_mu = min_mu;
        }
        while *active_lo < *active_hi && grid[*active_lo].rejected {
            *active_lo += 1;
        }
        while *active_hi > *active_lo && grid[*active_hi - 1].rejected {
            *active_hi -= 1;
        }
    }
}

/// Extract the confidence interval from grid state: the surviving
/// window's endpoints, extended to 0 or 1 while those boundary
/// points are unrejected, or the fallback point when the window is
/// empty.
fn grid_ci(
    grid: &[InteriorGridPoint],
    active_lo: usize,
    active_hi: usize,
    fallback_mu: f64,
    zero_rejected: bool,
    one_rejected: bool,
    cs_grid_size: usize,
) -> (f64, f64) {
    if cs_grid_size == 0 {
        return (0.0, 1.0);
    }
    let mut low: Option<f64> = None;
    let mut high: Option<f64> = None;
    if !zero_rejected {
        low = Some(0.0);
        high = Some(0.0);
    }
    if active_lo < active_hi {
        if low.is_none() {
            low = Some(grid[active_lo].mu);
        }
        high = Some(grid[active_hi - 1].mu);
    }
    if !one_rejected {
        if low.is_none() {
            low = Some(1.0);
        }
        high = Some(1.0);
    }
    match (low, high) {
        (Some(l), Some(h)) => (l, h),
        _ => (fallback_mu, fallback_mu),
    }
}

/// Anytime-valid sequential e-process auditor and monotonically shrinking intersection
/// confidence sequence tracker (`C_t = {mu : max_{s <= t} M_s(mu) < 1 / alpha}`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "EProcessSnapshot")]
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
    active_lo: usize,
    active_hi: usize,
    fallback_mu: f64,
    interior_grid: Vec<InteriorGridPoint>,
}

/// Deserialization shadow for [`EProcess`]: mirrors its fields so
/// the `TryFrom` conversion can enforce the same invariants as
/// [`EProcess::from_bytes`] on serde restores (parameter ranges,
/// grid length against `cs_grid_size`, active-window bounds,
/// side/process presence agreement, fallback inside [0, 1]).
/// Without it, a crafted payload could restore a state whose first
/// `status()` indexes outside the grid or reports an interval
/// outside [0, 1].
#[derive(Deserialize)]
struct EProcessSnapshot {
    null_mean: f64,
    alpha: f64,
    // Present in the serialized form; the conversion recomputes it.
    #[allow(dead_code)]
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
    active_lo: usize,
    active_hi: usize,
    fallback_mu: f64,
    interior_grid: Vec<InteriorGridPoint>,
}

impl TryFrom<EProcessSnapshot> for EProcess {
    type Error = WaldError;

    fn try_from(s: EProcessSnapshot) -> Result<Self, WaldError> {
        if !s.null_mean.is_finite() || s.null_mean <= 0.0 || s.null_mean >= 1.0 {
            return Err(WaldError::InvalidNullMean(s.null_mean));
        }
        if !s.alpha.is_finite() || s.alpha <= 0.0 || s.alpha >= 1.0 {
            return Err(WaldError::InvalidAlpha(s.alpha));
        }
        if s.cs_grid_size != 0 && !(2..=100_000).contains(&s.cs_grid_size) {
            return Err(WaldError::InvalidGridSize(s.cs_grid_size));
        }
        let presence_ok = match s.side {
            Side::Greater => s.pos_proc.is_some() && s.neg_proc.is_none(),
            Side::Less => s.pos_proc.is_none() && s.neg_proc.is_some(),
            Side::TwoSided => s.pos_proc.is_some() && s.neg_proc.is_some(),
        };
        if !presence_ok {
            return Err(WaldError::InvalidSnapshot("side/process presence mismatch"));
        }
        if s.interior_grid.len() != s.cs_grid_size.saturating_sub(1) {
            return Err(WaldError::InvalidSnapshot(
                "grid length does not match cs_grid_size",
            ));
        }
        if s.active_lo > s.active_hi || s.active_hi > s.interior_grid.len() {
            return Err(WaldError::InvalidSnapshot("invalid active grid bounds"));
        }
        if !s.fallback_mu.is_finite() || !(0.0..=1.0).contains(&s.fallback_mu) {
            return Err(WaldError::InvalidSnapshot("fallback mean out of range"));
        }
        if !s.log_wealth.is_finite() || !s.max_log_wealth.is_finite() {
            return Err(WaldError::InvalidSnapshot("non-finite wealth in snapshot"));
        }
        // Every betting process's candidate mean must lie in (0, 1):
        // an out-of-range mu_0 makes the bettor's first clamp panic.
        let mut procs_ok = true;
        if let Some(p) = &s.pos_proc {
            procs_ok &= p.mu_0 > 0.0 && p.mu_0 < 1.0;
        }
        if let Some(p) = &s.neg_proc {
            procs_ok &= p.mu_0 > 0.0 && p.mu_0 < 1.0;
        }
        for gp in &s.interior_grid {
            procs_ok &= gp.mu > 0.0 && gp.mu < 1.0;
            procs_ok &= gp.pos.mu_0 > 0.0 && gp.pos.mu_0 < 1.0;
            procs_ok &= gp.neg.mu_0 > 0.0 && gp.neg.mu_0 < 1.0;
        }
        if !procs_ok {
            return Err(WaldError::InvalidSnapshot("candidate mean out of range"));
        }
        Ok(Self {
            null_mean: s.null_mean,
            alpha: s.alpha,
            log_threshold: -s.alpha.ln(),
            side: s.side,
            strategy: s.strategy,
            cs_grid_size: s.cs_grid_size,
            n: s.n,
            pos_proc: s.pos_proc,
            neg_proc: s.neg_proc,
            log_wealth: s.log_wealth,
            max_log_wealth: s.max_log_wealth,
            zero_rejected: s.zero_rejected,
            one_rejected: s.one_rejected,
            active_lo: s.active_lo,
            active_hi: s.active_hi,
            fallback_mu: s.fallback_mu,
            interior_grid: s.interior_grid,
        })
    }
}

impl EProcess {
    /// Construct a new [`EProcess`].
    ///
    /// `null_mean` is `mu_0`, `alpha` sets the rejection level `1 / alpha`, `side` picks the
    /// alternative, and `strategy` picks how bets are sized. `cs_grid_size` is the number of
    /// grid intervals for the confidence sequence. Each update then also updates up to that
    /// many grid points, so pass 0 when only the test decision is needed.
    ///
    /// # Errors
    ///
    /// Returns [`WaldError::InvalidNullMean`] unless `null_mean` is finite and strictly
    /// between 0 and 1, [`WaldError::InvalidAlpha`] unless `alpha` is finite and strictly
    /// between 0 and 1, and [`WaldError::InvalidGridSize`] unless `cs_grid_size` is 0 or
    /// between 2 and 100000.
    pub fn new(
        null_mean: f64,
        alpha: f64,
        side: Side,
        strategy: Strategy,
        cs_grid_size: usize,
    ) -> Result<Self, WaldError> {
        if !null_mean.is_finite() || null_mean <= 0.0 || null_mean >= 1.0 {
            return Err(WaldError::InvalidNullMean(null_mean));
        }
        if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
            return Err(WaldError::InvalidAlpha(alpha));
        }
        if cs_grid_size != 0 && !(2..=100_000).contains(&cs_grid_size) {
            return Err(WaldError::InvalidGridSize(cs_grid_size));
        }

        let pos_proc = match side {
            Side::Greater | Side::TwoSided => Some(UpperProcess::new(null_mean, strategy)),
            Side::Less => None,
        };
        let neg_proc = match side {
            Side::Less | Side::TwoSided => Some(UpperProcess::new(1.0 - null_mean, strategy)),
            Side::Greater => None,
        };

        let interior_grid = build_interior_grid(cs_grid_size, strategy);
        let active_hi = interior_grid.len(); // exclusive upper bound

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
            active_lo: 0,
            active_hi,
            fallback_mu: null_mean,
            interior_grid,
        })
    }

    /// Null mean `mu_0` given at construction.
    #[must_use]
    pub const fn null_mean(&self) -> f64 {
        self.null_mean
    }

    /// Significance level given at construction.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Test direction given at construction.
    #[must_use]
    pub const fn side(&self) -> Side {
        self.side
    }

    /// Betting strategy given at construction.
    #[must_use]
    pub const fn strategy(&self) -> Strategy {
        self.strategy
    }

    /// Confidence-sequence grid size given at construction, 0 when disabled.
    #[must_use]
    pub const fn cs_grid_size(&self) -> usize {
        self.cs_grid_size
    }

    /// Number of observations consumed.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Fast O(1) check whether the null hypothesis has been rejected at any time `s <= n`.
    #[must_use]
    pub fn is_rejected(&self) -> bool {
        self.max_log_wealth >= self.log_threshold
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

    #[inline]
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

        // Only update surviving candidate means inside [active_lo, active_hi).
        let thresh = self.log_threshold;
        grid_advance(
            &mut self.interior_grid,
            &mut self.active_lo,
            &mut self.active_hi,
            &mut self.fallback_mu,
            value,
            thresh,
        );
    }

    /// Return the current [`AuditStatus`] without consuming a new observation.
    #[must_use]
    pub fn status(&self) -> AuditStatus {
        let (ci_low, ci_high) = grid_ci(
            &self.interior_grid,
            self.active_lo,
            self.active_hi,
            self.fallback_mu,
            self.zero_rejected,
            self.one_rejected,
            self.cs_grid_size,
        );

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
    pub fn update(&mut self, value: f64) -> Result<AuditStatus, WaldError> {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(WaldError::InvalidObservation(value));
        }
        self.step_unchecked(value);
        Ok(self.status())
    }

    /// Atomically update the e-process with a slice of observations `values` in `[0, 1]`.
    pub fn update_batch(&mut self, values: &[f64]) -> Result<AuditStatus, WaldError> {
        for &v in values {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(WaldError::InvalidObservation(v));
            }
        }
        for &v in values {
            self.step_unchecked(v);
        }
        Ok(self.status())
    }

    /// Consume observations sequentially from `values`, halting immediately once `rejected` becomes `true`.
    pub fn update_until_reject(&mut self, values: &[f64]) -> Result<AuditStatus, WaldError> {
        for &v in values {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(WaldError::InvalidObservation(v));
            }
        }
        for &v in values {
            if self.is_rejected() {
                break;
            }
            self.step_unchecked(v);
        }
        Ok(self.status())
    }

    /// Serialize the full auditor state into a compact, deterministic byte snapshot.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = ByteWriter::with_magic(SNAP_EPROC);
        w.f64(self.null_mean);
        w.f64(self.alpha);
        w.u8(self.side.to_tag());
        w.u8(self.strategy.to_tag());
        w.usize(self.cs_grid_size);
        w.usize(self.n);
        w.bool(self.pos_proc.is_some());
        if let Some(p) = &self.pos_proc {
            p.write_to(&mut w);
        }
        w.bool(self.neg_proc.is_some());
        if let Some(ng) = &self.neg_proc {
            ng.write_to(&mut w);
        }
        w.f64(self.log_wealth);
        w.f64(self.max_log_wealth);
        w.bool(self.zero_rejected);
        w.bool(self.one_rejected);
        w.usize(self.active_lo);
        w.usize(self.active_hi);
        w.f64(self.fallback_mu);
        for gp in &self.interior_grid {
            gp.write_to(&mut w);
        }
        w.buf
    }

    /// Restore an [`EProcess`] from a snapshot created by [`EProcess::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WaldError> {
        let mut r = ByteReader::new(bytes, SNAP_EPROC)?;
        let null_mean = r.finite_f64()?;
        let alpha = r.finite_f64()?;
        let side = Side::from_tag(r.u8()?)?;
        let strategy = Strategy::from_tag(r.u8()?)?;
        let cs_grid_size = r.usize()?;
        if null_mean <= 0.0 || null_mean >= 1.0 {
            return Err(WaldError::InvalidNullMean(null_mean));
        }
        if alpha <= 0.0 || alpha >= 1.0 {
            return Err(WaldError::InvalidAlpha(alpha));
        }
        if cs_grid_size != 0 && !(2..=100_000).contains(&cs_grid_size) {
            return Err(WaldError::InvalidGridSize(cs_grid_size));
        }
        let n = r.usize()?;
        let pos_proc = if r.bool()? {
            Some(UpperProcess::read_from(&mut r, strategy)?)
        } else {
            None
        };
        let neg_proc = if r.bool()? {
            Some(UpperProcess::read_from(&mut r, strategy)?)
        } else {
            None
        };
        let log_wealth = r.finite_f64()?;
        let max_log_wealth = r.finite_f64()?;
        let zero_rejected = r.bool()?;
        let one_rejected = r.bool()?;
        let active_lo = r.usize()?;
        let active_hi = r.usize()?;
        let fallback_mu = r.finite_f64()?;
        let expected_len = cs_grid_size.saturating_sub(1);
        if active_lo > active_hi || active_hi > expected_len {
            return Err(WaldError::InvalidSnapshot("invalid active grid bounds"));
        }
        if expected_len.saturating_mul(32) > bytes.len().saturating_sub(r.pos) {
            return Err(WaldError::InvalidSnapshot(
                "grid length exceeds remaining bytes",
            ));
        }
        let mut interior_grid = Vec::with_capacity(expected_len);
        for _ in 0..expected_len {
            interior_grid.push(InteriorGridPoint::read_from(&mut r, strategy)?);
        }
        r.finish()?;
        Ok(Self {
            null_mean,
            alpha,
            log_threshold: -alpha.ln(),
            side,
            strategy,
            cs_grid_size,
            n,
            pos_proc,
            neg_proc,
            log_wealth,
            max_log_wealth,
            zero_rejected,
            one_rejected,
            active_lo,
            active_hi,
            fallback_mu,
            interior_grid,
        })
    }
}

/// Lazy counterpart of [`EProcess`]: the null e-process advances in
/// O(1) per observation, but the confidence sequence's interior grid
/// is **not** updated per observation. Observations are buffered and
/// folded into the grid only when [`LazyEProcess::status`] or
/// [`LazyEProcess::ci`] is called, so a stream that is updated a
/// million times and inspected twice pays the grid cost twice, not a
/// million times. The fold replays the buffered observations through
/// the identical grid update [`EProcess`] performs eagerly, in the
/// same order, so the reported confidence interval is exactly the
/// eager interval for the same stream. The price of laziness is
/// memory: the buffer holds every observation since the last
/// evaluation, and [`LazyEProcess::status`] costs
/// O(pending x grid) when it folds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "LazyEProcessSnapshot")]
pub struct LazyEProcess {
    inner: EProcess,
    cs_grid_size: usize,
    log_threshold: f64,
    zero_rejected: bool,
    one_rejected: bool,
    active_lo: usize,
    active_hi: usize,
    fallback_mu: f64,
    interior_grid: Vec<InteriorGridPoint>,
    pending: Vec<f64>,
}

/// Deserialization shadow for [`LazyEProcess`]: mirrors its fields
/// so the `TryFrom` conversion can enforce the same invariants as
/// [`LazyEProcess::from_bytes`] on serde restores, plus the joint
/// invariants of the lazy split (the inner process carries no grid
/// of its own, the buffer never holds more observations than the
/// inner process has consumed, the fallback lies in [0, 1]).
#[derive(Deserialize)]
struct LazyEProcessSnapshot {
    inner: EProcess,
    cs_grid_size: usize,
    // Present in the serialized form; the conversion recomputes it.
    #[allow(dead_code)]
    log_threshold: f64,
    zero_rejected: bool,
    one_rejected: bool,
    active_lo: usize,
    active_hi: usize,
    fallback_mu: f64,
    interior_grid: Vec<InteriorGridPoint>,
    pending: Vec<f64>,
}

impl TryFrom<LazyEProcessSnapshot> for LazyEProcess {
    type Error = WaldError;

    fn try_from(s: LazyEProcessSnapshot) -> Result<Self, WaldError> {
        if s.cs_grid_size != 0 && !(2..=100_000).contains(&s.cs_grid_size) {
            return Err(WaldError::InvalidGridSize(s.cs_grid_size));
        }
        if s.inner.cs_grid_size() != 0 {
            return Err(WaldError::InvalidSnapshot(
                "inner process must not carry a grid",
            ));
        }
        if s.interior_grid.len() != s.cs_grid_size.saturating_sub(1) {
            return Err(WaldError::InvalidSnapshot(
                "grid length does not match cs_grid_size",
            ));
        }
        if s.active_lo > s.active_hi || s.active_hi > s.interior_grid.len() {
            return Err(WaldError::InvalidSnapshot("invalid active grid bounds"));
        }
        if !s.fallback_mu.is_finite() || !(0.0..=1.0).contains(&s.fallback_mu) {
            return Err(WaldError::InvalidSnapshot("fallback mean out of range"));
        }
        if s.pending.len() > s.inner.n() {
            return Err(WaldError::InvalidSnapshot(
                "pending buffer exceeds observations consumed",
            ));
        }
        for &v in &s.pending {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(WaldError::InvalidSnapshot(
                    "pending observation out of range",
                ));
            }
        }
        let mut procs_ok = true;
        for gp in &s.interior_grid {
            procs_ok &= gp.mu > 0.0 && gp.mu < 1.0;
            procs_ok &= gp.pos.mu_0 > 0.0 && gp.pos.mu_0 < 1.0;
            procs_ok &= gp.neg.mu_0 > 0.0 && gp.neg.mu_0 < 1.0;
        }
        if !procs_ok {
            return Err(WaldError::InvalidSnapshot("candidate mean out of range"));
        }
        Ok(Self {
            log_threshold: -s.inner.alpha().ln(),
            inner: s.inner,
            cs_grid_size: s.cs_grid_size,
            zero_rejected: s.zero_rejected,
            one_rejected: s.one_rejected,
            active_lo: s.active_lo,
            active_hi: s.active_hi,
            fallback_mu: s.fallback_mu,
            interior_grid: s.interior_grid,
            pending: s.pending,
        })
    }
}

impl LazyEProcess {
    /// Construct a new [`LazyEProcess`] with the same parameters and
    /// validation as [`EProcess::new`].
    pub fn new(
        null_mean: f64,
        alpha: f64,
        side: Side,
        strategy: Strategy,
        cs_grid_size: usize,
    ) -> Result<Self, WaldError> {
        let inner = EProcess::new(null_mean, alpha, side, strategy, 0)?;
        if cs_grid_size != 0 && !(2..=100_000).contains(&cs_grid_size) {
            return Err(WaldError::InvalidGridSize(cs_grid_size));
        }
        let interior_grid = build_interior_grid(cs_grid_size, strategy);
        let active_hi = interior_grid.len();
        Ok(Self {
            inner,
            cs_grid_size,
            log_threshold: -alpha.ln(),
            zero_rejected: false,
            one_rejected: false,
            active_lo: 0,
            active_hi,
            fallback_mu: null_mean,
            interior_grid,
            pending: Vec::new(),
        })
    }

    /// Null mean `mu_0` being tested.
    #[must_use]
    pub const fn null_mean(&self) -> f64 {
        self.inner.null_mean()
    }

    /// Significance level `alpha`.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.inner.alpha()
    }

    /// Alternative direction.
    #[must_use]
    pub const fn side(&self) -> Side {
        self.inner.side()
    }

    /// Betting strategy.
    #[must_use]
    pub const fn strategy(&self) -> Strategy {
        self.inner.strategy()
    }

    /// Confidence sequence grid size, 0 when disabled.
    #[must_use]
    pub const fn cs_grid_size(&self) -> usize {
        self.cs_grid_size
    }

    /// Number of observations consumed, including buffered ones.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.inner.n()
    }

    /// Whether the null has been rejected; O(1), never folds.
    #[must_use]
    pub fn is_rejected(&self) -> bool {
        self.inner.is_rejected()
    }

    /// Observations buffered since the last confidence-sequence
    /// evaluation. Zero right after [`LazyEProcess::status`] or
    /// [`LazyEProcess::ci`]; grows by one per update otherwise.
    #[must_use]
    pub const fn pending_observations(&self) -> usize {
        self.pending.len()
    }

    /// Fold the buffered observations into the interior grid, in
    /// order, through the identical update [`EProcess`] runs eagerly.
    fn fold_pending(&mut self) {
        if self.interior_grid.is_empty() {
            self.pending.clear();
            return;
        }
        let thresh = self.log_threshold;
        for value in self.pending.drain(..) {
            grid_advance(
                &mut self.interior_grid,
                &mut self.active_lo,
                &mut self.active_hi,
                &mut self.fallback_mu,
                value,
                thresh,
            );
        }
    }

    fn ci_unchecked(&self) -> (f64, f64) {
        grid_ci(
            &self.interior_grid,
            self.active_lo,
            self.active_hi,
            self.fallback_mu,
            self.zero_rejected,
            self.one_rejected,
            self.cs_grid_size,
        )
    }

    /// Fold any buffered observations and return the current
    /// [`AuditStatus`], identical to the eager [`EProcess`] status
    /// for the same stream.
    pub fn status(&mut self) -> AuditStatus {
        self.fold_pending();
        let base = self.inner.status();
        let (ci_low, ci_high) = self.ci_unchecked();
        AuditStatus {
            n: base.n,
            e_value: base.e_value,
            log_wealth: base.log_wealth,
            max_e_value: base.max_e_value,
            rejected: base.rejected,
            ci_low,
            ci_high,
        }
    }

    /// Fold any buffered observations and return just the current
    /// confidence interval `(ci_low, ci_high)`.
    pub fn ci(&mut self) -> (f64, f64) {
        self.fold_pending();
        self.ci_unchecked()
    }

    /// Buffer one observation `value in [0, 1]` and advance the null
    /// e-process. The confidence grid is not touched; see
    /// [`LazyEProcess::status`].
    pub fn update(&mut self, value: f64) -> Result<(), WaldError> {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(WaldError::InvalidObservation(value));
        }
        self.step(value);
        Ok(())
    }

    /// Atomically buffer a slice of observations (all validated
    /// before any is applied).
    pub fn update_batch(&mut self, values: &[f64]) -> Result<(), WaldError> {
        for &v in values {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(WaldError::InvalidObservation(v));
            }
        }
        for &v in values {
            self.step(v);
        }
        Ok(())
    }

    /// Buffer observations sequentially, halting once the null is
    /// rejected.
    pub fn update_until_reject(&mut self, values: &[f64]) -> Result<(), WaldError> {
        for &v in values {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(WaldError::InvalidObservation(v));
            }
        }
        for &v in values {
            if self.is_rejected() {
                break;
            }
            self.step(v);
        }
        Ok(())
    }

    #[inline]
    fn step(&mut self, value: f64) {
        self.inner.step_unchecked(value);
        if value > 0.0 {
            self.zero_rejected = true;
        }
        if value < 1.0 {
            self.one_rejected = true;
        }
        if self.cs_grid_size >= 2 {
            self.pending.push(value);
        }
    }

    /// Serialize the full lazy auditor state (including the unfolded
    /// observation buffer) into a deterministic byte snapshot.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = ByteWriter::with_magic(SNAP_LAZY);
        w.bytes(&self.inner.to_bytes());
        w.usize(self.cs_grid_size);
        w.bool(self.zero_rejected);
        w.bool(self.one_rejected);
        w.usize(self.active_lo);
        w.usize(self.active_hi);
        w.f64(self.fallback_mu);
        for gp in &self.interior_grid {
            gp.write_to(&mut w);
        }
        w.usize(self.pending.len());
        for &v in &self.pending {
            w.f64(v);
        }
        w.buf
    }

    /// Restore a [`LazyEProcess`] from a snapshot created by
    /// [`LazyEProcess::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WaldError> {
        let mut r = ByteReader::new(bytes, SNAP_LAZY)?;
        let inner = EProcess::from_bytes(r.bytes()?)?;
        if inner.cs_grid_size() != 0 {
            return Err(WaldError::InvalidSnapshot(
                "inner process must not carry a grid",
            ));
        }
        let cs_grid_size = r.usize()?;
        if cs_grid_size != 0 && !(2..=100_000).contains(&cs_grid_size) {
            return Err(WaldError::InvalidGridSize(cs_grid_size));
        }
        let zero_rejected = r.bool()?;
        let one_rejected = r.bool()?;
        let active_lo = r.usize()?;
        let active_hi = r.usize()?;
        let fallback_mu = r.finite_f64()?;
        if !(0.0..=1.0).contains(&fallback_mu) {
            return Err(WaldError::InvalidSnapshot("fallback mean out of range"));
        }
        let expected_len = cs_grid_size.saturating_sub(1);
        if active_lo > active_hi || active_hi > expected_len {
            return Err(WaldError::InvalidSnapshot("invalid active grid bounds"));
        }
        let strategy = inner.strategy();
        if expected_len.saturating_mul(32) > bytes.len().saturating_sub(r.pos) {
            return Err(WaldError::InvalidSnapshot(
                "grid length exceeds remaining bytes",
            ));
        }
        let mut interior_grid = Vec::with_capacity(expected_len);
        for _ in 0..expected_len {
            interior_grid.push(InteriorGridPoint::read_from(&mut r, strategy)?);
        }
        let pending_count = r.usize()?;
        if pending_count > 100_000_000 {
            return Err(WaldError::InvalidSnapshot("pending buffer too large"));
        }
        if pending_count > inner.n() {
            return Err(WaldError::InvalidSnapshot(
                "pending buffer exceeds observations consumed",
            ));
        }
        if pending_count.saturating_mul(8) > bytes.len().saturating_sub(r.pos) {
            return Err(WaldError::InvalidSnapshot(
                "pending count exceeds remaining bytes",
            ));
        }
        let mut pending = Vec::with_capacity(pending_count.min(1_000_000));
        for _ in 0..pending_count {
            let v = r.finite_f64()?;
            if !(0.0..=1.0).contains(&v) {
                return Err(WaldError::InvalidSnapshot(
                    "pending observation out of range",
                ));
            }
            pending.push(v);
        }
        r.finish()?;
        Ok(Self {
            log_threshold: -inner.alpha().ln(),
            inner,
            cs_grid_size,
            zero_rejected,
            one_rejected,
            active_lo,
            active_hi,
            fallback_mu,
            interior_grid,
            pending,
        })
    }
}

/// Merge a set of e-values into a single e-value under `rule`.
///
/// * [`MergeRule::Average`] returns the arithmetic mean, which is a
///   valid e-value under arbitrary dependence between the inputs.
///   The mean is computed overflow-safely: inputs whose sum would
///   overflow f64 are averaged in scaled form, so `[1e308, 1e308]`
///   returns `1e308`, never NaN.
/// * [`MergeRule::Product`] returns the product, computed in log
///   space; it is a valid e-value when the inputs are independent
///   (or form a test martingale in sequence), and returns
///   `f64::INFINITY` when the true product exceeds the f64 range.
///
/// Every input must be finite and `>= 0`, else
/// [`WaldError::InvalidEValue`] names the offending index; an empty
/// input is [`WaldError::EmptyEValues`].
pub fn merge_e_values(e_values: &[f64], rule: MergeRule) -> Result<f64, WaldError> {
    if e_values.is_empty() {
        return Err(WaldError::EmptyEValues);
    }
    for (index, &value) in e_values.iter().enumerate() {
        if !value.is_finite() || value < 0.0 {
            return Err(WaldError::InvalidEValue { index, value });
        }
    }
    match rule {
        MergeRule::Average => {
            // Overflow-safe mean: when the raw sum could overflow
            // (max * n > f64::MAX), accumulate the scaled terms v / n
            // instead, whose partial sums stay below max(v). In the
            // ordinary range the plain Neumaier sum is used, so
            // results there are unchanged.
            let n = e_values.len() as f64;
            let max_v = e_values.iter().copied().fold(0.0_f64, f64::max);
            let mut sum = NeumaierSum::default();
            if max_v > f64::MAX / n {
                for &v in e_values {
                    sum.add(v / n);
                }
                Ok(sum.total())
            } else {
                for &v in e_values {
                    sum.add(v);
                }
                Ok(sum.total() / n)
            }
        }
        MergeRule::Product => {
            if e_values.contains(&0.0) {
                return Ok(0.0);
            }
            let log_sum: f64 = e_values.iter().map(|v| v.ln()).sum();
            Ok(log_sum.exp())
        }
    }
}

// ---------------------------------------------------------------------------
// Paired Two-Sample Sequential A/B E-Process
// ---------------------------------------------------------------------------
/// Anytime-valid two-sample sequential A/B test supermartingale comparing paired bounded
/// observations `(baseline_a, candidate_b)` in `[0, 1]^2` under `H_0: E[B - A] <= null_margin`
/// (`greater`), `>= null_margin` (`less`), or `= null_margin` (`two_sided`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TwoSampleEProcess {
    null_margin: f64,
    inner: EProcess,
}

impl TwoSampleEProcess {
    /// Construct a new [`TwoSampleEProcess`] for `null_margin in (-1, 1)`.
    ///
    /// Each pair is mapped to `(1 + b - a) / 2` and tested with a one-sample [`EProcess`]
    /// against `(1 + null_margin) / 2`, so `alpha`, `side`, `strategy`, and `cs_grid_size`
    /// mean the same as in [`EProcess::new`].
    ///
    /// # Errors
    ///
    /// Returns [`WaldError::InvalidNullMargin`] unless `null_margin` is finite and strictly
    /// between -1 and 1, and otherwise the same errors as [`EProcess::new`] for `alpha`
    /// and `cs_grid_size`.
    pub fn new(
        null_margin: f64,
        alpha: f64,
        side: Side,
        strategy: Strategy,
        cs_grid_size: usize,
    ) -> Result<Self, WaldError> {
        if !null_margin.is_finite() || null_margin <= -1.0 || null_margin >= 1.0 {
            return Err(WaldError::InvalidNullMargin(null_margin));
        }
        let mapped_null = 0.5 * (1.0 + null_margin);
        let inner = EProcess::new(mapped_null, alpha, side, strategy, cs_grid_size)?;
        Ok(Self { null_margin, inner })
    }

    /// Null margin on `E[B - A]` given at construction.
    #[must_use]
    pub const fn null_margin(&self) -> f64 {
        self.null_margin
    }

    /// Significance level given at construction.
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.inner.alpha()
    }

    /// Test direction given at construction.
    #[must_use]
    pub const fn side(&self) -> Side {
        self.inner.side()
    }

    /// Betting strategy given at construction.
    #[must_use]
    pub const fn strategy(&self) -> Strategy {
        self.inner.strategy()
    }

    /// Confidence-sequence grid size given at construction, 0 when disabled.
    #[must_use]
    pub const fn cs_grid_size(&self) -> usize {
        self.inner.cs_grid_size()
    }

    /// Number of pairs consumed.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.inner.n()
    }

    fn map_status(st: AuditStatus) -> AuditStatus {
        AuditStatus {
            n: st.n,
            e_value: st.e_value,
            log_wealth: st.log_wealth,
            max_e_value: st.max_e_value,
            rejected: st.rejected,
            ci_low: (2.0 * st.ci_low - 1.0).clamp(-1.0, 1.0),
            ci_high: (2.0 * st.ci_high - 1.0).clamp(-1.0, 1.0),
        }
    }

    /// Return current [`AuditStatus`] with `ci_low` and `ci_high` expressed in `E[B - A] in [-1, 1]`.
    #[must_use]
    pub fn status(&self) -> AuditStatus {
        Self::map_status(self.inner.status())
    }

    /// Consume one paired rollout `(baseline_a, candidate_b)` in `[0, 1]^2`.
    pub fn update(&mut self, baseline_a: f64, candidate_b: f64) -> Result<AuditStatus, WaldError> {
        if !baseline_a.is_finite() || !(0.0..=1.0).contains(&baseline_a) {
            return Err(WaldError::InvalidObservation(baseline_a));
        }
        if !candidate_b.is_finite() || !(0.0..=1.0).contains(&candidate_b) {
            return Err(WaldError::InvalidObservation(candidate_b));
        }
        let y = (0.5 * (1.0 + (candidate_b - baseline_a))).clamp(0.0, 1.0);
        self.inner.step_unchecked(y);
        Ok(self.status())
    }

    /// Atomically consume a slice of `(baseline_a, candidate_b)` pairs in `[0, 1]^2`.
    pub fn update_batch(&mut self, pairs: &[(f64, f64)]) -> Result<AuditStatus, WaldError> {
        for &(a, b) in pairs {
            if !a.is_finite() || !(0.0..=1.0).contains(&a) {
                return Err(WaldError::InvalidObservation(a));
            }
            if !b.is_finite() || !(0.0..=1.0).contains(&b) {
                return Err(WaldError::InvalidObservation(b));
            }
        }
        for &(a, b) in pairs {
            let y = (0.5 * (1.0 + (b - a))).clamp(0.0, 1.0);
            self.inner.step_unchecked(y);
        }
        Ok(self.status())
    }

    /// Serialize the configuration and live state to a binary snapshot.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = ByteWriter::with_magic(SNAP_TWOSAMP);
        w.f64(self.null_margin);
        let inner_bytes = self.inner.to_bytes();
        w.usize(inner_bytes.len());
        w.buf.extend_from_slice(&inner_bytes);
        w.buf
    }

    /// Restore from a snapshot written by `to_bytes`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WaldError> {
        let mut r = ByteReader::new(bytes, SNAP_TWOSAMP)?;
        let null_margin = r.finite_f64()?;
        if null_margin <= -1.0 || null_margin >= 1.0 {
            return Err(WaldError::InvalidNullMargin(null_margin));
        }
        let len = r.usize()?;
        if r.pos + len != bytes.len() {
            return Err(WaldError::InvalidSnapshot("invalid inner length"));
        }
        let inner = EProcess::from_bytes(&bytes[r.pos..r.pos + len])?;
        Ok(Self { null_margin, inner })
    }
}

// ---------------------------------------------------------------------------
// Sequential Change Detectors: CUSUM (ResettingEProcess) & Shiryaev-Roberts
// ---------------------------------------------------------------------------
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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

        if next_lw < 0.0 || (base == 0.0 && lam_before == 0.0 && x <= self.mu_0) {
            self.bettor.reset();
        }
        self.log_wealth
    }

    fn write_to(&self, w: &mut ByteWriter) {
        w.f64(self.mu_0);
        w.f64(self.log_wealth);
        self.bettor.write_to(w);
    }

    fn read_from(r: &mut ByteReader<'_>, strategy: Strategy) -> Result<Self, WaldError> {
        Ok(Self {
            mu_0: r.finite_f64()?,
            log_wealth: r.finite_f64()?,
            bettor: BettorState::read_from(r, strategy)?,
        })
    }
}

/// CUSUM-style sequential resetting e-detector (`W_t = max(1, W_{t-1}) * E_t`) optimizing worst-case Lorden delay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    ///
    /// The detector raises an alarm when its statistic reaches `threshold`. Unlike an
    /// [`EProcess`], there is no `alpha`. The threshold controls how long the detector runs
    /// between false alarms when nothing has changed. A larger threshold gives fewer false
    /// alarms and slower detection.
    ///
    /// # Errors
    ///
    /// Returns [`WaldError::InvalidNullMean`] unless `null_mean` is finite and strictly
    /// between 0 and 1, and [`WaldError::InvalidThreshold`] unless `threshold` is finite and
    /// greater than 1.
    pub fn new(
        null_mean: f64,
        threshold: f64,
        side: Side,
        strategy: Strategy,
    ) -> Result<Self, WaldError> {
        if !null_mean.is_finite() || null_mean <= 0.0 || null_mean >= 1.0 {
            return Err(WaldError::InvalidNullMean(null_mean));
        }
        if !threshold.is_finite() || threshold <= 1.0 {
            return Err(WaldError::InvalidThreshold(threshold));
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

    /// Null mean `mu_0` given at construction.
    #[must_use]
    pub const fn null_mean(&self) -> f64 {
        self.null_mean
    }

    /// Alarm threshold given at construction.
    #[must_use]
    pub const fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Test direction given at construction.
    #[must_use]
    pub const fn side(&self) -> Side {
        self.side
    }

    /// Betting strategy given at construction.
    #[must_use]
    pub const fn strategy(&self) -> Strategy {
        self.strategy
    }

    /// Number of observations since construction or the last reset.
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
    pub fn update(&mut self, value: f64) -> Result<DetectorStatus, WaldError> {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(WaldError::InvalidObservation(value));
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

    /// Serialize the configuration and live state to a binary snapshot.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = ByteWriter::with_magic(SNAP_RESET);
        w.f64(self.null_mean);
        w.f64(self.threshold);
        w.u8(self.side.to_tag());
        w.u8(self.strategy.to_tag());
        w.usize(self.n);
        w.bool(self.pos.is_some());
        if let Some(p) = &self.pos {
            p.write_to(&mut w);
        }
        w.bool(self.neg.is_some());
        if let Some(ng) = &self.neg {
            ng.write_to(&mut w);
        }
        w.f64(self.log_wealth);
        w.f64(self.max_log_wealth);
        w.buf
    }

    /// Restore from a snapshot written by `to_bytes`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WaldError> {
        let mut r = ByteReader::new(bytes, SNAP_RESET)?;
        let null_mean = r.finite_f64()?;
        let threshold = r.finite_f64()?;
        let side = Side::from_tag(r.u8()?)?;
        let strategy = Strategy::from_tag(r.u8()?)?;
        if null_mean <= 0.0 || null_mean >= 1.0 {
            return Err(WaldError::InvalidNullMean(null_mean));
        }
        if threshold <= 1.0 {
            return Err(WaldError::InvalidThreshold(threshold));
        }
        let n = r.usize()?;
        let pos = if r.bool()? {
            Some(ResettingUpper::read_from(&mut r, strategy)?)
        } else {
            None
        };
        let neg = if r.bool()? {
            Some(ResettingUpper::read_from(&mut r, strategy)?)
        } else {
            None
        };
        let log_wealth = r.finite_f64()?;
        let max_log_wealth = r.finite_f64()?;
        r.finish()?;
        Ok(Self {
            null_mean,
            threshold,
            log_threshold: threshold.ln(),
            side,
            strategy,
            n,
            pos,
            neg,
            log_wealth,
            max_log_wealth,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct SrUpper {
    mu_0: f64,
    log_r: f64, // -inf at t = 0 (R_0 = 0)
    bettor: BettorState,
}

impl SrUpper {
    fn new(mu_0: f64, strategy: Strategy) -> Self {
        Self {
            mu_0,
            log_r: f64::NEG_INFINITY,
            bettor: BettorState::new(strategy, mu_0),
        }
    }

    fn reset(&mut self) {
        self.log_r = f64::NEG_INFINITY;
        self.bettor.reset();
    }

    fn update(&mut self, x: f64) -> f64 {
        let log_1p_r = log_1p_exp(self.log_r);
        let inc = self.bettor.step(x, self.mu_0);
        let next_lr = log_1p_r + inc;
        self.log_r = next_lr;
        if next_lr < 0.0 {
            self.bettor.reset();
        }
        next_lr
    }

    fn write_to(&self, w: &mut ByteWriter) {
        w.f64(self.mu_0);
        w.f64(self.log_r);
        self.bettor.write_to(w);
    }

    fn read_from(r: &mut ByteReader<'_>, strategy: Strategy) -> Result<Self, WaldError> {
        Ok(Self {
            mu_0: r.finite_f64()?,
            log_r: r.any_f64()?,
            bettor: BettorState::read_from(r, strategy)?,
        })
    }
}

/// Shiryaev-Roberts sequential e-detector (`R_t = (1 + R_{t-1}) * E_t`, `R_0 = 0`)
/// guaranteeing `E_{H_0}[tau_alarm] >= threshold` while minimizing stationary detection delay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShiryaevRobertsDetector {
    null_mean: f64,
    threshold: f64,
    log_threshold: f64,
    side: Side,
    strategy: Strategy,
    n: usize,
    pos: Option<SrUpper>,
    neg: Option<SrUpper>,
    log_wealth: f64,
    max_log_wealth: f64,
}

impl ShiryaevRobertsDetector {
    /// Construct a new [`ShiryaevRobertsDetector`].
    ///
    /// The detector raises an alarm when its statistic reaches `threshold`. Unlike an
    /// [`EProcess`], there is no `alpha`. The threshold controls how long the detector runs
    /// between false alarms when nothing has changed. A larger threshold gives fewer false
    /// alarms and slower detection.
    ///
    /// # Errors
    ///
    /// Returns [`WaldError::InvalidNullMean`] unless `null_mean` is finite and strictly
    /// between 0 and 1, and [`WaldError::InvalidThreshold`] unless `threshold` is finite and
    /// greater than 1.
    pub fn new(
        null_mean: f64,
        threshold: f64,
        side: Side,
        strategy: Strategy,
    ) -> Result<Self, WaldError> {
        if !null_mean.is_finite() || null_mean <= 0.0 || null_mean >= 1.0 {
            return Err(WaldError::InvalidNullMean(null_mean));
        }
        if !threshold.is_finite() || threshold <= 1.0 {
            return Err(WaldError::InvalidThreshold(threshold));
        }

        let pos = match side {
            Side::Greater | Side::TwoSided => Some(SrUpper::new(null_mean, strategy)),
            Side::Less => None,
        };
        let neg = match side {
            Side::Less | Side::TwoSided => Some(SrUpper::new(1.0 - null_mean, strategy)),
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
            log_wealth: f64::NEG_INFINITY,
            max_log_wealth: f64::NEG_INFINITY,
        })
    }

    /// Null mean `mu_0` given at construction.
    #[must_use]
    pub const fn null_mean(&self) -> f64 {
        self.null_mean
    }

    /// Alarm threshold given at construction.
    #[must_use]
    pub const fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Test direction given at construction.
    #[must_use]
    pub const fn side(&self) -> Side {
        self.side
    }

    /// Betting strategy given at construction.
    #[must_use]
    pub const fn strategy(&self) -> Strategy {
        self.strategy
    }

    /// Number of observations since construction or the last reset.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Reset Shiryaev-Roberts statistic to `R_0 = 0`.
    pub fn reset(&mut self) {
        self.n = 0;
        self.log_wealth = f64::NEG_INFINITY;
        self.max_log_wealth = f64::NEG_INFINITY;
        if let Some(pos) = &mut self.pos {
            pos.reset();
        }
        if let Some(neg) = &mut self.neg {
            neg.reset();
        }
    }

    /// Update the Shiryaev-Roberts detector with a single observation `value in [0, 1]`.
    pub fn update(&mut self, value: f64) -> Result<DetectorStatus, WaldError> {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(WaldError::InvalidObservation(value));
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

    /// Serialize the configuration and live state to a binary snapshot.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = ByteWriter::with_magic(SNAP_SR);
        w.f64(self.null_mean);
        w.f64(self.threshold);
        w.u8(self.side.to_tag());
        w.u8(self.strategy.to_tag());
        w.usize(self.n);
        w.bool(self.pos.is_some());
        if let Some(p) = &self.pos {
            p.write_to(&mut w);
        }
        w.bool(self.neg.is_some());
        if let Some(ng) = &self.neg {
            ng.write_to(&mut w);
        }
        w.f64(self.log_wealth);
        w.f64(self.max_log_wealth);
        w.buf
    }

    /// Restore from a snapshot written by `to_bytes`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, WaldError> {
        let mut r = ByteReader::new(bytes, SNAP_SR)?;
        let null_mean = r.finite_f64()?;
        let threshold = r.finite_f64()?;
        let side = Side::from_tag(r.u8()?)?;
        let strategy = Strategy::from_tag(r.u8()?)?;
        if null_mean <= 0.0 || null_mean >= 1.0 {
            return Err(WaldError::InvalidNullMean(null_mean));
        }
        if threshold <= 1.0 {
            return Err(WaldError::InvalidThreshold(threshold));
        }
        let n = r.usize()?;
        let pos = if r.bool()? {
            Some(SrUpper::read_from(&mut r, strategy)?)
        } else {
            None
        };
        let neg = if r.bool()? {
            Some(SrUpper::read_from(&mut r, strategy)?)
        } else {
            None
        };
        let log_wealth = r.any_f64()?;
        let max_log_wealth = r.any_f64()?;
        r.finish()?;
        Ok(Self {
            null_mean,
            threshold,
            log_threshold: threshold.ln(),
            side,
            strategy,
            n,
            pos,
            neg,
            log_wealth,
            max_log_wealth,
        })
    }
}

// ---------------------------------------------------------------------------
// Wang & Ramdas (2022) e-BH Multiple Testing Under Arbitrary Dependence
// ---------------------------------------------------------------------------
/// Select indices of rejected hypotheses at False Discovery Rate `alpha` using the e-BH
/// procedure (Wang & Ramdas 2022), valid under **arbitrary dependence** among e-values.
pub fn ebh_discoveries(e_values: &[f64], alpha: f64) -> Result<Vec<usize>, WaldError> {
    if !alpha.is_finite() || alpha <= 0.0 || alpha >= 1.0 {
        return Err(WaldError::InvalidAlpha(alpha));
    }
    if e_values.is_empty() {
        return Ok(Vec::new());
    }
    let mut order: Vec<(usize, f64)> = Vec::with_capacity(e_values.len());
    for (idx, &ev) in e_values.iter().enumerate() {
        if !ev.is_finite() || ev < 0.0 {
            return Err(WaldError::InvalidEValue {
                index: idx,
                value: ev,
            });
        }
        order.push((idx, ev));
    }
    // Sort by e-value DESC, tie-breaking deterministically by index ASC.
    order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let k_total = e_values.len() as f64;
    let mut best_rank = 0_usize;
    for (pos, &(_, ev)) in order.iter().enumerate() {
        let rank = pos + 1;
        // Condition: (rank * e_(rank)) / K >= 1 / alpha  <=>  rank * alpha * e_(rank) >= K
        if (rank as f64) * alpha * ev >= k_total - 1e-13 {
            best_rank = rank;
        }
    }

    let mut discovered: Vec<usize> = order[..best_rank].iter().map(|&(idx, _)| idx).collect();
    discovered.sort_unstable();
    Ok(discovered)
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
    fn intersection_confidence_sequence_simultaneous_coverage_and_monotonicity() {
        let true_mu = 0.35;
        let alpha = 0.05;
        let n_streams = 400;
        let horizon = 300;
        let mut rng = 9_999_u64;
        let mut covered_all_t = 0_usize;

        for _ in 0..n_streams {
            let mut proc = EProcess::new(0.50, alpha, Side::TwoSided, Strategy::Ons, 200).unwrap();
            let mut ok = true;
            let mut prev_low = 0.0_f64;
            let mut prev_high = 1.0_f64;
            for _ in 0..horizon {
                let x = if rand_u01(&mut rng) < true_mu {
                    1.0
                } else {
                    0.0
                };
                let st = proc.update(x).unwrap();
                // Intersection CS must never expand!
                assert!(st.ci_low >= prev_low - 1e-15);
                assert!(st.ci_high <= prev_high + 1e-15);
                prev_low = st.ci_low;
                prev_high = st.ci_high;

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
    fn resetting_and_shiryaev_roberts_detectors_and_snapshots() {
        let mut det = ResettingEProcess::new(0.15, 20.0, Side::Greater, Strategy::Ons).unwrap();
        let mut sr =
            ShiryaevRobertsDetector::new(0.15, 500.0, Side::Greater, Strategy::Ons).unwrap();
        let mut rng = 123_456_u64;
        let mut cusum_alarm: Option<usize> = None;
        let mut sr_alarm: Option<usize> = None;

        for t in 1..=300 {
            let p = if t <= 150 { 0.10 } else { 0.40 };
            let x = if rand_u01(&mut rng) < p { 1.0 } else { 0.0 };
            if det.update(x).unwrap().alarm && cusum_alarm.is_none() {
                cusum_alarm = Some(t);
            }
            if sr.update(x).unwrap().alarm && sr_alarm.is_none() {
                sr_alarm = Some(t);
            }
        }
        assert!(cusum_alarm.unwrap() > 150 && cusum_alarm.unwrap() <= 230);
        assert!(sr_alarm.unwrap() > 150 && sr_alarm.unwrap() <= 230);

        // Exact snapshot roundtrip across all 4 stateful types
        let det_rt = ResettingEProcess::from_bytes(&det.to_bytes()).unwrap();
        assert_eq!(det, det_rt);
        let sr_rt = ShiryaevRobertsDetector::from_bytes(&sr.to_bytes()).unwrap();
        assert_eq!(sr, sr_rt);

        let mut ab = TwoSampleEProcess::new(0.0, 0.05, Side::Greater, Strategy::Ons, 100).unwrap();
        ab.update_batch(&[(0.1, 0.9), (0.2, 0.8), (0.0, 1.0)])
            .unwrap();
        let ab_rt = TwoSampleEProcess::from_bytes(&ab.to_bytes()).unwrap();
        assert_eq!(ab, ab_rt);
    }

    #[test]
    fn readme_v030_snippet() {
        let mut sla = EProcess::new(0.05, 0.05, Side::Greater, Strategy::Ons, 0).unwrap();
        let st = sla.update_batch(&[0.0, 1.0, 0.0, 1.0, 1.0]).unwrap();
        assert_eq!((st.ci_low, st.ci_high), (0.0, 1.0));
    }
}
