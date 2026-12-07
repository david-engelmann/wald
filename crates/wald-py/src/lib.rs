#![warn(missing_docs)]
//! Python bindings for the `wald` crate, built with PyO3 and imported as the `wald` package.
//!
//! Each class here wraps the core type of the same name and forwards to it; see the `wald` crate
//! documentation for the math and the parameter rules.

use std::str::FromStr;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use wald::{
    ebh_discoveries as core_ebh_discoveries, merge_e_values as core_merge_e_values,
    AuditStatus as CoreAuditStatus, DetectorStatus as CoreDetectorStatus, EProcess as CoreEProcess,
    LazyEProcess as CoreLazyEProcess, MergeRule, ResettingEProcess as CoreResettingEProcess,
    ShiryaevRobertsDetector as CoreShiryaevRobertsDetector, Side, Strategy,
    TwoSampleEProcess as CoreTwoSampleEProcess, WaldError,
};

fn to_py_err(err: WaldError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

/// Python `AuditStatus`: a read-only snapshot of an `EProcess` or `TwoSampleEProcess` audit,
/// wrapping `wald::AuditStatus`.
#[pyclass(name = "AuditStatus", module = "wald", frozen, from_py_object)]
#[derive(Debug, Clone)]
pub struct PyAuditStatus {
    inner: CoreAuditStatus,
}

#[pymethods]
impl PyAuditStatus {
    #[getter]
    fn n(&self) -> usize {
        self.inner.n
    }

    #[getter]
    fn e_value(&self) -> f64 {
        self.inner.e_value
    }

    #[getter]
    fn log_wealth(&self) -> f64 {
        self.inner.log_wealth
    }

    #[getter]
    fn max_e_value(&self) -> f64 {
        self.inner.max_e_value
    }

    #[getter]
    fn rejected(&self) -> bool {
        self.inner.rejected
    }

    #[getter]
    fn ci_low(&self) -> f64 {
        self.inner.ci_low
    }

    #[getter]
    fn ci_high(&self) -> f64 {
        self.inner.ci_high
    }

    fn __repr__(&self) -> String {
        format!(
            "AuditStatus(n={}, e_value={:.6}, log_wealth={:.6}, max_e_value={:.6}, rejected={}, ci_low={:.4}, ci_high={:.4})",
            self.inner.n,
            self.inner.e_value,
            self.inner.log_wealth,
            self.inner.max_e_value,
            self.inner.rejected,
            self.inner.ci_low,
            self.inner.ci_high
        )
    }
}

/// Python `DetectorStatus`: a read-only snapshot of a `ResettingEProcess` or
/// `ShiryaevRobertsDetector`, wrapping `wald::DetectorStatus`.
#[pyclass(name = "DetectorStatus", module = "wald", frozen, from_py_object)]
#[derive(Debug, Clone)]
pub struct PyDetectorStatus {
    inner: CoreDetectorStatus,
}

#[pymethods]
impl PyDetectorStatus {
    #[getter]
    fn n(&self) -> usize {
        self.inner.n
    }

    #[getter]
    fn e_value(&self) -> f64 {
        self.inner.e_value
    }

    #[getter]
    fn wealth(&self) -> f64 {
        self.inner.e_value
    }

    #[getter]
    fn log_wealth(&self) -> f64 {
        self.inner.log_wealth
    }

    #[getter]
    fn max_e_value(&self) -> f64 {
        self.inner.max_e_value
    }

    #[getter]
    fn alarm(&self) -> bool {
        self.inner.alarm
    }

    fn __repr__(&self) -> String {
        format!(
            "DetectorStatus(n={}, e_value={:.6}, log_wealth={:.6}, alarm={})",
            self.inner.n, self.inner.e_value, self.inner.log_wealth, self.inner.alarm
        )
    }
}

/// Python `EProcess`: an anytime-valid sequential mean audit with a confidence sequence,
/// wrapping `wald::EProcess`.
#[pyclass(name = "EProcess", module = "wald")]
pub struct PyEProcess {
    inner: CoreEProcess,
}

#[pymethods]
impl PyEProcess {
    #[new]
    #[pyo3(signature = (null_mean, alpha=0.05, side="greater", strategy="ons", cs_grid_size=200))]
    fn new(
        null_mean: f64,
        alpha: f64,
        side: &str,
        strategy: &str,
        cs_grid_size: usize,
    ) -> PyResult<Self> {
        let parsed_side = Side::from_str(side).map_err(to_py_err)?;
        let parsed_strategy = Strategy::from_str(strategy).map_err(to_py_err)?;
        let inner = CoreEProcess::new(null_mean, alpha, parsed_side, parsed_strategy, cs_grid_size)
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn null_mean(&self) -> f64 {
        self.inner.null_mean()
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha()
    }

    #[getter]
    fn side(&self) -> &'static str {
        self.inner.side().as_str()
    }

    #[getter]
    fn strategy(&self) -> &'static str {
        self.inner.strategy().as_str()
    }

    #[getter]
    fn cs_grid_size(&self) -> usize {
        self.inner.cs_grid_size()
    }

    #[getter]
    fn n(&self) -> usize {
        self.inner.n()
    }

    #[getter]
    fn is_rejected(&self) -> bool {
        self.inner.is_rejected()
    }

    fn predictable_bets(&self) -> (Option<f64>, Option<f64>) {
        self.inner.predictable_bets()
    }

    fn status(&self) -> PyAuditStatus {
        PyAuditStatus {
            inner: self.inner.status(),
        }
    }

    fn update(&mut self, value: f64) -> PyResult<PyAuditStatus> {
        let inner = self.inner.update(value).map_err(to_py_err)?;
        Ok(PyAuditStatus { inner })
    }

    fn update_batch(&mut self, py: Python<'_>, values: Vec<f64>) -> PyResult<PyAuditStatus> {
        let inner_ref = &mut self.inner;
        let inner = py
            .detach(|| inner_ref.update_batch(&values))
            .map_err(to_py_err)?;
        Ok(PyAuditStatus { inner })
    }

    fn update_until_reject(&mut self, py: Python<'_>, values: Vec<f64>) -> PyResult<PyAuditStatus> {
        let inner_ref = &mut self.inner;
        let inner = py
            .detach(|| inner_ref.update_until_reject(&values))
            .map_err(to_py_err)?;
        Ok(PyAuditStatus { inner })
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let inner = CoreEProcess::from_bytes(data).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "EProcess(null_mean={}, alpha={}, n={}, rejected={})",
            self.inner.null_mean(),
            self.inner.alpha(),
            self.inner.n(),
            self.inner.is_rejected(),
        )
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        let cls = py.get_type::<Self>();
        let from_bytes = cls.getattr("from_bytes")?.unbind();
        Ok((from_bytes, (self.to_bytes(py),)))
    }
}

/// Python `LazyEProcess`: an `EProcess` that buffers observations and folds them when a status
/// is read, wrapping `wald::LazyEProcess`.
#[pyclass(name = "LazyEProcess", module = "wald")]
pub struct PyLazyEProcess {
    inner: CoreLazyEProcess,
}

#[pymethods]
impl PyLazyEProcess {
    #[new]
    #[pyo3(signature = (null_mean, alpha=0.05, side="greater", strategy="ons", cs_grid_size=200))]
    fn new(
        null_mean: f64,
        alpha: f64,
        side: &str,
        strategy: &str,
        cs_grid_size: usize,
    ) -> PyResult<Self> {
        let parsed_side = Side::from_str(side).map_err(to_py_err)?;
        let parsed_strategy = Strategy::from_str(strategy).map_err(to_py_err)?;
        let inner =
            CoreLazyEProcess::new(null_mean, alpha, parsed_side, parsed_strategy, cs_grid_size)
                .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn null_mean(&self) -> f64 {
        self.inner.null_mean()
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha()
    }

    #[getter]
    fn side(&self) -> &'static str {
        self.inner.side().as_str()
    }

    #[getter]
    fn strategy(&self) -> &'static str {
        self.inner.strategy().as_str()
    }

    #[getter]
    fn cs_grid_size(&self) -> usize {
        self.inner.cs_grid_size()
    }

    #[getter]
    fn n(&self) -> usize {
        self.inner.n()
    }

    #[getter]
    fn is_rejected(&self) -> bool {
        self.inner.is_rejected()
    }

    #[getter]
    fn pending_observations(&self) -> usize {
        self.inner.pending_observations()
    }

    fn status(&mut self) -> PyAuditStatus {
        PyAuditStatus {
            inner: self.inner.status(),
        }
    }

    fn ci(&mut self) -> (f64, f64) {
        self.inner.ci()
    }

    fn update(&mut self, value: f64) -> PyResult<()> {
        self.inner.update(value).map_err(to_py_err)
    }

    fn update_batch(&mut self, values: Vec<f64>) -> PyResult<()> {
        self.inner.update_batch(&values).map_err(to_py_err)
    }

    fn update_until_reject(&mut self, values: Vec<f64>) -> PyResult<()> {
        self.inner.update_until_reject(&values).map_err(to_py_err)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let inner = CoreLazyEProcess::from_bytes(data).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "LazyEProcess(null_mean={}, alpha={}, n={}, rejected={})",
            self.inner.null_mean(),
            self.inner.alpha(),
            self.inner.n(),
            self.inner.is_rejected(),
        )
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        let cls = py.get_type::<Self>();
        let from_bytes = cls.getattr("from_bytes")?.unbind();
        Ok((from_bytes, (self.to_bytes(py),)))
    }
}

/// Python `TwoSampleEProcess`: an anytime-valid paired A/B test on observations in `[0, 1]`,
/// wrapping `wald::TwoSampleEProcess`.
#[pyclass(name = "TwoSampleEProcess", module = "wald")]
pub struct PyTwoSampleEProcess {
    inner: CoreTwoSampleEProcess,
}

#[pymethods]
impl PyTwoSampleEProcess {
    #[new]
    #[pyo3(signature = (null_margin=0.0, alpha=0.05, side="greater", strategy="ons", cs_grid_size=200))]
    fn new(
        null_margin: f64,
        alpha: f64,
        side: &str,
        strategy: &str,
        cs_grid_size: usize,
    ) -> PyResult<Self> {
        let parsed_side = Side::from_str(side).map_err(to_py_err)?;
        let parsed_strategy = Strategy::from_str(strategy).map_err(to_py_err)?;
        let inner = CoreTwoSampleEProcess::new(
            null_margin,
            alpha,
            parsed_side,
            parsed_strategy,
            cs_grid_size,
        )
        .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn null_margin(&self) -> f64 {
        self.inner.null_margin()
    }

    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha()
    }

    #[getter]
    fn side(&self) -> &'static str {
        self.inner.side().as_str()
    }

    #[getter]
    fn strategy(&self) -> &'static str {
        self.inner.strategy().as_str()
    }

    #[getter]
    fn cs_grid_size(&self) -> usize {
        self.inner.cs_grid_size()
    }

    #[getter]
    fn n(&self) -> usize {
        self.inner.n()
    }

    fn status(&self) -> PyAuditStatus {
        PyAuditStatus {
            inner: self.inner.status(),
        }
    }

    fn update(&mut self, baseline_a: f64, candidate_b: f64) -> PyResult<PyAuditStatus> {
        let inner = self
            .inner
            .update(baseline_a, candidate_b)
            .map_err(to_py_err)?;
        Ok(PyAuditStatus { inner })
    }

    fn update_batch(&mut self, py: Python<'_>, pairs: Vec<(f64, f64)>) -> PyResult<PyAuditStatus> {
        let inner_ref = &mut self.inner;
        let inner = py
            .detach(|| inner_ref.update_batch(&pairs))
            .map_err(to_py_err)?;
        Ok(PyAuditStatus { inner })
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let inner = CoreTwoSampleEProcess::from_bytes(data).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "TwoSampleEProcess(null_margin={}, alpha={}, n={})",
            self.inner.null_margin(),
            self.inner.alpha(),
            self.inner.n(),
        )
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        let cls = py.get_type::<Self>();
        let from_bytes = cls.getattr("from_bytes")?.unbind();
        Ok((from_bytes, (self.to_bytes(py),)))
    }
}

/// Python `ResettingEProcess`: a CUSUM-style resetting change detector, wrapping
/// `wald::ResettingEProcess`.
#[pyclass(name = "ResettingEProcess", module = "wald")]
pub struct PyResettingEProcess {
    inner: CoreResettingEProcess,
}

#[pymethods]
impl PyResettingEProcess {
    #[new]
    #[pyo3(signature = (null_mean, threshold=20.0, side="greater", strategy="ons"))]
    fn new(null_mean: f64, threshold: f64, side: &str, strategy: &str) -> PyResult<Self> {
        let parsed_side = Side::from_str(side).map_err(to_py_err)?;
        let parsed_strategy = Strategy::from_str(strategy).map_err(to_py_err)?;
        let inner = CoreResettingEProcess::new(null_mean, threshold, parsed_side, parsed_strategy)
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn null_mean(&self) -> f64 {
        self.inner.null_mean()
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold()
    }

    #[getter]
    fn side(&self) -> &'static str {
        self.inner.side().as_str()
    }

    #[getter]
    fn strategy(&self) -> &'static str {
        self.inner.strategy().as_str()
    }

    #[getter]
    fn n(&self) -> usize {
        self.inner.n()
    }

    fn update(&mut self, value: f64) -> PyResult<PyDetectorStatus> {
        let inner = self.inner.update(value).map_err(to_py_err)?;
        Ok(PyDetectorStatus { inner })
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let inner = CoreResettingEProcess::from_bytes(data).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "ResettingEProcess(null_mean={}, threshold={}, n={})",
            self.inner.null_mean(),
            self.inner.threshold(),
            self.inner.n(),
        )
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        let cls = py.get_type::<Self>();
        let from_bytes = cls.getattr("from_bytes")?.unbind();
        Ok((from_bytes, (self.to_bytes(py),)))
    }
}

/// Python `ShiryaevRobertsDetector`: a Shiryaev-Roberts change detector, wrapping
/// `wald::ShiryaevRobertsDetector`.
#[pyclass(name = "ShiryaevRobertsDetector", module = "wald")]
pub struct PyShiryaevRobertsDetector {
    inner: CoreShiryaevRobertsDetector,
}

#[pymethods]
impl PyShiryaevRobertsDetector {
    #[new]
    #[pyo3(signature = (null_mean, threshold=500.0, side="greater", strategy="ons"))]
    fn new(null_mean: f64, threshold: f64, side: &str, strategy: &str) -> PyResult<Self> {
        let parsed_side = Side::from_str(side).map_err(to_py_err)?;
        let parsed_strategy = Strategy::from_str(strategy).map_err(to_py_err)?;
        let inner =
            CoreShiryaevRobertsDetector::new(null_mean, threshold, parsed_side, parsed_strategy)
                .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn null_mean(&self) -> f64 {
        self.inner.null_mean()
    }

    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold()
    }

    #[getter]
    fn side(&self) -> &'static str {
        self.inner.side().as_str()
    }

    #[getter]
    fn strategy(&self) -> &'static str {
        self.inner.strategy().as_str()
    }

    #[getter]
    fn n(&self) -> usize {
        self.inner.n()
    }

    fn update(&mut self, value: f64) -> PyResult<PyDetectorStatus> {
        let inner = self.inner.update(value).map_err(to_py_err)?;
        Ok(PyDetectorStatus { inner })
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        let inner = CoreShiryaevRobertsDetector::from_bytes(data).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "ShiryaevRobertsDetector(null_mean={}, threshold={}, n={})",
            self.inner.null_mean(),
            self.inner.threshold(),
            self.inner.n(),
        )
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Py<PyAny>, (Bound<'py, PyBytes>,))> {
        let cls = py.get_type::<Self>();
        let from_bytes = cls.getattr("from_bytes")?.unbind();
        Ok((from_bytes, (self.to_bytes(py),)))
    }
}

#[pyfunction]
#[pyo3(signature = (e_values, alpha=0.05))]
fn ebh_discoveries(py: Python<'_>, e_values: Vec<f64>, alpha: f64) -> PyResult<Vec<usize>> {
    py.detach(|| core_ebh_discoveries(&e_values, alpha))
        .map_err(to_py_err)
}

#[pyfunction]
#[pyo3(signature = (e_values, rule="average"))]
fn merge_e_values(py: Python<'_>, e_values: Vec<f64>, rule: &str) -> PyResult<f64> {
    let parsed = MergeRule::from_str(rule).map_err(to_py_err)?;
    py.detach(|| core_merge_e_values(&e_values, parsed))
        .map_err(to_py_err)
}

#[pymodule]
fn _wald(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAuditStatus>()?;
    m.add_class::<PyDetectorStatus>()?;
    m.add_class::<PyEProcess>()?;
    m.add_class::<PyLazyEProcess>()?;
    m.add_class::<PyTwoSampleEProcess>()?;
    m.add_class::<PyResettingEProcess>()?;
    m.add_class::<PyShiryaevRobertsDetector>()?;
    m.add_function(wrap_pyfunction!(ebh_discoveries, m)?)?;
    m.add_function(wrap_pyfunction!(merge_e_values, m)?)?;
    Ok(())
}
