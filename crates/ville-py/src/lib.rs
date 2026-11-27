use std::str::FromStr;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use ville::{
    AuditStatus as CoreAuditStatus, DetectorStatus as CoreDetectorStatus, EProcess as CoreEProcess,
    ResettingEProcess as CoreResettingEProcess, Side, Strategy, VilleError,
};

fn to_py_err(err: VilleError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

#[pyclass(name = "AuditStatus", module = "ville", frozen)]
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

#[pyclass(name = "DetectorStatus", module = "ville", frozen)]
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

#[pyclass(name = "EProcess", module = "ville")]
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

    fn update_batch(&mut self, values: Vec<f64>) -> PyResult<PyAuditStatus> {
        let inner = self.inner.update_batch(&values).map_err(to_py_err)?;
        Ok(PyAuditStatus { inner })
    }
}

#[pyclass(name = "ResettingEProcess", module = "ville")]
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
}

#[pymodule]
fn _ville(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyAuditStatus>()?;
    m.add_class::<PyDetectorStatus>()?;
    m.add_class::<PyEProcess>()?;
    m.add_class::<PyResettingEProcess>()?;
    Ok(())
}
