//! Optional Rust acceleration for Optuna numerical kernels.

mod error;
mod hypervolume;
mod pareto;
mod rank;

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3::{wrap_pyfunction, Bound};

/// Pareto front boolean mask (same semantics as Python `_is_pareto_front`).
#[pyfunction]
#[pyo3(signature = (loss_values, assume_unique_lexsorted))]
fn is_pareto_front<'py>(
    py: Python<'py>,
    loss_values: PyReadonlyArray2<'py, f64>,
    assume_unique_lexsorted: bool,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let loss = loss_values.as_array();
    let mask = pareto::is_pareto_front(loss, assume_unique_lexsorted);
    Ok(PyArray1::from_vec(py, mask))
}

/// Non-domination ranks (unconstrained).
#[pyfunction]
#[pyo3(signature = (loss_values, n_below=None))]
fn calculate_nondomination_rank<'py>(
    py: Python<'py>,
    loss_values: PyReadonlyArray2<'py, f64>,
    n_below: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let loss = loss_values.as_array();
    let ranks = rank::calculate_nondomination_rank(loss, n_below);
    Ok(PyArray1::from_vec(py, ranks))
}

/// Fast non-domination ranks (optional penalty / constraints).
#[pyfunction]
#[pyo3(signature = (loss_values, penalty=None, n_below=None))]
fn fast_non_domination_rank<'py>(
    py: Python<'py>,
    loss_values: PyReadonlyArray2<'py, f64>,
    penalty: Option<PyReadonlyArray1<'py, f64>>,
    n_below: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let loss = loss_values.as_array();
    let pen = penalty.as_ref().map(|p| p.as_array());
    match rank::fast_non_domination_rank(loss, pen, n_below) {
        Ok(ranks) => Ok(PyArray1::from_vec(py, ranks)),
        Err(msg) => Err(PyValueError::new_err(msg)),
    }
}

/// Exact hypervolume for any dimension (WFG for nD).
#[pyfunction]
#[pyo3(signature = (loss_vals, reference_point, assume_pareto=false))]
fn compute_hypervolume(
    loss_vals: PyReadonlyArray2<'_, f64>,
    reference_point: PyReadonlyArray1<'_, f64>,
    assume_pareto: bool,
) -> PyResult<f64> {
    let loss = loss_vals.as_array();
    let ref_p = reference_point.as_array();
    hypervolume::compute_hypervolume(loss, ref_p, assume_pareto).map_err(PyValueError::new_err)
}

/// Scaled CV error standard deviation used by CrossValidationErrorEvaluator.
#[pyfunction]
#[pyo3(signature = (scores))]
fn cv_error_std(scores: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let s = scores.as_array();
    let slice: Vec<f64> = s.iter().copied().collect();
    error::cv_error_std(&slice).map_err(PyValueError::new_err)
}

#[pymodule]
fn _optuna_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(is_pareto_front, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_nondomination_rank, m)?)?;
    m.add_function(wrap_pyfunction!(fast_non_domination_rank, m)?)?;
    m.add_function(wrap_pyfunction!(compute_hypervolume, m)?)?;
    m.add_function(wrap_pyfunction!(cv_error_std, m)?)?;
    m.add(
        "__all__",
        vec![
            "is_pareto_front",
            "calculate_nondomination_rank",
            "fast_non_domination_rank",
            "compute_hypervolume",
            "cv_error_std",
            "__version__",
        ],
    )?;
    Ok(())
}
