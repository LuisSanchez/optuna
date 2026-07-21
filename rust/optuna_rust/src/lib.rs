//! Optional Rust acceleration for Optuna multi-objective and terminator kernels.
//! Python API remains authoritative; this extension must match the pure-Python results.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3::Bound;

/// Row-major loss matrix utilities.
fn nrows(data: &[f64], ncols: usize) -> usize {
    if ncols == 0 {
        0
    } else {
        data.len() / ncols
    }
}

fn row_slice(data: &[f64], ncols: usize, i: usize) -> &[f64] {
    let start = i * ncols;
    &data[start..start + ncols]
}

fn unique_lexsorted_rows(data: &[f64], ncols: usize) -> (Vec<f64>, Vec<usize>) {
    let n = nrows(data, ncols);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        let ri = row_slice(data, ncols, i);
        let rj = row_slice(data, ncols, j);
        for (a, b) in ri.iter().zip(rj.iter()) {
            match a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal) {
                std::cmp::Ordering::Equal => continue,
                o => return o,
            }
        }
        std::cmp::Ordering::Equal
    });

    let mut unique: Vec<f64> = Vec::new();
    let mut inverse = vec![0usize; n];
    let mut u_idx = 0usize;
    for (pos, &orig) in order.iter().enumerate() {
        let row = row_slice(data, ncols, orig);
        if pos == 0 {
            unique.extend_from_slice(row);
            inverse[orig] = 0;
            continue;
        }
        let prev_orig = order[pos - 1];
        let prev = row_slice(data, ncols, prev_orig);
        let same = row.iter().zip(prev.iter()).all(|(a, b)| a == b);
        if !same {
            u_idx += 1;
            unique.extend_from_slice(row);
        }
        inverse[orig] = u_idx;
    }
    (unique, inverse)
}

fn is_pareto_front_1d(unique: &[f64], ncols: usize) -> Vec<bool> {
    let n = nrows(unique, ncols);
    let mut on_front = vec![false; n];
    if n > 0 {
        on_front[0] = true;
    }
    on_front
}

fn is_pareto_front_2d(unique: &[f64], ncols: usize) -> Vec<bool> {
    let n = nrows(unique, ncols);
    let mut on_front = vec![true; n];
    if n == 0 {
        return on_front;
    }
    let mut cummin = unique[1];
    for i in 1..n {
        let v1 = unique[i * ncols + 1];
        // True if cummin value1 is a new minimum (strict).
        on_front[i] = v1 < cummin;
        if v1 < cummin {
            cummin = v1;
        }
    }
    on_front
}

fn is_pareto_front_nd(unique: &[f64], ncols: usize) -> Vec<bool> {
    let n = nrows(unique, ncols);
    let mut on_front = vec![false; n];
    // Work on objectives 1..ncols (skip objective 0; lexsorted).
    let mut remaining: Vec<usize> = (0..n).collect();
    while let Some(&top) = remaining.first() {
        on_front[top] = true;
        let top_row = &unique[top * ncols + 1..top * ncols + ncols];
        remaining = remaining
            .into_iter()
            .filter(|&i| {
                if i == top {
                    return false;
                }
                let row = &unique[i * ncols + 1..i * ncols + ncols];
                row.iter().zip(top_row.iter()).any(|(a, b)| a < b)
            })
            .collect();
    }
    on_front
}

fn is_pareto_front_for_unique_sorted(unique: &[f64], ncols: usize) -> Vec<bool> {
    let n = nrows(unique, ncols);
    if n == 0 {
        return vec![];
    }
    match ncols {
        1 => is_pareto_front_1d(unique, ncols),
        2 => is_pareto_front_2d(unique, ncols),
        _ => is_pareto_front_nd(unique, ncols),
    }
}

/// Public pure-Rust Pareto front on a row-major loss matrix.
pub fn is_pareto_front_rust(data: &[f64], ncols: usize, assume_unique_lexsorted: bool) -> Vec<bool> {
    let n = nrows(data, ncols);
    if n == 0 {
        return vec![];
    }
    if assume_unique_lexsorted {
        return is_pareto_front_for_unique_sorted(data, ncols);
    }
    let (unique, inverse) = unique_lexsorted_rows(data, ncols);
    let on_front_u = is_pareto_front_for_unique_sorted(&unique, ncols);
    inverse.into_iter().map(|i| on_front_u[i]).collect()
}

fn calculate_nondomination_rank_rust(data: &[f64], ncols: usize, n_below: Option<usize>) -> Vec<i64> {
    let n = nrows(data, ncols);
    if n == 0 || n_below == Some(0) || matches!(n_below, Some(x) if x == 0) {
        return vec![0; n];
    }
    if n_below.is_some_and(|x| x <= 0) {
        return vec![0; n];
    }

    if ncols == 1 {
        // ranks via unique on first objective (stable unique values order).
        let mut vals: Vec<(f64, usize)> = data.iter().copied().enumerate().map(|(i, v)| (v, i)).collect();
        vals.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut ranks = vec![0i64; n];
        let mut rank = 0i64;
        for i in 0..vals.len() {
            if i > 0 && vals[i].0 != vals[i - 1].0 {
                rank += 1;
            }
            ranks[vals[i].1] = rank;
        }
        return ranks;
    }

    let (unique, inverse) = unique_lexsorted_rows(data, ncols);
    let n_unique = nrows(&unique, ncols);
    let n_below_eff = n_below.unwrap_or(n_unique).min(n_unique);
    let mut ranks_u = vec![0i64; n_unique];
    let mut rank = 0i64;
    let mut active_data = unique;
    let mut indices: Vec<usize> = (0..n_unique).collect();

    while n_unique - indices.len() < n_below_eff {
        let on_front = is_pareto_front_for_unique_sorted(&active_data, ncols);
        let mut new_indices = Vec::new();
        let mut new_data = Vec::new();
        for (local_i, &gidx) in indices.iter().enumerate() {
            if on_front[local_i] {
                ranks_u[gidx] = rank;
            } else {
                new_indices.push(gidx);
                new_data.extend_from_slice(row_slice(&active_data, ncols, local_i));
            }
        }
        indices = new_indices;
        active_data = new_data;
        rank += 1;
        if indices.is_empty() {
            break;
        }
    }
    for &gidx in &indices {
        ranks_u[gidx] = rank;
    }
    inverse.into_iter().map(|i| ranks_u[i]).collect()
}

/// Fast non-domination rank with optional penalty vector (NaN = missing).
pub fn fast_non_domination_rank_rust(
    data: &[f64],
    ncols: usize,
    penalty: Option<&[f64]>,
    n_below: Option<usize>,
) -> Result<Vec<i64>, String> {
    let n = nrows(data, ncols);
    if n == 0 {
        return Ok(vec![]);
    }
    let mut n_below_eff = n_below.unwrap_or(n);
    if n_below_eff == 0 {
        return Err("n_below must be a positive integer.".into());
    }

    let Some(pen) = penalty else {
        return Ok(calculate_nondomination_rank_rust(data, ncols, Some(n_below_eff)));
    };
    if pen.len() != n {
        return Err(format!(
            "The length of penalty and loss_values must be same, but got len(penalty)={} and len(loss_values)={}.",
            pen.len(),
            n
        ));
    }

    let mut ranks = vec![-1i64; n];
    let mut feasible_idx = Vec::new();
    let mut infeasible_idx = Vec::new();
    let mut nan_idx = Vec::new();
    for i in 0..n {
        let p = pen[i];
        if p.is_nan() {
            nan_idx.push(i);
        } else if p <= 0.0 {
            feasible_idx.push(i);
        } else {
            infeasible_idx.push(i);
        }
    }

    // Feasible
    if !feasible_idx.is_empty() {
        let mut sub = Vec::with_capacity(feasible_idx.len() * ncols);
        for &i in &feasible_idx {
            sub.extend_from_slice(row_slice(data, ncols, i));
        }
        let r = calculate_nondomination_rank_rust(&sub, ncols, Some(n_below_eff));
        for (k, &i) in feasible_idx.iter().enumerate() {
            ranks[i] = r[k];
        }
        n_below_eff = n_below_eff.saturating_sub(feasible_idx.len());
    }

    // Infeasible: rank by penalty as 1D objective
    let top_rank_infeasible = feasible_idx
        .iter()
        .map(|&i| ranks[i])
        .max()
        .unwrap_or(-1)
        + 1;
    if !infeasible_idx.is_empty() {
        let mut sub = Vec::with_capacity(infeasible_idx.len());
        for &i in &infeasible_idx {
            sub.push(pen[i]);
        }
        let r = calculate_nondomination_rank_rust(&sub, 1, Some(n_below_eff));
        for (k, &i) in infeasible_idx.iter().enumerate() {
            ranks[i] = top_rank_infeasible + r[k];
        }
        n_below_eff = n_below_eff.saturating_sub(infeasible_idx.len());
    }

    let top_rank_nan = ranks
        .iter()
        .enumerate()
        .filter(|(i, _)| !pen[*i].is_nan())
        .map(|(_, &r)| r)
        .max()
        .unwrap_or(-1)
        + 1;
    if !nan_idx.is_empty() {
        let mut sub = Vec::with_capacity(nan_idx.len() * ncols);
        for &i in &nan_idx {
            sub.extend_from_slice(row_slice(data, ncols, i));
        }
        let r = calculate_nondomination_rank_rust(&sub, ncols, Some(n_below_eff));
        for (k, &i) in nan_idx.iter().enumerate() {
            ranks[i] = top_rank_nan + r[k];
        }
    }

    if ranks.iter().any(|&r| r == -1) {
        return Err("All the rank must be updated.".into());
    }
    Ok(ranks)
}

fn inclusive_hv(point: &[f64], reference: &[f64]) -> f64 {
    let mut hv = 1.0;
    for (r, v) in reference.iter().zip(point.iter()) {
        hv *= r - v;
    }
    hv
}

fn compute_2d(sorted_pareto: &[f64], reference: &[f64]) -> f64 {
    let n = nrows(sorted_pareto, 2);
    let mut hv = 0.0;
    for i in 0..n {
        let x = sorted_pareto[i * 2];
        let y = sorted_pareto[i * 2 + 1];
        let rect_diag_y = if i == 0 {
            reference[1]
        } else {
            sorted_pareto[(i - 1) * 2 + 1]
        };
        // Python: rect_diag_y = concat(reference[1:], sols[:-1,1]) so for i=0 it's ref[1],
        // for i>0 it's sols[i-1,1]. Edge: reference[0]-x times rect_diag_y - y
        let edge_x = reference[0] - x;
        let edge_y = rect_diag_y - y;
        hv += edge_x * edge_y;
    }
    // Wait, Python uses rect_diag_y = concat(reference_point[1:], sorted_pareto_sols[:-1, 1])
    // So for index i, rect_diag_y[i] = reference[1] if i==0 else sols[i-1, 1] — yes that's what I have.
    hv
}

fn compute_3d(sorted_pareto: &[f64], reference: &[f64]) -> f64 {
    let n = nrows(sorted_pareto, 3);
    let mut y_order: Vec<usize> = (0..n).collect();
    y_order.sort_by(|&i, &j| {
        sorted_pareto[i * 3 + 1]
            .partial_cmp(&sorted_pareto[j * 3 + 1])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut z_delta = vec![0.0f64; n * n];
    for (rank_y, &idx) in y_order.iter().enumerate() {
        z_delta[idx * n + rank_y] = reference[2] - sorted_pareto[idx * 3 + 2];
    }
    // maximum.accumulate axis 0 then axis 1 on (n,n) where row is x-order index
    // z_delta[y_order, arange(n)] = ... so rows are original x-sorted indices
    for i in 1..n {
        for j in 0..n {
            let a = z_delta[(i - 1) * n + j];
            let b = z_delta[i * n + j];
            if a > b {
                z_delta[i * n + j] = a;
            }
        }
    }
    for i in 0..n {
        for j in 1..n {
            let a = z_delta[i * n + (j - 1)];
            let b = z_delta[i * n + j];
            if a > b {
                z_delta[i * n + j] = a;
            }
        }
    }
    let mut x_delta = vec![0.0f64; n];
    let mut y_delta = vec![0.0f64; n];
    for i in 0..n {
        let x_vals_i = sorted_pareto[i * 3];
        let next_x = if i + 1 < n {
            sorted_pareto[(i + 1) * 3]
        } else {
            reference[0]
        };
        x_delta[i] = next_x - x_vals_i;
        let y_vals_i = sorted_pareto[y_order[i] * 3 + 1];
        let next_y = if i + 1 < n {
            sorted_pareto[y_order[i + 1] * 3 + 1]
        } else {
            reference[1]
        };
        y_delta[i] = next_y - y_vals_i;
    }
    // np.dot(np.dot(z_delta, y_delta), x_delta)
    let mut tmp = vec![0.0f64; n];
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            s += z_delta[i * n + j] * y_delta[j];
        }
        tmp[i] = s;
    }
    let mut hv = 0.0;
    for i in 0..n {
        hv += tmp[i] * x_delta[i];
    }
    hv
}

fn compute_hv(sorted_loss: &[f64], ncols: usize, reference: &[f64]) -> f64 {
    let n = nrows(sorted_loss, ncols);
    if n == 1 {
        return inclusive_hv(row_slice(sorted_loss, ncols, 0), reference);
    }
    if n == 2 {
        let mut hv1 = 1.0;
        let mut hv2 = 1.0;
        let mut intersec = 1.0;
        let r0 = row_slice(sorted_loss, ncols, 0);
        let r1 = row_slice(sorted_loss, ncols, 1);
        for d in 0..ncols {
            hv1 *= reference[d] - r0[d];
            hv2 *= reference[d] - r1[d];
            intersec *= reference[d] - r0[d].max(r1[d]);
        }
        return hv1 + hv2 - intersec;
    }
    let inclusive: Vec<f64> = (0..n)
        .map(|i| inclusive_hv(row_slice(sorted_loss, ncols, i), reference))
        .collect();
    let mut total = inclusive[n - 1];
    for i in 0..n - 1 {
        // limited_sols = max(sorted[i], sorted[j]) for j > i
        let mut limited = Vec::with_capacity((n - i - 1) * ncols);
        let ri = row_slice(sorted_loss, ncols, i);
        for j in (i + 1)..n {
            let rj = row_slice(sorted_loss, ncols, j);
            for d in 0..ncols {
                limited.push(ri[d].max(rj[d]));
            }
        }
        total += compute_exclusive_hv(&limited, ncols, inclusive[i], reference);
    }
    total
}

fn compute_exclusive_hv(limited: &[f64], ncols: usize, inclusive: f64, reference: &[f64]) -> f64 {
    let n = nrows(limited, ncols);
    assert!(n >= 1);
    if n <= 3 {
        return inclusive - compute_hv(limited, ncols, reference);
    }
    let on_front = is_pareto_front_rust(limited, ncols, true);
    let mut filtered = Vec::new();
    for i in 0..n {
        if on_front[i] {
            filtered.extend_from_slice(row_slice(limited, ncols, i));
        }
    }
    inclusive - compute_hv(&filtered, ncols, reference)
}

pub fn compute_hypervolume_rust(
    loss_vals: &[f64],
    ncols: usize,
    reference: &[f64],
    assume_pareto: bool,
) -> Result<f64, String> {
    if reference.len() != ncols {
        return Err("reference_point dimension mismatch".into());
    }
    let n = nrows(loss_vals, ncols);
    // Check domination of reference
    for i in 0..n {
        let row = row_slice(loss_vals, ncols, i);
        for d in 0..ncols {
            if row[d] > reference[d] {
                return Err(
                    "All points must dominate or equal the reference point. \
That is, for all points in the loss_vals and the coordinate `i`, \
`loss_vals[i] <= reference_point[i]`."
                        .into(),
                );
            }
        }
    }
    if reference.iter().any(|v| !v.is_finite()) {
        return Ok(f64::INFINITY);
    }
    if n == 0 {
        return Ok(0.0);
    }

    let sorted_pareto: Vec<f64> = if !assume_pareto {
        let (unique, _) = unique_lexsorted_rows(loss_vals, ncols);
        let on_front = is_pareto_front_for_unique_sorted(&unique, ncols);
        let mut out = Vec::new();
        let nu = nrows(&unique, ncols);
        for i in 0..nu {
            if on_front[i] {
                out.extend_from_slice(row_slice(&unique, ncols, i));
            }
        }
        out
    } else {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| {
            loss_vals[i * ncols]
                .partial_cmp(&loss_vals[j * ncols])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut out = Vec::with_capacity(loss_vals.len());
        for i in order {
            out.extend_from_slice(row_slice(loss_vals, ncols, i));
        }
        out
    };

    let hv = match ncols {
        2 => compute_2d(&sorted_pareto, reference),
        3 => compute_3d(&sorted_pareto, reference),
        _ => compute_hv(&sorted_pareto, ncols, reference),
    };
    Ok(if hv.is_finite() { hv } else { f64::INFINITY })
}

/// Population variance (ddof=0) * scale, then sqrt — matches CrossValidationErrorEvaluator.
pub fn cv_error_std_rust(scores: &[f64]) -> Result<f64, String> {
    let k = scores.len();
    if k <= 1 {
        return Err("The length of `scores` is expected to be greater than one.".into());
    }
    let mean = scores.iter().sum::<f64>() / k as f64;
    let var = scores.iter().map(|x| {
        let d = x - mean;
        d * d
    }).sum::<f64>() / k as f64;
    let scale = 1.0 / k as f64 + 1.0 / (k as f64 - 1.0);
    Ok((scale * var).sqrt())
}

// ---- Python bindings ----

fn array2_to_vec(arr: PyReadonlyArray2<'_, f64>) -> PyResult<(Vec<f64>, usize, usize)> {
    let arr = arr.as_array();
    let shape = arr.shape();
    if shape.len() != 2 {
        return Err(PyValueError::new_err("expected 2D array"));
    }
    let nrows = shape[0];
    let ncols = shape[1];
    let mut data = Vec::with_capacity(nrows * ncols);
    for i in 0..nrows {
        for j in 0..ncols {
            data.push(arr[[i, j]]);
        }
    }
    Ok((data, nrows, ncols))
}

#[pyfunction]
fn is_pareto_front<'py>(
    py: Python<'py>,
    loss_values: PyReadonlyArray2<'_, f64>,
    assume_unique_lexsorted: bool,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    let (data, _n, ncols) = array2_to_vec(loss_values)?;
    let on_front = is_pareto_front_rust(&data, ncols, assume_unique_lexsorted);
    Ok(PyArray1::from_vec(py, on_front))
}

#[pyfunction]
fn calculate_nondomination_rank<'py>(
    py: Python<'py>,
    loss_values: PyReadonlyArray2<'_, f64>,
    n_below: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let (data, _n, ncols) = array2_to_vec(loss_values)?;
    let ranks = calculate_nondomination_rank_rust(&data, ncols, n_below);
    Ok(PyArray1::from_vec(py, ranks))
}

#[pyfunction]
fn fast_non_domination_rank<'py>(
    py: Python<'py>,
    loss_values: PyReadonlyArray2<'_, f64>,
    penalty: Option<PyReadonlyArray1<'_, f64>>,
    n_below: Option<usize>,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let (data, n, ncols) = array2_to_vec(loss_values)?;
    let pen_owned: Option<Vec<f64>> = match penalty {
        Some(p) => {
            let a = p.as_array();
            if a.len() != n {
                return Err(PyValueError::new_err(format!(
                    "The length of penalty and loss_values must be same, but got len(penalty)={} and len(loss_values)={}.",
                    a.len(),
                    n
                )));
            }
            Some(a.iter().copied().collect())
        }
        None => None,
    };
    let ranks = fast_non_domination_rank_rust(&data, ncols, pen_owned.as_deref(), n_below)
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, ranks))
}

#[pyfunction]
fn compute_hypervolume(
    loss_vals: PyReadonlyArray2<'_, f64>,
    reference_point: PyReadonlyArray1<'_, f64>,
    assume_pareto: bool,
) -> PyResult<f64> {
    let (data, _n, ncols) = array2_to_vec(loss_vals)?;
    let reference: Vec<f64> = reference_point.as_array().iter().copied().collect();
    compute_hypervolume_rust(&data, ncols, &reference, assume_pareto).map_err(PyValueError::new_err)
}

#[pyfunction]
fn cv_error_std(scores: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let s: Vec<f64> = scores.as_array().iter().copied().collect();
    cv_error_std_rust(&s).map_err(PyValueError::new_err)
}

#[pymodule]
fn _optuna_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(is_pareto_front, m)?)?;
    m.add_function(wrap_pyfunction!(calculate_nondomination_rank, m)?)?;
    m.add_function(wrap_pyfunction!(fast_non_domination_rank, m)?)?;
    m.add_function(wrap_pyfunction!(compute_hypervolume, m)?)?;
    m.add_function(wrap_pyfunction!(cv_error_std, m)?)?;
    m.add("__version__", "0.1.0")?;
    Ok(())
}
