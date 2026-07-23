//! Hypervolume (WFG / 2D / 3D) kernels matching `optuna._hypervolume.wfg`.

use ndarray::{Array2, ArrayView1, ArrayView2};

use crate::pareto::{
    argsort_by_first_col, filter_pareto_rows, is_pareto_front, take_rows, unique_lexsorted,
};

fn compute_2d(sorted_pareto: ArrayView2<f64>, reference_point: ArrayView1<f64>) -> f64 {
    let n = sorted_pareto.nrows();
    assert_eq!(sorted_pareto.ncols(), 2);
    assert_eq!(reference_point.len(), 2);
    let mut hv = 0.0;
    for i in 0..n {
        let edge_x = reference_point[0] - sorted_pareto[[i, 0]];
        let rect_diag_y = if i == 0 {
            reference_point[1]
        } else {
            sorted_pareto[[i - 1, 1]]
        };
        let edge_y = rect_diag_y - sorted_pareto[[i, 1]];
        hv += edge_x * edge_y;
    }
    hv
}

fn compute_3d(sorted_pareto: ArrayView2<f64>, reference_point: ArrayView1<f64>) -> f64 {
    let n = sorted_pareto.nrows();
    assert_eq!(sorted_pareto.ncols(), 3);
    assert_eq!(reference_point.len(), 3);

    // y_order = argsort of column 1
    let mut y_order: Vec<usize> = (0..n).collect();
    y_order.sort_by(|&i, &j| {
        sorted_pareto[[i, 1]]
            .partial_cmp(&sorted_pareto[[j, 1]])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // z_delta[y_order[k], k] = ref[2] - sorted[y_order[k], 2]
    let mut z_delta = vec![vec![0.0f64; n]; n];
    for (k, &yi) in y_order.iter().enumerate() {
        z_delta[yi][k] = reference_point[2] - sorted_pareto[[yi, 2]];
    }
    // maximum.accumulate along axis 0 then axis 1
    for i in 1..n {
        for j in 0..n {
            z_delta[i][j] = z_delta[i][j].max(z_delta[i - 1][j]);
        }
    }
    for i in 0..n {
        for j in 1..n {
            z_delta[i][j] = z_delta[i][j].max(z_delta[i][j - 1]);
        }
    }

    let mut x_delta = vec![0.0f64; n];
    let mut y_delta = vec![0.0f64; n];
    for i in 0..n {
        let x_next = if i + 1 < n {
            sorted_pareto[[i + 1, 0]]
        } else {
            reference_point[0]
        };
        x_delta[i] = x_next - sorted_pareto[[i, 0]];
        let y_next = if i + 1 < n {
            sorted_pareto[[y_order[i + 1], 1]]
        } else {
            reference_point[1]
        };
        y_delta[i] = y_next - sorted_pareto[[y_order[i], 1]];
    }

    // np.dot(np.dot(z_delta, y_delta), x_delta)
    let mut tmp = vec![0.0f64; n];
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            s += z_delta[i][j] * y_delta[j];
        }
        tmp[i] = s;
    }
    let mut hv = 0.0;
    for i in 0..n {
        hv += tmp[i] * x_delta[i];
    }
    hv
}

fn inclusive_hv_row(loss: ArrayView2<f64>, i: usize, reference_point: ArrayView1<f64>) -> f64 {
    let m = reference_point.len();
    let mut hv = 1.0;
    for k in 0..m {
        hv *= reference_point[k] - loss[[i, k]];
    }
    hv
}

fn compute_hv(sorted_loss: ArrayView2<f64>, reference_point: ArrayView1<f64>) -> f64 {
    let n = sorted_loss.nrows();
    let m = reference_point.len();
    if n == 1 {
        return inclusive_hv_row(sorted_loss, 0, reference_point);
    }
    if n == 2 {
        let mut hv1 = 1.0;
        let mut hv2 = 1.0;
        let mut intersec = 1.0;
        for k in 0..m {
            let r = reference_point[k];
            let v1 = sorted_loss[[0, k]];
            let v2 = sorted_loss[[1, k]];
            hv1 *= r - v1;
            hv2 *= r - v2;
            intersec *= r - v1.max(v2);
        }
        return hv1 + hv2 - intersec;
    }

    let mut inclusive = vec![0.0f64; n];
    for i in 0..n {
        inclusive[i] = inclusive_hv_row(sorted_loss, i, reference_point);
    }

    // limited_sols_array[i, j] = max(sorted[i], sorted[j]) elementwise for j > i used as limited_sols_array[i, i+1:]
    let mut hv = inclusive[n - 1];
    for i in 0..n - 1 {
        let limited = limited_from(sorted_loss, i);
        hv += compute_exclusive_hv(limited.view(), inclusive[i], reference_point);
    }
    hv
}

fn limited_from(sorted_loss: ArrayView2<f64>, i: usize) -> Array2<f64> {
    // rows j = i+1 .. n-1, each element max(sorted[i,k], sorted[j,k])
    let n = sorted_loss.nrows();
    let m = sorted_loss.ncols();
    let mut out = Array2::<f64>::zeros((n - i - 1, m));
    for (r, j) in (i + 1..n).enumerate() {
        for k in 0..m {
            out[[r, k]] = sorted_loss[[i, k]].max(sorted_loss[[j, k]]);
        }
    }
    out
}

fn compute_exclusive_hv(
    limited_sols: ArrayView2<f64>,
    inclusive_hv: f64,
    reference_point: ArrayView1<f64>,
) -> f64 {
    assert!(limited_sols.nrows() >= 1);
    if limited_sols.nrows() <= 3 {
        return inclusive_hv - compute_hv(limited_sols, reference_point);
    }
    let on_front = is_pareto_front(limited_sols, true);
    let filtered = filter_pareto_rows(limited_sols, &on_front);
    inclusive_hv - compute_hv(filtered.view(), reference_point)
}

/// Public API matching Python `compute_hypervolume`.
pub fn compute_hypervolume(
    loss_vals: ArrayView2<f64>,
    reference_point: ArrayView1<f64>,
    assume_pareto: bool,
) -> Result<f64, String> {
    let n = loss_vals.nrows();
    let m = loss_vals.ncols();
    if reference_point.len() != m {
        return Err("reference_point dimension mismatch".to_string());
    }

    for i in 0..n {
        for k in 0..m {
            if !(loss_vals[[i, k]] <= reference_point[k]) {
                return Err(
                    "All points must dominate or equal the reference point. \
That is, for all points in the loss_vals and the coordinate `i`, \
`loss_vals[i] <= reference_point[i]`."
                        .to_string(),
                );
            }
        }
    }

    if reference_point.iter().any(|x| !x.is_finite()) {
        // reference has no nan thanks to comparison above; non-finite => +inf
        return Ok(f64::INFINITY);
    }
    if n == 0 {
        return Ok(0.0);
    }

    let sorted_pareto = if !assume_pareto {
        let (unique, _) = unique_lexsorted(loss_vals);
        let on_front = is_pareto_front(unique.view(), true);
        filter_pareto_rows(unique.view(), &on_front)
    } else {
        let order = argsort_by_first_col(loss_vals);
        take_rows(loss_vals, &order)
    };

    if sorted_pareto.nrows() == 0 {
        return Ok(0.0);
    }

    let hv = if m == 2 {
        compute_2d(sorted_pareto.view(), reference_point)
    } else if m == 3 {
        compute_3d(sorted_pareto.view(), reference_point)
    } else {
        compute_hv(sorted_pareto.view(), reference_point)
    };

    Ok(if hv.is_finite() { hv } else { f64::INFINITY })
}
