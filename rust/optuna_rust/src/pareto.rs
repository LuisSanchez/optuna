//! Pareto front detection kernels (mirrors `optuna.study._multi_objective`).

use ndarray::{Array2, ArrayView2};

fn rows_equal(a: ArrayView2<f64>, i: usize, j: usize) -> bool {
    let m = a.ncols();
    for k in 0..m {
        if a[[i, k]] != a[[j, k]] {
            return false;
        }
    }
    true
}

/// Return unique rows sorted lexicographically and an inverse map of length `n`.
///
/// Mirrors `np.unique(loss_values, axis=0, return_inverse=True)`.
pub fn unique_lexsorted(loss: ArrayView2<f64>) -> (Array2<f64>, Vec<usize>) {
    let n = loss.nrows();
    let m = loss.ncols();
    if n == 0 {
        return (Array2::zeros((0, m)), Vec::new());
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        for k in 0..m {
            let ai = loss[[i, k]];
            let aj = loss[[j, k]];
            match ai.partial_cmp(&aj) {
                Some(std::cmp::Ordering::Equal) => {}
                Some(ord) => return ord,
                None => return ai.to_bits().cmp(&aj.to_bits()),
            }
        }
        std::cmp::Ordering::Equal
    });

    let mut unique_src: Vec<usize> = Vec::with_capacity(n);
    let mut inverse = vec![0usize; n];
    unique_src.push(order[0]);
    inverse[order[0]] = 0;
    for &idx in order.iter().skip(1) {
        let prev = *unique_src.last().unwrap();
        if rows_equal(loss, prev, idx) {
            inverse[idx] = unique_src.len() - 1;
        } else {
            inverse[idx] = unique_src.len();
            unique_src.push(idx);
        }
    }

    let n_unique = unique_src.len();
    let mut unique = Array2::<f64>::zeros((n_unique, m));
    for (ui, &src) in unique_src.iter().enumerate() {
        for k in 0..m {
            unique[[ui, k]] = loss[[src, k]];
        }
    }
    (unique, inverse)
}

fn is_pareto_front_1d(unique: ArrayView2<f64>) -> Vec<bool> {
    let n = unique.nrows();
    let mut on_front = vec![false; n];
    if n > 0 {
        on_front[0] = true;
    }
    on_front
}

fn is_pareto_front_2d(unique: ArrayView2<f64>) -> Vec<bool> {
    let n = unique.nrows();
    if n == 0 {
        return Vec::new();
    }
    let mut on_front = vec![true; n];
    let mut cummin = unique[[0, 1]];
    for i in 1..n {
        let v = unique[[i, 1]];
        if v < cummin {
            cummin = v;
            on_front[i] = true;
        } else {
            on_front[i] = false;
        }
    }
    on_front
}

fn is_pareto_front_nd(unique: ArrayView2<f64>) -> Vec<bool> {
    // Skip first objective (lexsorted): trials[j] cannot dominate trials[i] for i < j.
    let n = unique.nrows();
    let m = unique.ncols();
    if n == 0 {
        return Vec::new();
    }
    let mut on_front = vec![false; n];
    let mut remaining: Vec<usize> = (0..n).collect();

    while !remaining.is_empty() {
        let top = remaining[0];
        on_front[top] = true;
        let mut next = Vec::with_capacity(remaining.len());
        for &idx in &remaining {
            let mut any_less = false;
            for k in 1..m {
                if unique[[idx, k]] < unique[[top, k]] {
                    any_less = true;
                    break;
                }
            }
            if any_less {
                next.push(idx);
            }
        }
        remaining = next;
    }
    on_front
}

pub fn is_pareto_front_for_unique_sorted(unique: ArrayView2<f64>) -> Vec<bool> {
    let m = unique.ncols();
    if m <= 1 {
        is_pareto_front_1d(unique)
    } else if m == 2 {
        is_pareto_front_2d(unique)
    } else {
        is_pareto_front_nd(unique)
    }
}

/// Public kernel matching Python `_is_pareto_front`.
pub fn is_pareto_front(loss_values: ArrayView2<f64>, assume_unique_lexsorted: bool) -> Vec<bool> {
    if assume_unique_lexsorted {
        return is_pareto_front_for_unique_sorted(loss_values);
    }
    let (unique, inverse) = unique_lexsorted(loss_values);
    let on_front_u = is_pareto_front_for_unique_sorted(unique.view());
    inverse.into_iter().map(|i| on_front_u[i]).collect()
}

pub fn filter_pareto_rows(loss: ArrayView2<f64>, on_front: &[bool]) -> Array2<f64> {
    let n_keep = on_front.iter().filter(|&&x| x).count();
    let m = loss.ncols();
    let mut out = Array2::<f64>::zeros((n_keep, m));
    let mut r = 0;
    for i in 0..loss.nrows() {
        if on_front[i] {
            out.row_mut(r).assign(&loss.row(i));
            r += 1;
        }
    }
    out
}

pub fn argsort_by_first_col(loss: ArrayView2<f64>) -> Vec<usize> {
    let n = loss.nrows();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        loss[[i, 0]]
            .partial_cmp(&loss[[j, 0]])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order
}

pub fn take_rows(loss: ArrayView2<f64>, indices: &[usize]) -> Array2<f64> {
    let m = loss.ncols();
    let mut out = Array2::<f64>::zeros((indices.len(), m));
    for (r, &i) in indices.iter().enumerate() {
        out.row_mut(r).assign(&loss.row(i));
    }
    out
}
