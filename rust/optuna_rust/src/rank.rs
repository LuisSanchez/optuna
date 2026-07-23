//! Non-domination ranking kernels.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use crate::pareto::{is_pareto_front, unique_lexsorted};

/// Rank by unique values of a 1D objective (lower is better).
fn rank_1d(loss: ArrayView2<f64>) -> Vec<i64> {
    let n = loss.nrows();
    let mut vals: Vec<(f64, usize)> = (0..n).map(|i| (loss[[i, 0]], i)).collect();
    vals.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut ranks = vec![0i64; n];
    if n == 0 {
        return ranks;
    }
    let mut rank = 0i64;
    ranks[vals[0].1] = 0;
    for w in vals.windows(2) {
        if w[1].0 != w[0].0 {
            rank += 1;
        }
        ranks[w[1].1] = rank;
    }
    ranks
}

/// Unconstrained non-domination rank (mirrors `_calculate_nondomination_rank`).
pub fn calculate_nondomination_rank(loss_values: ArrayView2<f64>, n_below: Option<usize>) -> Vec<i64> {
    let n = loss_values.nrows();
    if n == 0 || n_below == Some(0) {
        return vec![0; n];
    }
    let m = loss_values.ncols();
    if m == 1 {
        return rank_1d(loss_values);
    }

    let (unique, inverse) = unique_lexsorted(loss_values);
    let n_unique = unique.nrows();
    let n_below = n_below.unwrap_or(n_unique).min(n_unique);

    let mut ranks_u = vec![0i64; n_unique];
    let mut rank = 0i64;
    // Active set of unique indices still unranked as Pareto layers.
    let mut active: Vec<usize> = (0..n_unique).collect();
    let mut active_loss = unique.clone();

    while n_unique - active.len() < n_below {
        let on_front = is_pareto_front(active_loss.view(), true);
        let mut next_active = Vec::new();
        let mut next_rows = Vec::new();
        for (local_i, &global_i) in active.iter().enumerate() {
            if on_front[local_i] {
                ranks_u[global_i] = rank;
            } else {
                next_active.push(global_i);
                next_rows.push(local_i);
            }
        }
        if next_active.is_empty() {
            break;
        }
        // Rebuild active_loss from remaining rows
        let mut new_loss = Array2::<f64>::zeros((next_rows.len(), m));
        for (r, &local_i) in next_rows.iter().enumerate() {
            new_loss.row_mut(r).assign(&active_loss.row(local_i));
        }
        active = next_active;
        active_loss = new_loss;
        rank += 1;
        // n_below is compared against n_unique - active.size in Python using remaining indices.
        // After assigning this front, check termination: number sorted = n_unique - active.len()
        // Loop condition checked at start; also need to assign remaining if we stop early.
        if n_unique.saturating_sub(active.len()) >= n_below {
            break;
        }
    }
    // Remaining get worst rank
    for &global_i in &active {
        ranks_u[global_i] = rank;
    }

    inverse.into_iter().map(|i| ranks_u[i]).collect()
}

/// Constrained NSGA-II style ranking (mirrors `_fast_non_domination_rank`).
pub fn fast_non_domination_rank(
    loss_values: ArrayView2<f64>,
    penalty: Option<ArrayView1<f64>>,
    n_below: Option<usize>,
) -> Result<Vec<i64>, String> {
    let n = loss_values.nrows();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut n_below = n_below.unwrap_or(n);
    if n_below == 0 {
        return Err("n_below must be a positive integer.".to_string());
    }

    let Some(penalty) = penalty else {
        return Ok(calculate_nondomination_rank(loss_values, Some(n_below)));
    };
    if penalty.len() != n {
        return Err(format!(
            "The length of penalty and loss_values must be same, but got len(penalty)={} and len(loss_values)={}.",
            penalty.len(),
            n
        ));
    }

    let mut ranks = vec![-1i64; n];
    let mut is_penalty_nan = vec![false; n];
    let mut is_feasible = vec![false; n];
    let mut is_infeasible = vec![false; n];
    for i in 0..n {
        let p = penalty[i];
        let nan = p.is_nan();
        is_penalty_nan[i] = nan;
        is_feasible[i] = !nan && p <= 0.0;
        is_infeasible[i] = !nan && p > 0.0;
    }

    // Feasible
    let feas_idx: Vec<usize> = (0..n).filter(|&i| is_feasible[i]).collect();
    if !feas_idx.is_empty() {
        let feas_loss = take_rows(loss_values, &feas_idx);
        let feas_ranks = calculate_nondomination_rank(feas_loss.view(), Some(n_below));
        for (k, &i) in feas_idx.iter().enumerate() {
            ranks[i] = feas_ranks[k];
        }
        n_below = n_below.saturating_sub(feas_idx.len());
    }

    // Infeasible: rank on penalty (1D)
    let infeas_idx: Vec<usize> = (0..n).filter(|&i| is_infeasible[i]).collect();
    let top_rank_infeasible = feas_idx
        .iter()
        .map(|&i| ranks[i])
        .max()
        .unwrap_or(-1)
        + 1;
    if !infeas_idx.is_empty() {
        let mut pen = Array2::<f64>::zeros((infeas_idx.len(), 1));
        for (k, &i) in infeas_idx.iter().enumerate() {
            pen[[k, 0]] = penalty[i];
        }
        let pen_ranks = calculate_nondomination_rank(pen.view(), Some(n_below));
        for (k, &i) in infeas_idx.iter().enumerate() {
            ranks[i] = top_rank_infeasible + pen_ranks[k];
        }
        n_below = n_below.saturating_sub(infeas_idx.len());
    }

    // NaN penalty
    let nan_idx: Vec<usize> = (0..n).filter(|&i| is_penalty_nan[i]).collect();
    let top_rank_nan = (0..n)
        .filter(|&i| !is_penalty_nan[i])
        .map(|i| ranks[i])
        .max()
        .unwrap_or(-1)
        + 1;
    if !nan_idx.is_empty() {
        let nan_loss = take_rows(loss_values, &nan_idx);
        let nan_ranks = calculate_nondomination_rank(nan_loss.view(), Some(n_below));
        for (k, &i) in nan_idx.iter().enumerate() {
            ranks[i] = top_rank_nan + nan_ranks[k];
        }
    }

    if ranks.iter().any(|&r| r == -1) {
        return Err("All the rank must be updated.".to_string());
    }
    Ok(ranks)
}

fn take_rows(loss: ArrayView2<f64>, indices: &[usize]) -> Array2<f64> {
    let m = loss.ncols();
    let mut out = Array2::<f64>::zeros((indices.len(), m));
    for (r, &i) in indices.iter().enumerate() {
        out.row_mut(r).assign(&loss.row(i));
    }
    out
}

#[allow(dead_code)]
fn _array1_placeholder(v: ArrayView1<f64>) -> Array1<f64> {
    v.to_owned()
}
