//! Cross-validation error standard deviation kernel.

/// Matches `CrossValidationErrorEvaluator` scale * population variance.
///
/// `scale = 1/k + 1/(k-1)`, `std = sqrt(scale * var)` with population `var` (ddof=0).
pub fn cv_error_std(scores: &[f64]) -> Result<f64, String> {
    let k = scores.len();
    if k <= 1 {
        return Err("The length of `scores` is expected to be greater than one.".to_string());
    }
    let mean = scores.iter().sum::<f64>() / k as f64;
    let var = scores.iter().map(|x| {
        let d = x - mean;
        d * d
    }).sum::<f64>() / k as f64;
    let scale = 1.0 / k as f64 + 1.0 / (k as f64 - 1.0);
    Ok((scale * var).sqrt())
}
