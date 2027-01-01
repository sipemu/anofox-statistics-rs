//! Partial and semi-partial correlation coefficients.

use crate::correlation::{mean, validate_correlation_input};
use crate::error::{Result, StatError};
use crate::utils::dist::t_sf;

/// Result of a partial correlation analysis
#[derive(Debug, Clone)]
pub struct PartialCorResult {
    /// Partial correlation coefficient
    pub estimate: f64,
    /// t-statistic
    pub statistic: f64,
    /// Degrees of freedom
    pub df: f64,
    /// p-value
    pub p_value: f64,
    /// Number of observations
    pub n: usize,
    /// Number of control variables
    pub n_controls: usize,
    /// Method name
    pub method: String,
}

/// Compute partial correlation between x and y controlling for z variables.
///
/// Partial correlation measures the linear relationship between two variables
/// while controlling for (removing the effect of) one or more other variables.
///
/// # Arguments
/// * `x` - First variable
/// * `y` - Second variable
/// * `z` - Control variables (matrix where each inner slice is one variable)
///
/// # Returns
/// * `PartialCorResult` containing the partial correlation and significance test
///
/// # Examples
/// ```
/// use anofox_statistics::correlation::partial_cor;
///
/// let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
/// let y = vec![2.0, 3.0, 5.0, 4.0, 6.0, 7.0, 8.0, 9.0, 11.0, 10.0];
/// let z1 = vec![1.5, 2.5, 2.0, 3.5, 4.0, 5.5, 6.0, 7.5, 8.0, 9.5];
///
/// let result = partial_cor(&x, &y, &[&z1]).unwrap();
/// println!("Partial r = {:.4}", result.estimate);
/// println!("p-value = {:.4}", result.p_value);
/// ```
///
/// The estimate is the correlation of the residuals of `x` and `y` from a
/// joint least-squares regression (with intercept) on all controls; the test
/// is `t = r sqrt((n - 2 - k) / (1 - r^2))` with `n - 2 - k` degrees of
/// freedom. For the Spearman version (`method = "spearman"` in ppcor), pass
/// the ranks of `x`, `y` and the controls.
///
/// If `x` or `y` is constant the correlation is undefined and `estimate`,
/// `statistic` and `p_value` are NaN, as in R.
///
/// # R equivalent
/// `ppcor::pcor.test(x, y, z)`
pub fn partial_cor(x: &[f64], y: &[f64], z: &[&[f64]]) -> Result<PartialCorResult> {
    let n = validate_correlation_input(x, y)?;

    validate_controls(z, n)?;

    let k = z.len(); // Number of control variables

    if k == 0 {
        // No control variables - just compute regular Pearson correlation
        return compute_simple_correlation(x, y, n);
    }

    // Need enough observations for the degrees of freedom
    if n <= k + 2 {
        return Err(StatError::InsufficientData {
            needed: k + 3,
            got: n,
        });
    }

    // Correlation of the residuals of x and y after a joint least-squares
    // regression (with intercept) on all controls, as ppcor::pcor.
    let x_res = compute_residuals(x, z);
    let y_res = compute_residuals(y, z);
    let r = if is_constant(x) || is_constant(y) {
        f64::NAN
    } else {
        pearson_r(&x_res, &y_res)
    };

    Ok(correlation_test(
        r,
        n,
        k,
        format!("Partial correlation (controlling for {} variable(s))", k),
    ))
}

/// Compute simple Pearson correlation coefficient (no control variables).
fn compute_simple_correlation(x: &[f64], y: &[f64], n: usize) -> Result<PartialCorResult> {
    let r = if is_constant(x) || is_constant(y) {
        f64::NAN
    } else {
        pearson_r(x, y)
    };
    Ok(correlation_test(
        r,
        n,
        0,
        "Pearson correlation (no controls)".to_string(),
    ))
}

/// Whether all values are equal, so that correlations with `v` are undefined.
/// Compares the values themselves: rounding in the mean or the residuals
/// leaves a tiny nonzero sum of squares for constants such as 0.1.
fn is_constant(v: &[f64]) -> bool {
    v.iter().all(|&a| a == v[0])
}

/// t-test of a (semi-)partial correlation `r` with `k` controls. An undefined
/// correlation (NaN) gives a NaN statistic and p-value.
fn correlation_test(r: f64, n: usize, k: usize, method: String) -> PartialCorResult {
    // Clamp to [-1, 1] (NaN stays NaN)
    let r = r.clamp(-1.0, 1.0);
    let df = (n - k - 2) as f64;

    let t_stat = if (1.0 - r * r).abs() < 1e-15 {
        // Perfect correlation: t approaches infinity
        if r > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    } else {
        r * (df / (1.0 - r * r)).sqrt()
    };

    let p_value = if t_stat.is_nan() {
        f64::NAN
    } else if t_stat.is_infinite() {
        0.0
    } else {
        2.0 * t_sf(t_stat.abs(), df)
    };

    PartialCorResult {
        estimate: r,
        statistic: t_stat,
        df,
        p_value,
        n,
        n_controls: k,
        method,
    }
}

/// Compute Pearson correlation coefficient.
fn pearson_r(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len();
    let mean_x = mean(x);
    let mean_y = mean(y);

    let mut sum_xy = 0.0;
    let mut sum_xx = 0.0;
    let mut sum_yy = 0.0;

    for i in 0..n {
        let dx = x[i] - mean_x;
        let dy = y[i] - mean_y;
        sum_xy += dx * dy;
        sum_xx += dx * dx;
        sum_yy += dy * dy;
    }

    if sum_xx > 0.0 && sum_yy > 0.0 {
        sum_xy / (sum_xx * sum_yy).sqrt()
    } else {
        0.0
    }
}

/// Semi-partial (part) correlation between x and y, controlling for z on y only.
///
/// Measures the correlation between x and the residuals of y after removing
/// the effect of z. Also known as "part correlation".
///
/// # Arguments
/// * `x` - First variable (not adjusted)
/// * `y` - Second variable (will be adjusted for z)
/// * `z` - Control variables
///
/// # Returns
/// * `PartialCorResult` containing the semi-partial correlation
///
/// `y` is residualized on all controls jointly (least squares with
/// intercept), as ppcor does; the test is `t = r sqrt((n - 2 - k) / (1 - r^2))`
/// with `n - 2 - k` degrees of freedom. For the Spearman version, pass ranks.
///
/// If `x` or `y` is constant the correlation is undefined and `estimate`,
/// `statistic` and `p_value` are NaN, as in R.
///
/// # R equivalent
/// `ppcor::spcor.test(x, y, z)` (which removes `z` from `y` only)
pub fn semi_partial_cor(x: &[f64], y: &[f64], z: &[&[f64]]) -> Result<PartialCorResult> {
    let n = validate_correlation_input(x, y)?;

    validate_controls(z, n)?;

    let k = z.len();

    if k == 0 {
        return compute_simple_correlation(x, y, n);
    }

    if n <= k + 2 {
        return Err(StatError::InsufficientData {
            needed: k + 3,
            got: n,
        });
    }

    // Compute residuals of y after regressing on z
    let y_residuals = compute_residuals(y, z);

    // Compute correlation between x and residuals of y
    let r = if is_constant(x) || is_constant(y) {
        f64::NAN
    } else {
        pearson_r(x, &y_residuals)
    };

    Ok(correlation_test(
        r,
        n,
        k,
        format!(
            "Semi-partial correlation (controlling for {} variable(s) on y)",
            k
        ),
    ))
}

fn validate_controls(z: &[&[f64]], n: usize) -> Result<()> {
    for (i, zi) in z.iter().enumerate() {
        if zi.len() != n {
            return Err(StatError::InvalidParameter(format!(
                "Control variable {} has length {}, expected {}",
                i,
                zi.len(),
                n
            )));
        }
        // Check for non-finite values
        for (j, &val) in zi.iter().enumerate() {
            if !val.is_finite() {
                return Err(StatError::InvalidParameter(format!(
                    "Non-finite value in control variable {} at index {}",
                    i, j
                )));
            }
        }
    }
    Ok(())
}

/// Residuals of the least-squares regression of `y` on an intercept and all
/// control variables in `z` jointly (modified Gram-Schmidt QR of
/// `[1, z_1, ..., z_k]`; a control that is (numerically) a linear combination
/// of the intercept and the previous controls is dropped, like a pivoted QR).
fn compute_residuals(y: &[f64], z: &[&[f64]]) -> Vec<f64> {
    let n = y.len();
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(z.len() + 1);
    let inv = 1.0 / (n as f64).sqrt();
    basis.push(vec![inv; n]);
    for zi in z {
        let mut v = zi.to_vec();
        let norm0 = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        for q in &basis {
            let d: f64 = v.iter().zip(q).map(|(a, b)| a * b).sum();
            for (a, b) in v.iter_mut().zip(q) {
                *a -= d * b;
            }
        }
        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        if norm > 1e-10 * norm0.max(f64::MIN_POSITIVE) {
            for a in v.iter_mut() {
                *a /= norm;
            }
            basis.push(v);
        }
    }
    let mut r = y.to_vec();
    for q in &basis {
        let d: f64 = r.iter().zip(q).map(|(a, b)| a * b).sum();
        for (a, b) in r.iter_mut().zip(q) {
            *a -= d * b;
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_partial_cor_no_controls() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let y = vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0];

        let result = partial_cor(&x, &y, &[]).unwrap();

        assert!((result.estimate - 1.0).abs() < 1e-10);
        assert_eq!(result.n_controls, 0);
    }

    #[test]
    fn test_partial_cor_single_control() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let y = vec![2.1, 3.9, 6.1, 7.9, 10.1, 11.9, 14.1, 15.9, 18.1, 19.9];
        let z = vec![0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5];

        let result = partial_cor(&x, &y, &[&z]).unwrap();

        // Result should be between -1 and 1
        assert!(result.estimate >= -1.0 && result.estimate <= 1.0);
        assert_eq!(result.n_controls, 1);
        // x, y, z are all highly collinear, so partial correlation may be lower
        // Just verify the computation runs correctly
    }

    #[test]
    fn test_partial_cor_confounded() {
        // x and y are both caused by z (confounded)
        let z = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let x: Vec<f64> = z.iter().map(|&zi| zi * 2.0 + 0.1).collect();
        let y: Vec<f64> = z.iter().map(|&zi| zi * 3.0 - 0.1).collect();

        // Without control, x and y are correlated
        let result_no_control = partial_cor(&x, &y, &[]).unwrap();
        assert!(result_no_control.estimate > 0.9);

        // With z controlled, correlation should be much smaller
        let result_controlled = partial_cor(&x, &y, &[&z]).unwrap();
        assert!(result_controlled.estimate.abs() < result_no_control.estimate.abs());
    }

    #[test]
    fn test_partial_cor_multiple_controls() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let y = vec![2.0, 3.5, 5.0, 6.5, 8.0, 9.5, 11.0, 12.5, 14.0, 15.5];
        let z1 = vec![0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0];
        let z2 = vec![1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5];

        let result = partial_cor(&x, &y, &[&z1, &z2]).unwrap();

        assert!(result.estimate.abs() <= 1.0);
        assert_eq!(result.n_controls, 2);
    }

    #[test]
    fn semi_partial_rejects_non_finite_controls() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let y = [2.0, 1.0, 4.0, 3.0, 5.0];

        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let z = [1.0, 2.0, bad, 2.0, 1.0];
            assert!(matches!(
                semi_partial_cor(&x, &y, &[&z]),
                Err(StatError::InvalidParameter(_))
            ));
        }
    }

    #[test]
    fn test_semi_partial_cor() {
        let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        let y = vec![2.0, 4.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0, 19.0];
        let z = vec![0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5];

        let result = semi_partial_cor(&x, &y, &[&z]).unwrap();

        assert!(result.estimate.abs() <= 1.0);
        assert_eq!(result.n_controls, 1);
    }
}
