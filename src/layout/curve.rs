//! The two curve parameters of UMAP's low-dimensional similarity `1 / (1 + a d^(2b))`.
//!
//! Fitted by least squares to the offset exponential `1` for `d < min_dist` and
//! `exp(-(d - min_dist) / spread)` above, on 300 points from 0 to `3 spread`: the same target and grid as
//! `umap-learn`'s `find_ab_params`, which calls scipy's `curve_fit`. Here a damped Gauss-Newton
//! (Levenberg-Marquardt) loop with the exact Jacobian, in `f64`, from scipy's start (1, 1).

/// Curve parameters `a` and `b`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Curve {
    pub a: f32,
    pub b: f32,
}

const POINTS: usize = 300;
const MAX_STEPS: usize = 500;

/// Sum of squared residuals at (a, b), or `None` where the curve is undefined.
fn cost(xs: &[f64], ys: &[f64], a: f64, b: f64) -> Option<f64> {
    if !(a > 0.0 && b > 0.0 && a.is_finite() && b.is_finite()) {
        return None;
    }
    let s: f64 = xs.iter().zip(ys).map(|(&x, &y)| (1.0 / (1.0 + a * x.powf(2.0 * b)) - y).powi(2)).sum();
    s.is_finite().then_some(s)
}

/// Fits `a` and `b` for `min_dist` and `spread` (validated by the caller: `spread > 0`,
/// `0 <= min_dist <= spread`).
pub(crate) fn fit(min_dist: f32, spread: f32) -> Curve {
    let (md, sp) = (min_dist as f64, spread as f64);
    let xs: Vec<f64> = (0..POINTS).map(|i| 3.0 * sp * i as f64 / (POINTS - 1) as f64).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| if x < md { 1.0 } else { (-(x - md) / sp).exp() }).collect();
    let (mut a, mut b) = (1f64, 1f64);
    let Some(mut c) = cost(&xs, &ys, a, b) else { return Curve { a: 1.0, b: 1.0 } };
    let mut lambda = 1e-3;
    for _ in 0..MAX_STEPS {
        // Normal equations J^T J and J^T r of the residuals r = f - y.
        let (mut jaa, mut jab, mut jbb, mut ga, mut gb) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for (&x, &y) in xs.iter().zip(&ys) {
            if x <= 0.0 {
                // f(0) = 1 for every (a, b > 0): no gradient.
                continue;
            }
            let p = x.powf(2.0 * b);
            let u = 1.0 + a * p;
            let f = 1.0 / u;
            let r = f - y;
            let da = -p / (u * u);
            let db = -a * p * 2.0 * x.ln() / (u * u);
            jaa += da * da;
            jab += da * db;
            jbb += db * db;
            ga += da * r;
            gb += db * r;
        }
        let mut improved = false;
        for _ in 0..30 {
            let (m11, m22) = (jaa * (1.0 + lambda), jbb * (1.0 + lambda));
            let det = m11 * m22 - jab * jab;
            if det == 0.0 || !det.is_finite() {
                lambda *= 10.0;
                continue;
            }
            let sa = -(m22 * ga - jab * gb) / det;
            let sb = -(m11 * gb - jab * ga) / det;
            match cost(&xs, &ys, a + sa, b + sb) {
                Some(nc) if nc <= c => {
                    let done = (c - nc) <= 1e-15 * c.max(1e-300) && sa.abs() <= 1e-12 * a && sb.abs() <= 1e-12 * b;
                    a += sa;
                    b += sb;
                    c = nc;
                    lambda = (lambda / 10.0).max(1e-15);
                    improved = !done;
                    break;
                }
                _ => lambda *= 10.0,
            }
        }
        if !improved {
            break;
        }
    }
    Curve { a: a as f32, b: b as f32 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `umap-learn` 0.6 `find_ab_params(1.0, 0.1)` gives a = 1.5769, b = 0.8951 (its documented defaults).
    #[test]
    fn default_curve() {
        let c = fit(0.1, 1.0);
        assert!((c.a - 1.576_943_5).abs() < 1e-3 && (c.b - 0.895_060_6).abs() < 1e-3, "{c:?}");
    }
}
