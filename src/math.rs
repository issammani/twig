/// Computes ln(e^a + e^b) without overflow or underflow.
///
/// Subtracting the max keeps the exponent <= 0, so `exp` can't overflow.
#[inline]
pub fn log_add(a: f64, b: f64) -> f64 {
    // Using a plain compare here since:
    // - it's cheaper than max/min
    // - NaN propagates
    let (max, min) = if a > b { (a, b) } else { (b, a) };

    // max = -inf: both are zero probabilities.
    // max = +inf: result is +inf.
    // Either way `min - max` would be NaN.
    // NaN compares false, so it can land in `min` here: pass it through.
    if max.is_infinite() {
        return if min.is_nan() { min } else { max };
    }

    max + (min - max).exp().ln_1p()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::LN_2;

    const INF: f64 = f64::INFINITY;
    const NEG_INF: f64 = f64::NEG_INFINITY;

    fn assert_close(x: f64, y: f64) {
        let tol = 1e-14 * x.abs().max(y.abs()).max(1.0);
        assert!((x - y).abs() <= tol, "expected {y}, got {x}");
    }

    #[test]
    fn matches_naive_formula() {
        let vals = [-20.0, -1.0, 0.0, 0.3, 10.0];
        for &a in &vals {
            for &b in &vals {
                assert_close(log_add(a, b), (a.exp() + b.exp()).ln());
            }
        }
    }

    #[test]
    fn adds_probabilities() {
        assert_close(log_add(0.2f64.ln(), 0.3f64.ln()), 0.5f64.ln());
        assert_close(log_add(5.0, 5.0), 5.0 + LN_2);
    }

    #[test]
    fn is_commutative() {
        for &(a, b) in &[(-3.0, 4.0), (0.0, -50.0), (NEG_INF, 2.0)] {
            assert_eq!(log_add(a, b), log_add(b, a));
        }
    }

    #[test]
    fn no_overflow_or_underflow() {
        assert_close(log_add(1000.0, 1000.0), 1000.0 + LN_2);
        assert_close(log_add(-1000.0, -1000.0), -1000.0 + LN_2);
    }

    #[test]
    fn keeps_tiny_contributions() {
        assert_close(log_add(0.0, -40.0), (-40.0f64).exp());
    }

    #[test]
    fn infinities() {
        assert_eq!(log_add(NEG_INF, 3.0), 3.0);
        assert_eq!(log_add(3.0, NEG_INF), 3.0);
        assert_eq!(log_add(NEG_INF, NEG_INF), NEG_INF);
        assert_eq!(log_add(INF, 3.0), INF);
        assert_eq!(log_add(INF, INF), INF);
        assert_eq!(log_add(INF, NEG_INF), INF);
    }

    #[test]
    fn nan_propagates() {
        assert!(log_add(f64::NAN, 1.0).is_nan());
        assert!(log_add(1.0, f64::NAN).is_nan());
        assert!(log_add(f64::NAN, NEG_INF).is_nan());
        assert!(log_add(NEG_INF, f64::NAN).is_nan());
    }
}
