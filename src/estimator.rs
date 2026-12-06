/// A Krichevsky–Trofimov (KT) probability estimator.
///
/// The KT estimator learns the probability of binary outcomes
/// by counting how many zeros and ones it has observed.
///
/// Unlike a simple frequency estimator, it applies a smoothing
/// factor of 0.5 to both outcomes.
///
/// This means that even if we have only observed ones, the
/// probability of observing a zero never becomes exactly zero.
///
/// A KT estimator does not understand the ordering of bits.
/// It only understands their frequencies.
///
/// CTW addresses this limitation by maintaining multiple KT
/// estimators, each associated with a different context.
#[derive(Debug, Default, Clone)]
pub(crate) struct KTEstimator {
    // Number of times a false bit has been observed.
    zeros: u64,
    // Number of times a true bit has been observed.
    ones: u64,
    // The logarithm of the probability assigned to the entire
    // sequence of observations made by this estimator.
    //
    // This is NOT the probability of the next bit.
    //
    // It represents how well the estimator explains all the
    // observations it has received so far.
    log_evidence: f64,
}

impl KTEstimator {
    /// Virtual observation count assigned to each possible outcome.
    /// The KT estimator uses a pseudo-count of 0.5 for both
    /// zeros and ones to avoid assigning zero probability
    /// to previously unseen outcomes.
    const PSEUDO_COUNT: f64 = 0.5;
    /// Combined pseudo-count across both possible binary outcomes.
    /// Each outcome contributes 0.5, resulting in a total of 1.0.
    const TOTAL_PSEUDO_COUNT: f64 = 2.0 * Self::PSEUDO_COUNT;

    /// Estimates the probability of observing the given bit
    /// based on all previous observations.
    ///
    /// The KT probability formula is:
    ///
    /// ```text
    /// P(bit) = (count(bit) + 0.5) / (total + 1)
    /// ```
    ///
    /// The additional 0.5 can be thought of as a virtual
    /// half-observation of each possible outcome.
    ///
    /// Before observing any data:
    ///
    /// ```text
    /// P(0) = (0 + 0.5) / (0 + 1) = 0.5
    /// P(1) = (0 + 0.5) / (0 + 1) = 0.5
    /// ```
    ///
    /// After observing a single one:
    ///
    /// ```text
    /// P(0) = 0.5 / 2 = 0.25
    /// P(1) = 1.5 / 2 = 0.75
    /// ```
    pub(crate) fn probability(&self, bit: bool) -> f64 {
        // Select the number of previous observations
        // corresponding to the requested bit.
        let count = if bit {
            self.ones
        } else {
            self.zeros
        };

        // Convert to floating point before performing division.
        // Adding after conversion also avoids integer overflow
        // when summing the two counters.
        let total = self.zeros as f64 + self.ones as f64;

        (count as f64 + Self::PSEUDO_COUNT) / (total + Self::TOTAL_PSEUDO_COUNT)
    }

    /// Records a new observation and updates the estimator.
    // The probability of a sequence can be expressed as
    /// the product of successive conditional probabilities:
    ///```text
    /// P(a, b, c) = P(a) * P(b | a) * P(c | a, b)
    ///```
    ///
    /// In logarithmic space, multiplication becomes addition:
    ///
    ///```text
    ///     ln(P(sequence + bit))
    ///       = ln(P(sequence)) + ln(P(bit | sequence))
    ///```
    pub(crate) fn observe(&mut self, bit: bool) {
        self.log_evidence += self.probability(bit).ln();
        // Now that the evidence has been updated, teach the
        // estimator about the new observation.
        if bit {
            self.ones += 1;
        } else {
            self.zeros += 1;
        }
    }

    pub(crate) fn log_evidence(&self) -> f64 {
        self.log_evidence
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Maximum acceptable absolute difference when comparing floating-point values.
    /// NOTE: We are doing this since floating-point arithmetic can introduce 
    /// small rounding errors, particularly when using logarithms and exponentiation.
    const EPSILON: f64 = 1e-10;

    fn assert_approx_eq(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() < EPSILON,
            "Expected {expected}, got {actual}"
        );
    }

    #[test]
    fn test_initial_state() {
        let estimator = KTEstimator::default();

        assert_eq!(estimator.zeros, 0);
        assert_eq!(estimator.ones, 0);

        // An empty sequence has a probability of 1.
        assert_eq!(estimator.log_evidence(), 0.0);
    }

    #[test]
    fn test_initial_probabilities() {
        let estimator = KTEstimator::default();

        // Without any observations, neither outcome is
        // considered more likely than the other.
        assert_approx_eq(estimator.probability(false), 0.5);
        assert_approx_eq(estimator.probability(true), 0.5);
    }

    #[test]
    fn test_observe_one() {
        let mut estimator = KTEstimator::default();

        estimator.observe(true);

        assert_eq!(estimator.ones, 1);
        assert_eq!(estimator.zeros, 0);

        // P(1) = (1 + 0.5) / (1 + 1) = 0.75
        // P(0) = (0 + 0.5) / (1 + 1) = 0.25
        assert_approx_eq(estimator.probability(true), 0.75);
        assert_approx_eq(estimator.probability(false), 0.25);
    }

    #[test]
    fn test_observe_zero() {
        let mut estimator = KTEstimator::default();

        estimator.observe(false);

        assert_eq!(estimator.zeros, 1);
        assert_eq!(estimator.ones, 0);

        assert_approx_eq(estimator.probability(false), 0.75);
        assert_approx_eq(estimator.probability(true), 0.25);
    }

    #[test]
    fn test_balanced_observations() {
        let mut estimator = KTEstimator::default();

        for bit in [true, false, true, false] {
            estimator.observe(bit);
        }

        // Both outcomes have been observed equally often.
        // Their predicted probabilities should be identical.
        assert_approx_eq(estimator.probability(true), 0.5);
        assert_approx_eq(estimator.probability(false), 0.5);
    }

    #[test]
    fn test_unbalanced_observations() {
        let mut estimator = KTEstimator::default();

        for bit in [true, true, true, false] {
            estimator.observe(bit);
        }

        // Three ones and one zero:
        //
        // P(1) = (3 + 0.5) / (4 + 1) = 0.7
        // P(0) = (1 + 0.5) / (4 + 1) = 0.3
        assert_approx_eq(estimator.probability(true), 0.7);
        assert_approx_eq(estimator.probability(false), 0.3);
    }

    #[test]
    fn test_probabilities_sum_to_one() {
        let mut estimator = KTEstimator::default();

        // A valid binary probability distribution must always
        // satisfy P(0) + P(1) = 1, regardless of its history.
        for bit in [true, true, false, true, false, false] {
            estimator.observe(bit);

            let total = estimator.probability(false)
                + estimator.probability(true);

            assert_approx_eq(total, 1.0);
        }
    }

    #[test]
    fn test_smoothing_prevents_zero_probability() {
        let mut estimator = KTEstimator::default();

        // Observe only ones. A frequency-based estimator
        // without smoothing would assign P(0) = 0.
        for _ in 0..1000 {
            estimator.observe(true);
        }

        // KT smoothing ensures that an unseen outcome
        // remains possible.
        assert!(estimator.probability(false) > 0.0);
        assert!(estimator.probability(true) < 1.0);

        assert_approx_eq(
            estimator.probability(false),
            0.5 / 1001.0,
        );
    }

    #[test]
    fn test_first_observation_evidence() {
        let mut estimator = KTEstimator::default();

        estimator.observe(true);

        // Before the first observation, its probability
        // was 0.5.
        //
        // This verifies that evidence is calculated before
        // updating the observation counts.
        assert_approx_eq(
            estimator.log_evidence(),
            0.5_f64.ln(),
        );
    }

    #[test]
    fn test_accumulated_evidence() {
        let mut estimator = KTEstimator::default();

        estimator.observe(true);
        estimator.observe(true);
        estimator.observe(false);

        // The probability assigned to each observation:
        //
        // First one:  0.5
        // Second one: 0.75
        // First zero: 0.5 / 3
        //
        // P(1, 1, 0) = 0.5 * 0.75 * (0.5 / 3)
        //            = 0.0625
        let expected = 0.0625_f64;

        assert_approx_eq(
            estimator.log_evidence(),
            expected.ln(),
        );

        // Converting the accumulated log-evidence back into
        // probability space should produce the same result.
        assert_approx_eq(
            estimator.log_evidence().exp(),
            expected,
        );
    }

    #[test]
    fn test_evidence_decreases_with_observations() {
        let mut estimator = KTEstimator::default();

        for bit in [true, false, true, true, false] {
            let previous = estimator.log_evidence();

            estimator.observe(bit);

            // Every conditional probability is below 1.
            // Its logarithm is therefore negative, causing
            // accumulated log-evidence to decrease.
            assert!(estimator.log_evidence() < previous);
        }
    }

    #[test]
    fn test_order_independence() {
        let mut first = KTEstimator::default();
        let mut second = KTEstimator::default();

        // Both sequences contain three ones and two zeros,
        // but in different orders.
        for bit in [true, true, true, false, false] {
            first.observe(bit);
        }

        for bit in [false, true, false, true, true] {
            second.observe(bit);
        }

        // The KT estimator only considers frequencies,
        // not the ordering of observations.
        assert_approx_eq(
            first.probability(true),
            second.probability(true),
        );

        assert_approx_eq(
            first.probability(false),
            second.probability(false),
        );

        // KT sequence evidence is also order-independent.
        // This property is known as exchangeability.
        assert_approx_eq(
            first.log_evidence(),
            second.log_evidence(),
        );
    }

    #[test]
    fn test_log_evidence_remains_finite() {
        let mut estimator = KTEstimator::default();

        // A sufficiently long sequence would underflow if
        // its probabilities were multiplied directly.
        for i in 0..10_000 {
            estimator.observe(i % 2 == 0);
        }

        // Accumulating evidence in logarithmic space
        // prevents this numerical underflow.
        assert!(estimator.log_evidence().is_finite());
        assert!(estimator.log_evidence() < 0.0);

        // Converting back to probability space demonstrates
        // why storing the raw probability would be problematic.
        assert_eq!(estimator.log_evidence().exp(), 0.0);
    }
}