use crate::{context::Context, tree::Tree};

/// The maximum supported context depth.
///
/// The underlying tree allocates all possible contexts upfront.
/// Since the number of nodes grows exponentially with depth,
/// unrestricted depth values could result in excessively large
/// memory allocations.
///
/// At depth 20, a complete binary tree contains 2,097,151 nodes.
/// Assuming each node occupies 32 bytes, this requires
/// approximately 64 MiB of memory.
///
/// NOTE(Issam): This limit can be reconsidered if the tree representation
/// changes to a sparse or arena-based implementation.
pub const MAX_DEPTH: usize = 20;

/// An adaptive binary sequence prediction model based on
/// the Context Tree Weighting algorithm.
///
/// ContextTree combines two main components:
///
/// - A context tree containing the statistical estimators.
/// - A fixed-length history of the most recently observed bits.
///
/// The model automatically maintains its historical context
/// and updates the relevant estimators whenever a new bit
/// is observed.
#[derive(Debug, Clone)]
pub struct ContextTree {
    // Contains the KT estimators and weighted evidence
    // associated with every possible historical context.
    tree: Tree,
    // Maintains the most recently observed bits in reverse
    // chronological order.
    context: Context,
}

impl ContextTree {
    /// Creates a new Context Tree Weighting model.
    ///
    /// The depth determines the maximum number of historical
    /// bits that the model can consider when predicting
    /// the next observation.
    ///
    /// A larger depth allows the model to learn longer
    /// patterns but requires exponentially more memory.
    ///
    /// A depth of zero produces a model that behaves like
    /// a standalone KT estimator, without historical context.
    pub fn new(depth: usize) -> Self {
        // Reject excessively large trees before allocating
        // either the tree or its historical context.
        assert!(
            depth <= MAX_DEPTH,
            "Context depth exceeds the maximum supported depth"
        );

        Self {
            tree: Tree::new(depth),
            context: Context::new(depth),
        }
    }

    /// Records a new binary observation.
    ///
    /// The observation is used to update the statistical
    /// estimators along the current historical context path.
    ///
    /// Once the tree has been updated, the observed bit
    /// becomes part of the historical context used for
    /// subsequent observations and predictions.
    pub fn observe(&mut self, bit: bool) {
        // Update the tree using the context that preceded
        // the current observation.
        self.tree.observe(self.context.as_slice(), bit);

        // The observation now becomes part of the history
        // used when processing the next bit.
        self.context.push(bit);
    }

    /// Predicts the probability of observing the given bit next.
    ///
    /// The prediction incorporates both the overall distribution
    /// of observed bits and the distributions associated with
    /// more specialized historical contexts.
    ///
    /// CTW automatically balances these competing models
    /// according to how well they explain previous observations.
    ///
    /// The probability is calculated from the ratio between
    /// hypothetical and current weighted evidence:
    ///
    /// ```text
    /// P(bit | history) = Pw(history + bit) / Pw(history)
    /// ```
    pub fn predict(&self, bit: bool) -> f64 {
        // Use the current historical context to evaluate
        // the probability of the hypothetical observation.
        self.tree.predict(self.context.as_slice(), bit)
    }

    /// Returns the predicted probabilities of both possible
    /// binary outcomes.
    ///
    /// The first value represents the probability of false,
    /// while the second represents the probability of true.
    ///
    /// ```text
    /// (P(0), P(1))
    /// ```
    ///
    /// The probabilities sum to approximately one, subject
    /// to floating-point rounding errors.
    pub fn probabilities(&self) -> (f64, f64) {
        (self.predict(false), self.predict(true))
    }

    /// Returns the weighted log-evidence of all observations
    /// received by the model.
    ///
    /// Evidence represents the probability assigned to the
    /// complete observed sequence, rather than the probability
    /// of the next observation.
    ///
    /// Since this value is represented in logarithmic space:
    ///
    /// - Zero represents an empty sequence.
    /// - Negative values represent probabilities below one.
    /// - Higher values indicate greater evidence for the
    ///   same observed sequence.
    pub fn log_evidence(&self) -> f64 {
        self.tree.evidence()
    }

    /// Returns the maximum historical context depth
    /// supported by this model.
    pub fn depth(&self) -> usize {
        self.context.depth()
    }

    /// Resets the model to its initial, untrained state.
    ///
    /// All previously accumulated statistics and historical
    /// observations are discarded.
    ///
    /// The configured maximum context depth is preserved.
    pub fn reset(&mut self) {
        *self = Self::new(self.depth());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPSILON: f64 = 1e-10;

    #[test]
    fn test_new_model() {
        let model = ContextTree::new(4);

        assert_eq!(model.depth(), 4);
        assert_eq!(model.log_evidence(), 0.0);
    }

    #[test]
    fn test_initial_predictions() {
        let model = ContextTree::new(4);

        // An untrained model has no reason to prefer
        // either possible binary outcome.
        assert!((model.predict(false) - 0.5).abs() < EPSILON);
        assert!((model.predict(true) - 0.5).abs() < EPSILON);
    }

    #[test]
    fn test_observe_updates_context() {
        let mut model = ContextTree::new(3);

        model.observe(true);
        model.observe(false);
        model.observe(true);

        // The public API must automatically maintain
        // observations in reverse chronological order.
        assert_eq!(
            model.context.as_slice(),
            &[true, false, true]
        );
    }

    #[test]
    fn test_observe_uses_previous_context() {
        let mut model = ContextTree::new(2);

        // Calculate what the weighted evidence should
        // become using the current historical context.
        let prediction = model.predict(true);
        let previous = model.log_evidence();

        model.observe(true);

        // The actual evidence must match the evidence
        // implied by the prediction made before observing
        // the target bit.
        let expected = previous + prediction.ln();

        assert!(
            (model.log_evidence() - expected).abs() < EPSILON
        );

        // Now that the observation has been processed,
        // it should be part of the historical context.
        assert_eq!(
            model.context.as_slice(),
            &[true, false]
        );
    }

    #[test]
    fn test_observation_order_across_multiple_bits() {
        let mut model = ContextTree::new(2);

        // Use a manually managed tree as a reference
        // implementation for the public API.
        let mut tree = Tree::new(2);

        let observations = [
            ([false, false], true),
            ([true, false], true),
            ([true, true], false),
            ([false, true], true),
            ([true, false], false),
        ];

        for (context, bit) in observations {
            tree.observe(&context, bit);
            model.observe(bit);

            // Automatic history management should produce
            // exactly the same evidence as manually
            // supplying the correct historical context.
            assert!(
                (model.log_evidence() - tree.evidence())
                    .abs() < EPSILON
            );
        }
    }

    #[test]
    fn test_probabilities_sum_to_one() {
        let mut model = ContextTree::new(4);

        for i in 0..100 {
            model.observe(i % 2 == 0);

            let (p0, p1) = model.probabilities();

            assert!((p0 + p1 - 1.0).abs() < EPSILON);
        }
    }

    #[test]
    fn test_prediction_does_not_modify_model() {
        let mut model = ContextTree::new(4);

        for bit in [true, false, true, true, false] {
            model.observe(bit);
        }

        let evidence_before = model.log_evidence();
        let context_before = model.context.as_slice().to_vec();
        let probabilities_before = model.probabilities();

        // Repeated predictions should not affect the
        // model's accumulated statistics or history.
        for _ in 0..100 {
            model.predict(true);
            model.predict(false);
        }

        assert_eq!(model.log_evidence(), evidence_before);
        assert_eq!(
            model.context.as_slice(),
            context_before.as_slice()
        );
        assert_eq!(
            model.probabilities(),
            probabilities_before
        );
    }

    #[test]
    fn test_zero_depth_model() {
        let mut model = ContextTree::new(0);

        model.observe(true);

        // Without historical context, CTW should behave
        // exactly like a standalone KT estimator.
        assert!((model.predict(true) - 0.75).abs() < EPSILON);
        assert!((model.predict(false) - 0.25).abs() < EPSILON);
    }

    #[test]
    fn test_learns_alternating_sequence() {
        let mut model = ContextTree::new(2);

        for _ in 0..100 {
            model.observe(false);
            model.observe(true);
        }

        // The most recent observation was a one.
        // The model should expect a zero next.
        assert!(model.predict(false) > 0.95);

        model.observe(false);

        // After observing a zero, the model should
        // expect a one.
        assert!(model.predict(true) > 0.95);
    }

    #[test]
    fn test_learns_constant_sequence() {
        let mut model = ContextTree::new(4);

        for _ in 0..100 {
            model.observe(true);
        }

        // Repeatedly observing the same outcome should
        // make that outcome increasingly likely.
        assert!(model.predict(true) > 0.95);
        assert!(model.predict(false) < 0.05);
    }

    #[test]
    fn test_reset() {
        let mut model = ContextTree::new(4);

        for _ in 0..100 {
            model.observe(true);
        }

        model.reset();

        // Resetting should remove all learned information
        // while preserving the original context depth.
        assert_eq!(model.depth(), 4);
        assert_eq!(model.log_evidence(), 0.0);
        assert_eq!(
            model.context.as_slice(),
            &[false, false, false, false]
        );

        assert!((model.predict(true) - 0.5).abs() < EPSILON);
        assert!((model.predict(false) - 0.5).abs() < EPSILON);
    }

    #[test]
    fn test_cloned_models_are_independent() {
        let mut original = ContextTree::new(2);

        original.observe(true);

        let mut cloned = original.clone();
        let original_evidence = original.log_evidence();

        cloned.observe(false);

        // Cloning creates an independent model.
        // Training the clone must not affect the original.
        assert_eq!(original.log_evidence(), original_evidence);

        assert_ne!(
            original.context.as_slice(),
            cloned.context.as_slice()
        );
    }

    #[test]
    #[should_panic(
        expected = "Context depth exceeds the maximum supported depth"
    )]
    fn test_invalid_depth() {
        ContextTree::new(MAX_DEPTH + 1);
    }
}