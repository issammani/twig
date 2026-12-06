use crate::estimator::KTEstimator;
/// Represents a single node in a binary context tree.
///
/// Each node maintains an independent KT estimator that
/// learns the distribution of bits observed within the
/// historical context represented by that node.
#[derive(Debug, Default, Clone)]
pub(crate) struct Node {
    // The local probability estimator for this context.
    //
    // This estimator considers only observations received
    // by this node, without incorporating information from
    // more specialized contexts further down the tree.
    kt: KTEstimator,
    // The weighted log-evidence of the entire subtree
    // rooted at this node.
    //
    // Unlike the local KT evidence, this value will combine
    // the local estimator with the evidence of its children.
    //
    // Initially 0.0, since an empty sequence has a
    // probability of 1 and ln(1) = 0.
    log_weight: f64,
}

impl Node {
    /// Returns the evidence produced by the local KT estimator.
    pub(crate) fn local_evidence(&self) -> f64 {
        self.kt.log_evidence()
    }

    /// Returns the weighted evidence of the entire subtree.
    pub(crate) fn weighted_evidence(&self) -> f64 {
        self.log_weight
    }

    /// Records a new observation in the local KT estimator.
    ///
    /// The node does not need to know its historical context
    /// or position in the tree. The tree is responsible for
    /// determining which nodes receive each observation.
    pub(crate) fn observe(&mut self, bit: bool) {
        self.kt.observe(bit);
    }

    /// Returns the probability of observing the given bit
    /// according to this node's local KT estimator.
    pub(crate) fn probability(&self, bit: bool) -> f64 {
        self.kt.probability(bit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_initial_local_evidence() {
        let node = Node::default();

        // No observations have been made, so the local
        // evidence should represent an empty sequence.
        assert_eq!(node.local_evidence(), 0.0);
    }

    #[test]
    fn test_initial_weighted_evidence() {
        let node = Node::default();

        // An unvisited subtree has an evidence of 1,
        // which corresponds to 0 in logarithmic space.
        assert_eq!(node.weighted_evidence(), 0.0);
    }

    #[test]
    fn test_initial_probabilities() {
        let node = Node::default();

        // Every node begins with an unbiased KT estimator.
        assert_eq!(node.kt.probability(false), 0.5);
        assert_eq!(node.kt.probability(true), 0.5);
    }

    #[test]
    fn test_observe_one() {
        let mut node = Node::default();

        node.observe(true);

        // The observation should be forwarded to the local
        // estimator, making a one more likely than a zero.
        assert_eq!(node.probability(true), 0.75);
        assert_eq!(node.probability(false), 0.25);
    }

    #[test]
    fn test_observe_zero() {
        let mut node = Node::default();

        node.observe(false);

        // Observing a zero should produce the opposite
        // probability distribution.
        assert_eq!(node.probability(false), 0.75);
        assert_eq!(node.probability(true), 0.25);
    }

    #[test]
    fn test_observe_updates_local_evidence() {
        let mut node = Node::default();

        node.observe(true);

        // Before the first observation, the estimator
        // assigns a probability of 0.5 to either outcome.
        let expected = 0.5_f64.ln();

        assert!((node.local_evidence() - expected).abs() < 1e-10);
    }

    #[test]
    fn test_observe_does_not_update_weighted_evidence() {
        let mut node = Node::default();

        node.observe(true);

        // Observing a bit only updates the local estimator.
        //
        // Weighted evidence requires information about
        // the node's children and will be calculated
        // separately by the tree.
        assert_eq!(node.weighted_evidence(), 0.0);
    }
}