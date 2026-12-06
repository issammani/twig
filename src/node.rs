use crate::estimator::KTEstimator;
use crate::math::log_add;
use std::f64::consts::LN_2;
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

    /// Updates the weighted evidence of a leaf node.
    ///
    /// A leaf represents a context of maximum depth. Since it
    /// cannot split its observations into longer contexts,
    /// its weighted evidence is identical to its local KT evidence.
    /// No mixture weight is applied at a leaf.
    pub(crate) fn update_leaf_weight(&mut self) {
        self.log_weight = self.local_evidence();
    }

    /// Updates the weighted evidence of an internal node.
    ///
    /// CTW combines two competing models with equal prior weights:
    /// the local KT estimator and the model formed by both children.
    ///
    /// ```text
    /// Pw = 0.5 * Pkt + 0.5 * Pleft * Pright
    /// ```
    ///
    /// The children explain complementary subsets of the observations
    /// received by this node, so their probabilities are multiplied.
    pub(crate) fn update_weight(&mut self, left: f64, right: f64) {
        let local = self.local_evidence();
        let children = left + right;
        self.log_weight = log_add(local, children) - LN_2;
    }

    /// Calculates the local log-evidence after a hypothetical observation.
    ///
    /// The probability of an extended sequence is the probability of
    /// the existing sequence multiplied by the probability of the next bit.
    /// In logarithmic space this becomes an addition:
    ///
    /// ```text
    /// log P(sequence + bit) = log P(sequence) + log P(bit | sequence)
    /// ```
    pub(crate) fn projected_local_evidence(&self, bit: bool) -> f64 {
        self.local_evidence() + self.probability(bit).ln()
    }

    /// Calculates hypothetical weighted evidence for an internal node.
    ///
    /// The caller supplies the hypothetical evidence of the child on
    /// the observation path and the unchanged evidence of its sibling.
    pub(crate) fn projected_weight(&self, bit: bool, left: f64, right: f64) -> f64 {
        let local = self.projected_local_evidence(bit);
        log_add(local, left + right) - LN_2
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

    #[test]
    fn test_update_leaf_weight() {
        let mut node = Node::default();
        for bit in [true, false, true] {
            node.observe(bit);
        }
        node.update_leaf_weight();
        // At maximum depth, weighted evidence equals local evidence.
        assert_eq!(node.weighted_evidence(), node.local_evidence());
    }

    #[test]
    fn test_update_empty_node_weight() {
        let mut node = Node::default();
        // Pw = 0.5 * 1 + 0.5 * 1 * 1 = 1.
        node.update_weight(0.0, 0.0);
        assert!((node.weighted_evidence()).abs() < 1e-10);
    }

    #[test]
    fn test_update_internal_node_weight() {
        let mut node = Node::default();
        node.observe(true);
        node.observe(false);

        // The local estimator assigns 0.5 * 0.25 = 0.125
        // to the sequence. Each child has observed one bit.
        // Pw = 0.5 * 0.125 + 0.5 * 0.5 * 0.5 = 0.1875.
        node.update_weight(0.5_f64.ln(), 0.5_f64.ln());
        assert!((node.weighted_evidence() - 0.1875_f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn test_weighting_preserves_local_estimator() {
        let mut node = Node::default();
        node.observe(true);
        let local_before = node.local_evidence();
        let probability_before = node.probability(true);

        node.update_weight(0.5_f64.ln(), 0.0);

        // Weighting changes only the cached subtree evidence.
        assert_eq!(node.local_evidence(), local_before);
        assert_eq!(node.probability(true), probability_before);
    }

    #[test]
    fn test_projected_local_evidence_matches_observation() {
        let mut node = Node::default();
        node.observe(true);
        let before = node.local_evidence();
        let projected = node.projected_local_evidence(false);
        assert_eq!(node.local_evidence(), before);
        node.observe(false);
        assert!((projected - node.local_evidence()).abs() < 1e-10);
    }

    #[test]
    fn test_projected_weight_matches_updated_weight() {
        let mut node = Node::default();
        node.observe(true);
        node.update_weight(0.5_f64.ln(), 0.0);
        let before = node.weighted_evidence();
        let left = 0.5_f64.ln();
        let right = 0.5_f64.ln();
        let projected = node.projected_weight(false, left, right);
        assert_eq!(node.weighted_evidence(), before);
        node.observe(false);
        node.update_weight(left, right);
        assert!((projected - node.weighted_evidence()).abs() < 1e-10);
    }

}
