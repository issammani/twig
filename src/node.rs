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
}