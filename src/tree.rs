use crate::node::Node;

/// A complete binary context tree stored in contiguous memory.
///
/// Instead of allocating each node individually and connecting
/// them through pointers, all nodes are stored in a single
/// heap-allocated slice.
///
/// Nodes are arranged in breadth-first order:
///
/// ```text
///             0
///           /   \
///          1     2
///         / \   / \
///        3   4 5   6
///
/// Storage: [0, 1, 2, 3, 4, 5, 6]
/// ```
///
/// Because the tree is complete, the relationships between
/// nodes can be derived directly from their positions.
///
/// This eliminates the need to store child pointers, parent
/// pointers, or explicit child indices within each node.
///
/// The trade-off is that all possible contexts are allocated
/// upfront, even if some of them are never observed.
#[derive(Debug, Clone)]
pub(crate) struct Tree {
    // Fixed-size contiguous storage containing every node.
    //
    // A boxed slice is used instead of a Vec because the
    // number of nodes is determined during initialization
    // and never changes throughout the tree's lifetime.
    // NOTE(Issam); I might consider later using an arena instead of this.
    // Index 0 always represents the root.
    nodes: Box<[Node]>,
    // Maximum number of historical bits that the tree
    // can consider when predicting the next bit.
    //
    // A depth of zero produces a tree containing only
    // the root, effectively reducing the model to a
    // single KT estimator.
    depth: usize,
}

impl Tree {
    /// Creates a complete binary tree of the specified depth.
    ///
    /// Each additional level contains twice as many nodes
    /// as the previous level.
    ///
    /// ```text
    /// Depth 0: 1 node
    /// Depth 1: 1 + 2 = 3 nodes
    /// Depth 2: 1 + 2 + 4 = 7 nodes
    /// Depth 3: 1 + 2 + 4 + 8 = 15 nodes
    /// ```
    ///
    /// The total number of nodes is therefore the sum of
    /// a geometric series:
    ///
    /// ```text
    /// node_count = 2^(depth + 1) - 1
    /// ```
    pub(crate) fn new(depth: usize) -> Self {
        // Ensure that the exponent fits within the number
        // of bits available in a usize.
        assert!(
            depth < usize::BITS as usize - 1,
            "Tree depth is too large"
        );

        // A left bit shift of 1 by n positions is equivalent
        // to computing 2 raised to the power of n. 
        // NOTE(Issam): maybe the compiler is smart enough and already optimizes 2^n.
        let count = (1usize << (depth + 1)) - 1;

        Self {
            // Initialize every node with an empty KT estimator
            // and zero log-weight.
            //
            // Convert the vector into a boxed slice because
            // we do not need the ability to resize our storage.
            nodes: vec![Node::default(); count].into_boxed_slice(),
            depth,
        }
    }

    /// Calculates the index of a node's child.
    ///
    /// The position of a child can be derived directly from
    /// its parent's position because the tree is stored in
    /// breadth-first order.
    ///
    /// ```text
    /// Left child  = 2 * index + 1
    /// Right child = 2 * index + 2
    /// ```
    fn child(index: usize, bit: bool) -> usize {
        2 * index + 1 + bit as usize
    }

    /// Calculates the index of a node's parent.
    ///
    /// This reverses the arithmetic used to calculate child
    /// indices.
    ///
    /// For example:
    ///
    /// ```text
    /// Parent of 3: (3 - 1) / 2 = 1
    /// Parent of 4: (4 - 1) / 2 = 1
    /// ```
    ///
    /// The root has no parent, so we return None for index 0.
    fn parent(index: usize) -> Option<usize> {
        if index == 0 {
            None
        } else {
            Some((index - 1) / 2)
        }
    }

    /// Returns the weighted log-evidence of the entire tree.
    ///
    /// The root represents the empty context and therefore
    /// incorporates every observation received by the tree.
    pub(crate) fn evidence(&self) -> f64 {
        self.nodes[0].weighted_evidence()
    }

    /// Records a binary observation along a historical
    /// context path.
    ///
    /// The context must contain historical bits ordered
    /// from the most recent to the oldest.
    ///
    /// For example, given the chronological sequence:
    ///
    /// ```text
    /// 0, 1, 1, 0
    /// ```
    ///
    /// When observing the final zero with a context depth
    /// of three, the arguments would be:
    ///
    /// ```text
    /// context = [true, true, false]
    /// bit     = false
    /// ```
    pub(crate) fn observe(&mut self, context: &[bool], bit: bool) {
        // Every observation must use the same context depth.
        // This ensures that internal nodes consistently
        // distribute their observations between their children.
        assert_eq!(
            context.len(),
            self.depth,
            "Context length must match tree depth"
        );

        // Index zero always represents the root node.
        let mut index = 0;

        // Record the target bit at the root before descending
        // into more specialized historical contexts.
        self.nodes[index].observe(bit);

        // Consume one historical context bit at a time.
        // Each context bit determines whether we follow
        // the left branch (false) or the right branch (true).
        for &context_bit in context {
            // Calculate the next node's index using the implicit binary tree layout.
            index = Self::child(index, context_bit);

            // Update the estimator associated with this context.
            self.nodes[index].observe(bit);
        }

        // All local estimators along the context path have now
        // been updated. The index points to the selected leaf.
        // Propagate the new weighted evidence back to the root.
        self.update_weights(index);
    }

    /// Recalculates weighted evidence along a leaf-to-root path.
    ///
    /// A parent's weighted evidence depends on its children's
    /// weighted evidence. We must therefore update the deepest
    /// node first and work our way back toward the root.
    ///
    /// ```text
    /// Observation path: 0 -> 2 -> 5
    /// Weight update:    5 -> 2 -> 0
    /// ```
    ///
    /// The implicit tree layout lets us calculate parent indices
    /// directly, without recursion, parent pointers, or a stack.
    /// Time complexity: O(D + 1). Auxiliary space: O(1).
    fn update_weights(&mut self, mut index: usize) {
        // The initial index is a leaf, so there is no more
        // historical context to consider. Its weighted evidence
        // is simply the evidence of its local KT estimator.
        self.nodes[index].update_leaf_weight();

        // Walk upward until parent() returns None at the root.
        // For a depth-zero tree, the loop never runs because
        // the root is itself the leaf.
        while let Some(parent) = Self::parent(index) {
            let left = Self::child(parent, false);
            let right = Self::child(parent, true);

            // One child has just been updated along the selected
            // path. The sibling retains its previous evidence,
            // since it did not receive the current observation.
            let left_evidence = self.nodes[left].weighted_evidence();
            let right_evidence = self.nodes[right].weighted_evidence();

            // Combine the local KT evidence with the weighted
            // evidence of both children using the CTW formula.
            self.nodes[parent].update_weight(left_evidence, right_evidence);

            // The parent's evidence is now current and can be
            // used to update the next ancestor.
            index = parent;
        }
    }

    /// Calculates the root's weighted log-evidence if the target bit
    /// were observed with the supplied historical context.
    ///
    /// Unlike observe(), this method never changes the tree. We first
    /// locate the selected leaf, then propagate a hypothetical evidence
    /// value toward the root using the existing parent index formula.
    pub(crate) fn projected(&self, context: &[bool], bit: bool) -> f64 {
        assert_eq!(
            context.len(),
            self.depth,
            "Context length must match tree depth"
        );

        // Locate the leaf associated with the complete context.
        // Unlike observe(), we do not update any estimators on the way down.
        let mut index = 0;
        for &context_bit in context {
            index = Self::child(index, context_bit);
        }

        // A leaf's weighted evidence equals its local KT evidence.
        // Start with the hypothetical evidence after observing the bit.
        let mut projected = self.nodes[index].projected_local_evidence(bit);

        // Carry the hypothetical evidence upward without writing it
        // into the nodes. This is the read-only counterpart of update_weights().
        while let Some(parent) = Self::parent(index) {
            let left = Self::child(parent, false);
            let right = Self::child(parent, true);

            // Determine which child is outside the observation path.
            // Its evidence would not change if we observed the target bit.
            let sibling = if index == left { right } else { left };
            let sibling_evidence = self.nodes[sibling].weighted_evidence();

            // Replace the selected child's stored evidence with the
            // hypothetical value and project the parent's local evidence.
            projected = self.nodes[parent].projected_weight(
                bit,
                projected,
                sibling_evidence,
            );
            index = parent;
        }

        // Once we reach the root, this value represents the evidence
        // of the entire tree after the hypothetical observation.
        projected
    }

    /// Predicts the probability of a target bit given its context.
    ///
    /// Conditional probability is the ratio of the extended sequence's
    /// evidence to the current sequence's evidence:
    ///
    /// ```text
    /// P(bit | sequence, context) = Pw(sequence + bit) / Pw(sequence)
    /// ```
    pub(crate) fn predict(&self, context: &[bool], bit: bool) -> f64 {
        (self.projected(context, bit) - self.evidence()).exp()
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_depth_tree() {
        let tree = Tree::new(0);

        // A tree with no historical context contains
        // only the root node.
        assert_eq!(tree.nodes.len(), 1);
        assert_eq!(tree.depth, 0);
    }

    #[test]
    fn test_tree_node_count() {
        let cases = [
            (0, 1),
            (1, 3),
            (2, 7),
            (3, 15),
            (4, 31),
            (8, 511),
            (10, 2047),
        ];

        for (depth, expected) in cases {
            let tree = Tree::new(depth);

            assert_eq!(tree.nodes.len(), expected);
        }
    }

    #[test]
    fn test_initial_evidence() {
        let tree = Tree::new(4);

        assert_eq!(tree.evidence(), 0.0);
    }

    #[test]
    fn test_all_nodes_start_empty() {
        let tree = Tree::new(4);

        // Every allocated node should start with an empty
        // estimator and empty weighted evidence.
        for node in tree.nodes.iter() {
            assert_eq!(node.local_evidence(), 0.0);
            assert_eq!(node.weighted_evidence(), 0.0);
        }
    }

    #[test]
    fn test_child_indices() {
        assert_eq!(Tree::child(0, false), 1);
        assert_eq!(Tree::child(0, true), 2);

        assert_eq!(Tree::child(1, false), 3);
        assert_eq!(Tree::child(1, true), 4);

        assert_eq!(Tree::child(2, false), 5);
        assert_eq!(Tree::child(2, true), 6);
    }

    #[test]
    fn test_parent_indices() {
        assert_eq!(Tree::parent(0), None);

        assert_eq!(Tree::parent(1), Some(0));
        assert_eq!(Tree::parent(2), Some(0));

        assert_eq!(Tree::parent(3), Some(1));
        assert_eq!(Tree::parent(4), Some(1));

        assert_eq!(Tree::parent(5), Some(2));
        assert_eq!(Tree::parent(6), Some(2));
    }

    #[test]
    fn test_parent_child_relationship() {
        // Navigating to either child and then back to its
        // parent should always recover the original index.
        for index in 0..100 {
            let left = Tree::child(index, false);
            let right = Tree::child(index, true);

            assert_eq!(Tree::parent(left), Some(index));
            assert_eq!(Tree::parent(right), Some(index));
        }
    }

    #[test]
    fn test_context_path() {
        let tree = Tree::new(3);
        let context = [true, false, true];

        let mut index = 0;

        for bit in context {
            index = Tree::child(index, bit);
        }

        // The context should produce the following path:
        // 0 -> 2 -> 5 -> 12
        assert_eq!(index, 12);
        assert!(index < tree.nodes.len());
    }

    #[test]
    #[should_panic(expected = "Tree depth is too large")]
    fn test_invalid_depth() {
        Tree::new(usize::BITS as usize);
    }

    #[test]
    fn test_observe_updates_root() {
        let mut tree = Tree::new(2);

        tree.observe(&[true, false], true);

        // The root receives every observation regardless
        // of the historical context.
        assert_eq!(tree.nodes[0].probability(true), 0.75);
        assert_eq!(tree.nodes[0].probability(false), 0.25);
    }

    #[test]
    fn test_observe_updates_context_path() {
        let mut tree = Tree::new(3);

        tree.observe(&[true, false, true], false);

        // The historical context determines the following
        // root-to-leaf path:
        //
        // 0 -> 2 -> 5 -> 12
        //
        // Every estimator along this path should have
        // received exactly one observation of a zero.
        for index in [0, 2, 5, 12] {
            assert_eq!(tree.nodes[index].probability(false), 0.75);
            assert_eq!(tree.nodes[index].probability(true), 0.25);
        }
    }

    #[test]
    fn test_observe_does_not_update_unrelated_nodes() {
        let mut tree = Tree::new(3);

        tree.observe(&[true, false, true], false);

        let visited = [0, 2, 5, 12];

        // Nodes outside the selected context path should
        // remain completely unaffected by the observation.
        for (index, node) in tree.nodes.iter().enumerate() {
            if !visited.contains(&index) {
                assert_eq!(node.probability(false), 0.5);
                assert_eq!(node.probability(true), 0.5);
                assert_eq!(node.local_evidence(), 0.0);
            }
        }
    }

    #[test]
    fn test_observe_different_contexts() {
        let mut tree = Tree::new(1);

        // Observe a one following the historical context zero.
        tree.observe(&[false], true);

        // Observe a zero following the historical context one.
        tree.observe(&[true], false);

        // The root has received both observations.
        // Since it has observed one zero and one one,
        // neither outcome is considered more likely.
        assert_eq!(tree.nodes[0].probability(true), 0.5);
        assert_eq!(tree.nodes[0].probability(false), 0.5);

        // The left child represents context zero and has
        // only observed a one.
        assert_eq!(tree.nodes[1].probability(true), 0.75);
        assert_eq!(tree.nodes[1].probability(false), 0.25);

        // The right child represents context one and has
        // only observed a zero.
        assert_eq!(tree.nodes[2].probability(false), 0.75);
        assert_eq!(tree.nodes[2].probability(true), 0.25);
    }

    #[test]
    fn test_repeated_context_observations() {
        let mut tree = Tree::new(2);

        // Repeatedly observe a one using the same context.
        for _ in 0..10 {
            tree.observe(&[true, false], true);
        }

        // Every estimator along the selected path should
        // have accumulated ten observations of a one.
        //
        // According to the KT probability formula:
        //
        // P(1) = (10 + 0.5) / (10 + 1)
        let expected = 10.5 / 11.0;

        for index in [0, 2, 5] {
            let probability = tree.nodes[index].probability(true);

            assert!((probability - expected).abs() < 1e-10);
        }
    }

    #[test]
    fn test_observe_shared_context_prefix() {
        let mut tree = Tree::new(2);

        // These observations share the most recent context
        // bit but differ in their older historical bit.
        //
        // First path:  0 -> 2 -> 5
        // Second path: 0 -> 2 -> 6
        tree.observe(&[true, false], true);
        tree.observe(&[true, true], false);

        // The root and shared intermediate node have
        // received both observations.
        assert_eq!(tree.nodes[0].probability(true), 0.5);
        assert_eq!(tree.nodes[2].probability(true), 0.5);

        // The leaf nodes have received different observations
        // because their full historical contexts differ.
        assert_eq!(tree.nodes[5].probability(true), 0.75);
        assert_eq!(tree.nodes[6].probability(false), 0.75);
    }

    #[test]
    fn test_observe_zero_depth() {
        let mut tree = Tree::new(0);

        // A depth-zero tree contains only the root.
        //
        // Observing a bit with an empty context should
        // behave exactly like a standalone KT estimator.
        tree.observe(&[], true);

        assert_eq!(tree.nodes[0].probability(true), 0.75);
        assert_eq!(tree.nodes[0].probability(false), 0.25);
    }

    #[test]
    fn test_observe_updates_local_evidence() {
        let mut tree = Tree::new(2);

        tree.observe(&[true, false], true);

        // All visited estimators assigned a probability
        // of 0.5 to the first observation.
        let expected = 0.5_f64.ln();

        for index in [0, 2, 5] {
            let evidence = tree.nodes[index].local_evidence();

            assert!((evidence - expected).abs() < 1e-10);
        }
    }

    #[test]
    fn test_observe_updates_weighted_evidence() {
        let mut tree = Tree::new(2);

        tree.observe(&[true, false], true);

        // Every visited estimator assigns probability 0.5 to
        // its first observation. Both competing models agree.
        let expected = 0.5_f64.ln();
        let visited = [0, 2, 5];

        for (index, node) in tree.nodes.iter().enumerate() {
            if visited.contains(&index) {
                assert!((node.weighted_evidence() - expected).abs() < 1e-10);
            } else {
                // Unvisited subtrees retain evidence of 1 (ln(1) = 0).
                assert_eq!(node.weighted_evidence(), 0.0);
            }
        }
    }

    #[test]
    #[should_panic(expected = "Context length must match tree depth")]
    fn test_observe_context_too_short() {
        let mut tree = Tree::new(3);

        // The supplied context does not reach a leaf.
        tree.observe(&[true, false], true);
    }

    #[test]
    #[should_panic(expected = "Context length must match tree depth")]
    fn test_observe_context_too_long() {
        let mut tree = Tree::new(1);

        // The supplied context would attempt to descend
        // beyond the maximum depth of the tree.
        tree.observe(&[true, false], true);
    }

    #[test]
    fn test_zero_depth_weighted_evidence() {
        let mut tree = Tree::new(0);
        for bit in [true, false, true, true] {
            tree.observe(&[], bit);
            // With no context, CTW reduces to a single KT estimator.
            assert_eq!(tree.evidence(), tree.nodes[0].local_evidence());
        }
    }

    #[test]
    fn test_weighted_evidence_with_different_contexts() {
        let mut tree = Tree::new(1);
        tree.observe(&[false], true);
        tree.observe(&[true], false);

        // Root KT evidence: 0.5 * 0.25 = 0.125.
        // Each child has evidence 0.5.
        // Pw = 0.5 * 0.125 + 0.5 * 0.5 * 0.5 = 0.1875.
        assert!((tree.evidence() - 0.1875_f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn test_weighted_evidence_with_same_context() {
        let mut tree = Tree::new(1);
        tree.observe(&[false], true);
        tree.observe(&[false], true);

        // Both the root and left child have evidence 0.375.
        // The unvisited right child has evidence 1.
        // Pw = 0.5 * 0.375 + 0.5 * 0.375 * 1 = 0.375.
        assert!((tree.evidence() - 0.375_f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn test_weighted_evidence_propagates_through_multiple_levels() {
        let mut tree = Tree::new(2);
        tree.observe(&[true, false], true);
        tree.observe(&[true, true], false);

        // Both leaves have observed one bit, giving evidence 0.5.
        for index in [5, 6] {
            assert!((tree.nodes[index].weighted_evidence() - 0.5_f64.ln()).abs() < 1e-10);
        }

        // Node 2 combines its local evidence of 0.125 with
        // the product of its children's evidence (0.25).
        // Pnode2 = 0.1875.
        assert!((tree.nodes[2].weighted_evidence() - 0.1875_f64.ln()).abs() < 1e-10);

        // The root combines local evidence of 0.125 with
        // the weighted evidence of node 2 and unvisited node 1.
        // Proot = 0.5 * 0.125 + 0.5 * 1 * 0.1875 = 0.15625.
        assert!((tree.evidence() - 0.15625_f64.ln()).abs() < 1e-10);
    }

    #[test]
    fn test_weighted_evidence_remains_finite() {
        let mut tree = Tree::new(4);
        for i in 0..10_000 {
            tree.observe(&[true, false, true, false], i % 2 == 0);
        }

        // Logarithmic evidence remains finite even when the
        // corresponding sequence probability would underflow.
        assert!(tree.evidence().is_finite());
        assert!(tree.evidence() < 0.0);
    }

    #[test]
    fn test_contextual_model_improves_evidence() {
        let mut tree = Tree::new(1);
        for _ in 0..100 {
            tree.observe(&[false], true);
            tree.observe(&[true], false);
        }

        // The root sees equal frequencies of both outcomes.
        // The children learn the alternating pattern, so CTW
        // should explain the sequence better than the root alone.
        assert!(tree.evidence() > tree.nodes[0].local_evidence());
    }

    #[test]
    fn test_initial_prediction() {
        for depth in 0..=4 {
            let tree = Tree::new(depth);
            let context = vec![false; depth];
            for bit in [false, true] {
                assert!((tree.predict(&context, bit) - 0.5).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_prediction_at_zero_depth() {
        let mut tree = Tree::new(0);
        tree.observe(&[], true);
        assert!((tree.predict(&[], true) - 0.75).abs() < 1e-10);
        assert!((tree.predict(&[], false) - 0.25).abs() < 1e-10);
    }

    #[test]
    fn test_projection_matches_actual_observation() {
        let mut tree = Tree::new(3);
        tree.observe(&[true, false, true], false);
        tree.observe(&[false, true, false], true);
        // Check every possible context, including previously unseen ones.
        for i in 0..8 {
            let context = [i & 4 != 0, i & 2 != 0, i & 1 != 0];
            for bit in [false, true] {
                let expected = tree.projected(&context, bit);
                let mut observed = tree.clone();
                observed.observe(&context, bit);
                assert!((expected - observed.evidence()).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_predictions_sum_to_one() {
        let mut tree = Tree::new(2);
        let contexts = [[false, false], [false, true], [true, false], [true, true]];
        for i in 0..100 {
            let context = &contexts[i % contexts.len()];
            let p0 = tree.predict(context, false);
            let p1 = tree.predict(context, true);
            assert!(p0 > 0.0 && p0 <= 1.0);
            assert!(p1 > 0.0 && p1 <= 1.0);
            assert!((p0 + p1 - 1.0).abs() < 1e-10);
            tree.observe(context, i % 3 == 0);
        }
    }

    #[test]
    fn test_prediction_preserves_all_nodes() {
        let mut tree = Tree::new(2);
        tree.observe(&[true, false], true);
        let before = tree.clone();
        for bit in [false, true] {
            tree.predict(&[true, false], bit);
            tree.predict(&[false, true], bit);
        }
        for (actual, expected) in tree.nodes.iter().zip(before.nodes.iter()) {
            assert_eq!(actual.local_evidence(), expected.local_evidence());
            assert_eq!(actual.weighted_evidence(), expected.weighted_evidence());
            assert_eq!(actual.probability(true), expected.probability(true));
            assert_eq!(actual.probability(false), expected.probability(false));
        }
    }

    #[test]
    fn test_prediction_learns_alternating_pattern() {
        let mut tree = Tree::new(1);
        for _ in 0..100 {
            tree.observe(&[false], true);
            tree.observe(&[true], false);
        }
        assert!(tree.predict(&[false], true) > 0.99);
        assert!(tree.predict(&[true], false) > 0.99);
    }

    #[test]
    #[should_panic(expected = "Context length must match tree depth")]
    fn test_predict_invalid_context() {
        let tree = Tree::new(2);
        tree.predict(&[true], false);
    }

}
