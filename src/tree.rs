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
}