/// Maintains a fixed-length history of recently observed bits.
///
/// The context is stored in reverse chronological order,
/// meaning that the most recently observed bit is always
/// at index zero.
///
/// For example, after observing the chronological sequence:
///
/// ```text
/// 0, 1, 1
/// ```
///
/// A context of depth three contains:
///
/// ```text
/// [true, true, false]
/// ```
///
/// This ordering matches the traversal expected by the
/// binary context tree.
#[derive(Debug, Clone)]
pub(crate) struct Context {
    // Fixed-length storage containing the historical bits.
    // A boxed slice is used because the maximum context
    // depth is determined during initialization and never
    // changes throughout the lifetime of the model.
    // NOTE(Issam): We can just use a vec there is no need to be smart here probably...
    bits: Box<[bool]>,
}

impl Context {
    /// Creates a new context with the specified depth.
    ///
    /// The history is initially filled with zeros.
    ///
    /// These zeros represent an assumed starting context,
    /// not actual observations. They are never directly
    /// recorded in the tree's KT estimators.
    pub(crate) fn new(depth: usize) -> Self {
        Self {
            bits: vec![false; depth].into_boxed_slice(),
        }
    }

    /// Records a new bit in the historical context.
    ///
    /// The new bit becomes the most recent observation,
    /// while the oldest bit is discarded.
    ///
    /// For example:
    ///
    /// ```text
    /// Previous context: [1, 0, 0]
    /// New observation:  1
    /// Updated context:  [1, 1, 0]
    /// ```
    pub(crate) fn push(&mut self, bit: bool) {
        if self.bits.is_empty() {
            return;
        }

        // Shift the existing historical bits one position
        // toward the end of the slice.
        //
        // rotate_right moves the oldest bit to index zero,
        // where it will immediately be overwritten by the
        // new observation.
        self.bits.rotate_right(1);

        // The newest observation always occupies index zero.
        self.bits[0] = bit;
    }

    /// Returns the current historical context as a slice.
    ///
    /// The slice is ordered from the most recent observation
    /// to the oldest, matching the traversal order expected
    /// by the context tree.
    pub(crate) fn as_slice(&self) -> &[bool] {
        &self.bits
    }

    /// Returns the maximum number of historical bits
    /// maintained by this context.
    pub(crate) fn depth(&self) -> usize {
        self.bits.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_initial_context() {
        let context = Context::new(4);

        // The context starts with a fixed history of zeros.
        assert_eq!(
            context.as_slice(),
            &[false, false, false, false]
        );
    }

    #[test]
    fn test_context_depth() {
        for depth in [0, 1, 2, 4, 8, 16] {
            let context = Context::new(depth);

            assert_eq!(context.depth(), depth);
            assert_eq!(context.as_slice().len(), depth);
        }
    }

    #[test]
    fn test_push_one() {
        let mut context = Context::new(3);

        context.push(true);

        // The newest observation occupies index zero.
        assert_eq!(
            context.as_slice(),
            &[true, false, false]
        );
    }

    #[test]
    fn test_push_multiple_observations() {
        let mut context = Context::new(3);

        context.push(true);
        context.push(false);
        context.push(true);

        // Historical observations are stored from the
        // most recent to the oldest.
        assert_eq!(
            context.as_slice(),
            &[true, false, true]
        );
    }

    #[test]
    fn test_context_reverse_chronological_order() {
        let mut context = Context::new(4);

        // Chronological sequence: 0, 1, 0, 1.
        for bit in [false, true, false, true] {
            context.push(bit);
        }

        // The context must contain the reverse ordering.
        assert_eq!(
            context.as_slice(),
            &[true, false, true, false]
        );
    }

    #[test]
    fn test_oldest_observation_is_discarded() {
        let mut context = Context::new(3);

        context.push(true);
        context.push(false);
        context.push(false);

        assert_eq!(
            context.as_slice(),
            &[false, false, true]
        );

        // The oldest observation is a one. Pushing another
        // zero should remove that one from the history.
        context.push(false);

        assert_eq!(
            context.as_slice(),
            &[false, false, false]
        );
    }

    #[test]
    fn test_context_length_remains_constant() {
        let mut context = Context::new(8);

        for i in 0..1000 {
            context.push(i % 2 == 0);

            // The context must never grow beyond its
            // configured maximum depth.
            assert_eq!(context.as_slice().len(), 8);
        }
    }

    #[test]
    fn test_zero_depth_context() {
        let mut context = Context::new(0);

        context.push(true);
        context.push(false);

        // A depth-zero context ignores all observations.
        assert!(context.as_slice().is_empty());
        assert_eq!(context.depth(), 0);
    }

    #[test]
    fn test_single_bit_context() {
        let mut context = Context::new(1);

        context.push(true);
        assert_eq!(context.as_slice(), &[true]);

        context.push(false);
        assert_eq!(context.as_slice(), &[false]);
    }

    #[test]
    fn test_push_preserves_storage() {
        let mut context = Context::new(8);

        // Capture the address of the backing allocation.
        let original_ptr = context.as_slice().as_ptr();

        for i in 0..1000 {
            context.push(i % 2 == 0);
        }

        // Recording observations should preserve the
        // original backing allocation.
        assert_eq!(
            context.as_slice().as_ptr(),
            original_ptr
        );
    }

    #[test]
    fn test_cloned_context_is_independent() {
        let mut original = Context::new(3);

        original.push(true);

        let mut cloned = original.clone();

        cloned.push(false);

        // Cloning creates an independent copy of the
        // historical state.
        assert_eq!(
            original.as_slice(),
            &[true, false, false]
        );

        assert_eq!(
            cloned.as_slice(),
            &[false, true, false]
        );
    }
}