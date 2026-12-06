use twig::{ContextTree, MAX_DEPTH};

/// Maximum acceptable absolute difference when comparing
/// floating-point probabilities.
const EPSILON: f64 = 1e-10;

/// Compares floating-point values within a numerical tolerance.
///
/// Exact equality is not always appropriate when comparing
/// probabilities calculated using logarithms and exponentiation.
fn assert_approx_eq(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < EPSILON,
        "Expected {expected}, got {actual}"
    );
}

/// Trains a model on a repeating binary pattern.
///
/// Keeping this helper independent of the model's internal
/// implementation ensures that training uses only its public API.
fn train(model: &mut ContextTree, pattern: &[bool], repetitions: usize) {
    for _ in 0..repetitions {
        for &bit in pattern {
            model.observe(bit);
        }
    }
}

#[test]
fn test_untrained_model() {
    // All supported context lengths should initially assign
    // equal probability to both possible binary outcomes.
    for depth in [0, 1, 2, 4, 8, 12] {
        let model = ContextTree::new(depth);

        assert_eq!(model.depth(), depth);
        assert_eq!(model.log_evidence(), 0.0);

        assert_approx_eq(model.predict(false), 0.5);
        assert_approx_eq(model.predict(true), 0.5);
    }
}

#[test]
fn test_learns_constant_zero_sequence() {
    let mut model = ContextTree::new(4);

    train(&mut model, &[false], 1000);

    // Repeatedly observing zeros should make another
    // zero overwhelmingly likely.
    assert!(model.predict(false) > 0.99);
    assert!(model.predict(true) < 0.01);
}

#[test]
fn test_learns_constant_one_sequence() {
    let mut model = ContextTree::new(4);

    train(&mut model, &[true], 1000);

    // Verify that learning works symmetrically for ones.
    assert!(model.predict(true) > 0.99);
    assert!(model.predict(false) < 0.01);
}

#[test]
fn test_learns_alternating_sequence() {
    let mut model = ContextTree::new(1);

    // A depth-one model should be sufficient to learn
    // a sequence whose next bit depends only on the
    // immediately preceding bit.
    train(&mut model, &[false, true], 500);

    for _ in 0..20 {
        // The previous observation was a one.
        assert!(model.predict(false) > 0.99);

        model.observe(false);

        // The previous observation was a zero.
        assert!(model.predict(true) > 0.99);

        model.observe(true);
    }
}

#[test]
fn test_learns_two_bit_context_pattern() {
    let mut model = ContextTree::new(2);

    // Repeating pattern: 00110011...
    //
    // The immediately preceding bit is insufficient
    // to determine the next bit.
    //
    // However, the two preceding bits fully determine it:
    //
    // Context 00 -> 1
    // Context 01 -> 1
    // Context 11 -> 0
    // Context 10 -> 0
    //
    // Contexts above are written in chronological order.
    train(&mut model, &[false, false, true, true], 500);

    // Validate every position in the repeating pattern.
    for _ in 0..10 {
        for bit in [false, false, true, true] {
            let probability = model.predict(bit);

            assert!(
                probability > 0.99,
                "Expected bit {bit}, probability was {probability}"
            );

            model.observe(bit);
        }
    }
}

#[test]
fn test_learns_longer_repeating_pattern() {
    let mut model = ContextTree::new(6);

    // A longer pattern containing repeated subsequences.
    //
    // This verifies that the model can learn patterns
    // that require more than one or two historical bits.
    let pattern = [true, false, false, true, true, false, true, false];

    train(&mut model, &pattern, 1000);

    for _ in 0..10 {
        for &bit in &pattern {
            let probability = model.predict(bit);

            assert!(
                probability > 0.95,
                "Expected bit {bit}, probability was {probability}"
            );

            model.observe(bit);
        }
    }
}

#[test]
fn test_zero_depth_matches_kt_estimator() {
    let mut model = ContextTree::new(0);

    // A depth-zero model cannot use historical context.
    //
    // It should therefore behave exactly like a standalone
    // Krichevsky–Trofimov estimator.
    let mut zeros = 0;
    let mut ones = 0;

    let sequence = [
        true, true, false, true, false, false, true, true, false, true,
    ];

    for bit in sequence {
        model.observe(bit);

        if bit {
            ones += 1;
        } else {
            zeros += 1;
        }

        // Independently calculate the expected KT
        // probabilities using the mathematical formula.
        let total = (zeros + ones) as f64;

        let expected_zero = (zeros as f64 + 0.5) / (total + 1.0);
        let expected_one = (ones as f64 + 0.5) / (total + 1.0);

        assert_approx_eq(model.predict(false), expected_zero);
        assert_approx_eq(model.predict(true), expected_one);
    }
}

#[test]
fn test_known_ctw_evidence() {
    let mut model = ContextTree::new(1);

    // Initial context: 0
    //
    // Observe a one following the initial context zero,
    // then observe a zero following context one.
    model.observe(true);
    model.observe(false);

    // The root KT estimator observes [1, 0].
    //
    // Pkt = 0.5 * 0.25 = 0.125
    //
    // Each child observes exactly one bit:
    //
    // Pleft  = 0.5
    // Pright = 0.5
    //
    // Applying the CTW formula:
    //
    // Pw = 0.5 * 0.125 + 0.5 * 0.5 * 0.5
    //    = 0.1875
    //
    // This expected value is calculated independently
    // of Twig's internal implementation.
    let expected = 0.1875_f64;

    assert_approx_eq(model.log_evidence(), expected.ln());
    assert_approx_eq(model.log_evidence().exp(), expected);
}

#[test]
fn test_probabilities_are_normalized() {
    for depth in [0, 1, 2, 4, 8] {
        let mut model = ContextTree::new(depth);

        for i in 0..500 {
            // Generate a deterministic, non-trivial sequence
            // without introducing a random number dependency.
            let bit = i % 3 == 0 || i % 7 == 0;

            model.observe(bit);

            let (p0, p1) = model.probabilities();

            // Both probabilities must be valid.
            assert!((0.0..=1.0).contains(&p0));
            assert!((0.0..=1.0).contains(&p1));

            // A binary probability distribution must
            // sum to approximately one.
            assert_approx_eq(p0 + p1, 1.0);
        }
    }
}

#[test]
fn test_prediction_matches_observed_evidence() {
    let mut model = ContextTree::new(4);

    // The predicted conditional probability of an outcome
    // should match the change in weighted evidence once
    // that outcome is actually observed.
    //
    // P(bit | history) = Pw(history + bit) / Pw(history)
    //
    // In logarithmic space:
    //
    // ln(P(bit | history)) = new_evidence - old_evidence
    for i in 0..500 {
        let bit = i % 3 == 0;

        let predicted = model.predict(bit);
        let previous = model.log_evidence();

        model.observe(bit);

        let actual = model.log_evidence() - previous;

        assert_approx_eq(actual, predicted.ln());
    }
}

#[test]
fn test_sequence_probability_matches_accumulated_evidence() {
    let mut model = ContextTree::new(4);

    // The probability of a complete sequence can be
    // decomposed into successive conditional probabilities.
    //
    // In logarithmic space, the sum of those conditional
    // log-probabilities must equal the model's accumulated
    // weighted log-evidence.
    let mut accumulated = 0.0;

    for bit in [true, false, true, true, false, false, true] {
        accumulated += model.predict(bit).ln();

        model.observe(bit);
    }

    assert_approx_eq(accumulated, model.log_evidence());
}

#[test]
fn test_context_improves_prediction() {
    let mut contextual = ContextTree::new(1);
    let mut context_free = ContextTree::new(0);

    // Both models receive exactly the same observations.
    let pattern = [false, true];

    train(&mut contextual, &pattern, 500);
    train(&mut context_free, &pattern, 500);

    // The context-free model only sees an equal number
    // of zeros and ones.
    assert_approx_eq(context_free.predict(false), 0.5);

    // The contextual model recognizes the alternating pattern.
    assert!(contextual.predict(false) > 0.99);

    // The contextual model should assign greater evidence
    // to the observed sequence.
    assert!(contextual.log_evidence() > context_free.log_evidence());
}

#[test]
fn test_model_adapts_to_changing_distribution() {
    let mut model = ContextTree::new(0);

    // Begin with a strong preference for zeros.
    train(&mut model, &[false], 100);

    assert!(model.predict(false) > 0.99);

    // Change the observed distribution.
    //
    // The model should gradually adapt as evidence for
    // the opposite outcome accumulates.
    train(&mut model, &[true], 1000);

    assert!(model.predict(true) > 0.9);
}

#[test]
fn test_predictions_do_not_modify_model() {
    let mut model = ContextTree::new(4);

    train(&mut model, &[false, false, true, true], 100);

    let original_evidence = model.log_evidence();
    let original_probabilities = model.probabilities();

    // Repeated predictions must not be interpreted
    // as actual observations.
    for _ in 0..1000 {
        model.predict(false);
        model.predict(true);
        model.probabilities();
    }

    assert_eq!(model.log_evidence(), original_evidence);
    assert_eq!(model.probabilities(), original_probabilities);
}

#[test]
fn test_autoregressive_generation() {
    let mut model = ContextTree::new(4);

    let pattern = [false, false, true, true];

    train(&mut model, &pattern, 500);

    // Generate a sequence by repeatedly selecting the
    // most probable next bit and feeding it back into
    // the model as a new observation.
    //
    // This is known as greedy autoregressive generation.
    for _ in 0..10 {
        for &expected in &pattern {
            let (p0, p1) = model.probabilities();

            let predicted = p1 > p0;

            assert_eq!(predicted, expected);

            model.observe(predicted);
        }
    }
}

#[test]
fn test_long_sequence_numerical_stability() {
    let mut model = ContextTree::new(8);

    // Train on a sufficiently long sequence that directly
    // multiplying its conditional probabilities would
    // cause floating-point underflow.
    //
    // The model should remain functional because its
    // accumulated evidence is represented in log space.
    for i in 0..50_000 {
        let bit = i % 3 == 0 || i % 7 == 0;

        model.observe(bit);
    }

    assert!(model.log_evidence().is_finite());
    assert!(model.log_evidence() < 0.0);

    let (p0, p1) = model.probabilities();

    assert!(p0.is_finite());
    assert!(p1.is_finite());

    assert_approx_eq(p0 + p1, 1.0);
}

#[test]
fn test_reset_restores_initial_state() {
    let mut model = ContextTree::new(4);

    train(&mut model, &[true], 1000);

    assert!(model.predict(true) > 0.99);

    model.reset();

    // All previously learned statistical information
    // should have been discarded.
    assert_eq!(model.depth(), 4);
    assert_eq!(model.log_evidence(), 0.0);

    assert_approx_eq(model.predict(false), 0.5);
    assert_approx_eq(model.predict(true), 0.5);

    // The reset model should remain capable of learning.
    train(&mut model, &[false], 1000);

    assert!(model.predict(false) > 0.99);
}

#[test]
fn test_cloned_models_learn_independently() {
    let original = ContextTree::new(4);

    let mut first = original.clone();
    let mut second = original.clone();

    // Train both clones on opposing distributions.
    train(&mut first, &[false], 1000);
    train(&mut second, &[true], 1000);

    // Each clone must retain its own statistical state.
    assert!(first.predict(false) > 0.99);
    assert!(second.predict(true) > 0.99);

    // The original model should remain untrained.
    assert_eq!(original.log_evidence(), 0.0);

    assert_approx_eq(original.predict(false), 0.5);
    assert_approx_eq(original.predict(true), 0.5);
}

#[test]
#[should_panic(expected = "Context depth exceeds the maximum supported depth")]
fn test_rejects_unsupported_depth() {
    ContextTree::new(MAX_DEPTH + 1);
}
