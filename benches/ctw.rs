use criterion::{
    criterion_group, criterion_main, BatchSize, BenchmarkId,
    Criterion, Throughput,
};
use std::hint::black_box;
use twig::ContextTree;

/// Context depths used throughout the benchmark suite.
///
/// Testing multiple depths allows us to evaluate how
/// performance scales as the context tree grows.
///
/// Depth zero provides a useful baseline because it
/// reduces CTW to a standalone KT estimator.
const DEPTHS: [usize; 6] = [0, 4, 8, 12, 16, 20];

/// Number of observations processed during each iteration.
///
/// Processing a batch of observations reduces the relative
/// impact of the benchmarking infrastructure itself.
const BATCH_SIZE: usize = 1024;

/// Number of observations used to initialize a trained model.
const TRAINING_SIZE: usize = 10_000;

/// Generates a deterministic binary sequence.
///
/// A fixed sequence ensures that every benchmark processes
/// the same input, making results comparable across runs.
fn generate_sequence(length: usize) -> Vec<bool> {
    let mut state = 0x12345678_u32;

    (0..length)
        .map(|_| {
            // Xorshift32 pseudo-random number generator.
            //
            // The fixed initial seed makes the generated
            // sequence reproducible without requiring an
            // external random number generation dependency.
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;

            state & 1 != 0
        })
        .collect()
}

/// Creates a model that has already received observations.
///
/// Training is performed outside the measured benchmark
/// operations so that prediction benchmarks measure
/// prediction rather than model initialization or training.
fn trained_model(depth: usize, sequence: &[bool]) -> ContextTree {
    let mut model = ContextTree::new(depth);

    for &bit in sequence {
        model.observe(bit);
    }

    model
}

/// Measures the cost of constructing a new context tree.
///
/// Our current implementation allocates all possible nodes
/// upfront. Consequently, initialization time is expected
/// to grow exponentially with the configured context depth.
///
/// This benchmark will be particularly useful if we later
/// replace the implicit tree with a sparse arena.
fn benchmark_initialization(c: &mut Criterion) {
    let mut group = c.benchmark_group("initialization");

    for depth in DEPTHS {
        group.bench_with_input(
            BenchmarkId::from_parameter(depth),
            &depth,
            |b, &depth| {
                // Use a single model per batch to avoid
                // retaining several large trees in memory.
                //
                // Criterion handles destruction of the
                // returned model outside the measured routine.
                b.iter_batched(
                    || (),
                    |_| black_box(ContextTree::new(black_box(depth))),
                    BatchSize::PerIteration,
                );
            },
        );
    }

    group.finish();
}

/// Measures the throughput of recording observations.
///
/// Every observation updates the KT estimators along
/// a root-to-leaf path and then propagates weighted
/// evidence back toward the root.
///
/// The model is allocated and trained before measurement.
///
/// The same model is reused between benchmark iterations,
/// reflecting continuous online learning.
fn benchmark_observation(c: &mut Criterion) {
    let mut group = c.benchmark_group("observation");

    let sequence = generate_sequence(BATCH_SIZE);
    let training = generate_sequence(TRAINING_SIZE);

    // Report throughput in observed bits per second
    // in addition to the elapsed time per batch.
    group.throughput(Throughput::Elements(BATCH_SIZE as u64));

    for depth in DEPTHS {
        group.bench_with_input(
            BenchmarkId::from_parameter(depth),
            &depth,
            |b, &depth| {
                let mut model = trained_model(depth, &training);

                b.iter(|| {
                    for &bit in &sequence {
                        model.observe(black_box(bit));
                    }

                    // Ensure the resulting model state
                    // remains observable to the compiler.
                    black_box(model.log_evidence());
                });
            },
        );
    }

    group.finish();
}

/// Measures the cost of predicting a single binary outcome.
///
/// Prediction should not allocate memory or modify the
/// statistical state of the model.
///
/// The trained model is reused throughout the benchmark,
/// isolating prediction from training and initialization.
fn benchmark_prediction(c: &mut Criterion) {
    let mut group = c.benchmark_group("prediction");

    let training = generate_sequence(TRAINING_SIZE);

    // Each iteration predicts one binary outcome.
    group.throughput(Throughput::Elements(1));

    for depth in DEPTHS {
        group.bench_with_input(
            BenchmarkId::from_parameter(depth),
            &depth,
            |b, &depth| {
                let model = trained_model(depth, &training);

                b.iter(|| {
                    // black_box discourages the compiler
                    // from eliminating or precomputing
                    // the prediction.
                    black_box(
                        black_box(&model).predict(black_box(true))
                    );
                });
            },
        );
    }

    group.finish();
}

/// Measures the cost of predicting both possible outcomes.
///
/// This represents a consumer that needs the complete
/// binary probability distribution rather than the
/// probability of a single outcome.
///
/// Our current probabilities() implementation performs
/// two independent prediction traversals.
fn benchmark_probabilities(c: &mut Criterion) {
    let mut group = c.benchmark_group("probabilities");

    let training = generate_sequence(TRAINING_SIZE);

    group.throughput(Throughput::Elements(1));

    for depth in DEPTHS {
        group.bench_with_input(
            BenchmarkId::from_parameter(depth),
            &depth,
            |b, &depth| {
                let model = trained_model(depth, &training);

                b.iter(|| {
                    black_box(
                        black_box(&model).probabilities()
                    );
                });
            },
        );
    }

    group.finish();
}

/// Measures end-to-end online prediction and learning.
///
/// This represents a typical consumer of Twig:
///
/// 1. Predict the probability of the upcoming observation.
/// 2. Receive the actual observation.
/// 3. Update the model using that observation.
/// 4. Repeat.
///
/// Unlike the isolated prediction benchmark, this workload
/// continuously changes the historical context and exercises
/// different paths through the tree.
fn benchmark_online_learning(c: &mut Criterion) {
    let mut group = c.benchmark_group("online_learning");

    let sequence = generate_sequence(BATCH_SIZE);
    let training = generate_sequence(TRAINING_SIZE);

    group.throughput(Throughput::Elements(BATCH_SIZE as u64));

    for depth in DEPTHS {
        group.bench_with_input(
            BenchmarkId::from_parameter(depth),
            &depth,
            |b, &depth| {
                let mut model = trained_model(depth, &training);

                b.iter(|| {
                    for &bit in &sequence {
                        let bit = black_box(bit);

                        // Evaluate the probability before
                        // teaching the model the actual bit.
                        black_box(model.predict(bit));

                        model.observe(bit);
                    }

                    black_box(model.log_evidence());
                });
            },
        );
    }

    group.finish();
}

// Register all benchmark groups with Criterion.
//
// Criterion generates the benchmark harness and coordinates
// warm-up, sampling, timing and statistical analysis.
criterion_group!(
    benches,
    benchmark_initialization,
    benchmark_observation,
    benchmark_prediction,
    benchmark_probabilities,
    benchmark_online_learning,
);

criterion_main!(benches);