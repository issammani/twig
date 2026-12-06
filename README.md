# twig: Binary Context Tree Weighting

Twig is a dependency-free Rust reference implementation of the binary Context Tree Weighting (CTW) algorithm.

Given a stream of bits, it estimates the probability of the next bit without knowing the source's memory length. Unlike a fixed-order Markov model, which chooses one context length, CTW combines all binary context-tree structures up to a maximum depth.

For alternating bits, the previous bit is informative. For independent biased bits, a root-only model is sufficient. CTW automatically balances these models based on the observed sequence.

## Usage

```rust
use twig::ContextTree;

let mut model = ContextTree::new(4);

// Learn an alternating binary sequence.
for _ in 0..100 {
    model.observe(false);
    model.observe(true);
}

// Predict the next bit.
let (p0, p1) = model.probabilities();

println!("P(0): {p0:.4}");
println!("P(1): {p1:.4}");
```

Predictions do not modify the model. Observations incrementally update its statistical state and historical context.

## Implementation

- Krichevsky–Trofimov (KT) probability estimation.
- Implicit binary tree with contiguous node storage.
- Log-space arithmetic for numerical stability.
- Iterative traversal without recursion.
- No runtime dependencies or unsafe Rust.

For a maximum context depth D, observation and prediction take O(D + 1) time, while tree storage requires O(2ᴰ) space.

The initial context is zero-padded, and the maximum supported depth is 20 (subject to change).

## Testing

```sh
cargo test
```

## Benchmarks

```sh
cargo bench --bench ctw
```

Benchmarks use Criterion to measure initialization, observation, prediction, probability distribution estimation, and online learning across different context depths.

## References

- Willems, F. M. J., Shtarkov, Y. M., & Tjalkens, T. J. (1995).
  [The Context-Tree Weighting Method: Basic Properties](https://doi.org/10.1109/18.382012).
  IEEE Transactions on Information Theory, 41(3), 653–664.

- Krichevsky, R. E., & Trofimov, V. K. (1981).
  [The Performance of Universal Encoding](https://doi.org/10.1109/TIT.1981.1056331).
  IEEE Transactions on Information Theory, 27(2), 199–207.