# twig: Binary Context Tree Weighting

Twig is a dependency-free Rust reference implementation for binary context tree weighting. Given a stream of bits, it estimates the probability of the next bit without knowing the source's memory length. A fixed-order Markov model chooses one context length. CTW mixes all binary context-tree structures up to a maximum depth. For alternating bits, the previous bit is informative. For independent biased bits, a root-only model is sufficient.
