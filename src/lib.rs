//! Twig is a lightweight, dependency-free implementation of
//! the Context Tree Weighting (CTW) algorithm.
//!
//! CTW is an adaptive probabilistic model for binary sequences.
//! It combines predictions from multiple historical context
//! lengths without requiring the caller to select a particular
//! context length in advance.
//!
//! # Example
//!
//! ```rust
//! use twig::ContextTree;
//!
//! let mut model = ContextTree::new(4);
//!
//! for _ in 0..100 {
//!     model.observe(false);
//!     model.observe(true);
//! }
//!
//! assert!(model.predict(false) > model.predict(true));
//! ```

mod context;
mod context_tree;
mod estimator;
mod math;
mod node;
mod tree;

pub use context_tree::{ContextTree, MAX_DEPTH};
