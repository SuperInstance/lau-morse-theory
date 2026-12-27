#![deny(unsafe_code)]
#![warn(missing_docs)]
#![allow(clippy::type_complexity, clippy::needless_range_loop)]
//! The combinatorial side of Morse theory: from critical points and flow
//! lines you supply, the Morse complex over Z/2, its Betti numbers, sublevel
//! persistence, the Morse inequalities and handle counts.
//!
//! The README follows as the crate documentation; its examples are doctests.
#![doc = include_str!("../README.md")]

pub mod agent_state;
pub mod critical_point;
pub mod gradient_flow;
pub mod handlebody;
pub mod manifold;
pub mod morse_function;
pub mod morse_inequalities;
pub mod morse_lemma;
pub mod morse_smale;
pub mod persistence;

pub use agent_state::*;
pub use critical_point::*;
pub use gradient_flow::*;
pub use handlebody::*;
pub use manifold::*;
pub use morse_function::*;
pub use morse_inequalities::*;
pub use morse_lemma::*;
pub use morse_smale::*;
pub use persistence::*;
