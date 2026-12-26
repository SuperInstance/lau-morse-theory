#![deny(unsafe_code)]
#![allow(clippy::type_complexity, clippy::needless_range_loop)]
//! # lau-morse-theory
//!
//! Morse theory for agent state spaces — critical points, gradient flows,
//! and handlebody decomposition.
//!
//! This crate provides tools to analyze manifolds (including agent state spaces)
//! via Morse functions, studying critical points, their indices, gradient flows,
//! stable/unstable manifolds, and the resulting topological invariants.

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

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
