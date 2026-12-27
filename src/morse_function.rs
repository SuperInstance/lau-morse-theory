//! Morse functions and their properties.

use crate::critical_point::CriticalPoint;
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

/// Largest critical point index that the counting and homology code accepts.
pub const MAX_INDEX: usize = 1024;

/// A critical point with a diagonal Hessian.
fn point(position: &[f64], value: f64, diagonal: &[f64]) -> CriticalPoint {
    let index = diagonal.iter().filter(|&&d| d < 0.0).count();
    let hessian = DMatrix::from_diagonal(&DVector::from_row_slice(diagonal));
    CriticalPoint::with_hessian(DVector::from_row_slice(position), index, value, hessian)
}

/// A Morse function f: M -> R on an n-manifold, represented by a list of
/// critical points you supply and, optionally, function pointers for f, its
/// gradient and Hessian. The crate never searches for critical points.
#[derive(Clone, Serialize, Deserialize)]
pub struct MorseFunction {
    /// Name of the function.
    pub name: String,
    /// Dimension of the domain manifold.
    pub dimension: usize,
    /// Evaluation: f(x).
    #[serde(skip)]
    pub eval: Option<fn(&DVector<f64>) -> f64>,
    /// Gradient: ∇f(x).
    #[serde(skip)]
    pub grad: Option<fn(&DVector<f64>) -> DVector<f64>>,
    /// Hessian: Hf(x).
    #[serde(skip)]
    pub hessian: Option<fn(&DVector<f64>) -> DMatrix<f64>>,
    /// Known critical points (precomputed).
    pub critical_points: Vec<CriticalPoint>,
}

impl std::fmt::Debug for MorseFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MorseFunction")
            .field("name", &self.name)
            .field("dimension", &self.dimension)
            .field("critical_points", &self.critical_points)
            .finish()
    }
}

impl MorseFunction {
    /// Create a Morse function with explicit closures.
    pub fn new(
        name: &str,
        dimension: usize,
        eval: fn(&DVector<f64>) -> f64,
        grad: fn(&DVector<f64>) -> DVector<f64>,
        hessian: fn(&DVector<f64>) -> DMatrix<f64>,
    ) -> Self {
        Self {
            name: name.to_string(),
            dimension,
            eval: Some(eval),
            grad: Some(grad),
            hessian: Some(hessian),
            critical_points: Vec::new(),
        }
    }

    /// Create from known critical points only (no closures).
    pub fn from_critical_points(name: &str, dimension: usize, cps: Vec<CriticalPoint>) -> Self {
        Self {
            name: name.to_string(),
            dimension,
            eval: None,
            grad: None,
            hessian: None,
            critical_points: cps,
        }
    }

    /// Evaluate the function at a point.
    pub fn evaluate(&self, x: &DVector<f64>) -> Option<f64> {
        self.eval.map(|f| f(x))
    }

    /// Compute gradient at a point.
    pub fn gradient(&self, x: &DVector<f64>) -> Option<DVector<f64>> {
        self.grad.map(|g| g(x))
    }

    /// Compute Hessian at a point.
    pub fn hessian_at(&self, x: &DVector<f64>) -> Option<DMatrix<f64>> {
        self.hessian.map(|h| h(x))
    }

    /// Count critical points by index.
    /// Critical points of each index. Empty if there are none or an index is
    /// above [`MAX_INDEX`].
    pub fn count_by_index(&self) -> Vec<usize> {
        let max_index = match self.critical_points.iter().map(|cp| cp.index).max() {
            Some(m) if m <= MAX_INDEX => m,
            _ => return Vec::new(),
        };
        let mut counts = vec![0usize; max_index + 1];
        for cp in &self.critical_points {
            counts[cp.index] += 1;
        }
        counts
    }

    /// Number of critical points of index k.
    pub fn mu_k(&self, k: usize) -> usize {
        self.count_by_index().get(k).copied().unwrap_or(0)
    }

    /// Total number of critical points.
    pub fn total_critical_points(&self) -> usize {
        self.critical_points.len()
    }

    /// Check if this is a valid Morse function (all critical points non-degenerate).
    pub fn is_morse(&self) -> bool {
        !self.critical_points.is_empty()
            && self.critical_points.iter().all(|cp| cp.is_non_degenerate())
    }

    /// The standard Morse function on R^n: f(x) = sum of x_i^2 with a critical point at origin.
    /// The minimum of a quadratic bowl. `dim` is capped at [`MAX_INDEX`].
    pub fn standard(dim: usize) -> Self {
        let dim = dim.min(MAX_INDEX);
        let cp = point(&vec![0.0; dim], 0.0, &vec![2.0; dim]);
        Self::from_critical_points("standard_quadratic", dim, vec![cp])
    }

    /// Height sin(t) on the circle.
    pub fn height_s1() -> Self {
        use std::f64::consts::FRAC_PI_2;
        Self::from_critical_points(
            "height_S1",
            1,
            vec![
                point(&[3.0 * FRAC_PI_2], -1.0, &[1.0]),
                point(&[FRAC_PI_2], 1.0, &[-1.0]),
            ],
        )
    }

    /// Height on the 2-sphere: a minimum (value -1) and a maximum (value 1).
    pub fn height_s2() -> Self {
        Self::from_critical_points(
            "height_S2",
            2,
            vec![
                point(&[0.0, 0.0], -1.0, &[1.0, 1.0]), // south pole
                point(&[std::f64::consts::PI, 0.0], 1.0, &[-1.0, -1.0]), // north pole
            ],
        )
    }

    /// A model of the height function on the torus: its critical points only.
    pub fn height_torus() -> Self {
        use std::f64::consts::PI;
        Self::from_critical_points(
            "height_T2",
            2,
            vec![
                point(&[0.0, 0.0], 0.0, &[1.0, 1.0]), // min
                point(&[PI, 0.0], 2.0, &[-1.0, 1.0]), // saddle
                point(&[0.0, PI], 1.0, &[1.0, -1.0]), // saddle
                point(&[PI, PI], 3.0, &[-1.0, -1.0]), // max
            ],
        )
    }
}

/// Builder for a [`MorseFunction`] from critical points without Hessians.
pub struct MorseFunctionBuilder {
    name: String,
    dimension: usize,
    critical_points: Vec<CriticalPoint>,
}

impl MorseFunctionBuilder {
    /// Start an empty function on an n-manifold.
    pub fn new(name: &str, dimension: usize) -> Self {
        Self {
            name: name.to_string(),
            dimension,
            critical_points: Vec::new(),
        }
    }

    /// Add a critical point (no Hessian, so `is_morse` will be false).
    pub fn critical_point(mut self, position: DVector<f64>, index: usize, value: f64) -> Self {
        self.critical_points
            .push(CriticalPoint::new(position, index, value));
        self
    }

    /// Finish.
    pub fn build(self) -> MorseFunction {
        MorseFunction::from_critical_points(&self.name, self.dimension, self.critical_points)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_standard_morse_function() {
        let f = MorseFunction::standard(3);
        assert_eq!(f.total_critical_points(), 1);
        assert_eq!(f.mu_k(0), 1);
        assert!(f.is_morse());
    }

    #[test]
    fn test_height_s1() {
        let f = MorseFunction::height_s1();
        assert_eq!(f.total_critical_points(), 2);
        assert_eq!(f.mu_k(0), 1);
        assert_eq!(f.mu_k(1), 1);
        assert!(f.is_morse());
    }

    #[test]
    fn test_height_s2() {
        let f = MorseFunction::height_s2();
        assert_eq!(f.total_critical_points(), 2);
        assert_eq!(f.mu_k(0), 1);
        assert_eq!(f.mu_k(2), 1);
    }

    #[test]
    fn test_height_torus() {
        let f = MorseFunction::height_torus();
        assert_eq!(f.total_critical_points(), 4);
        assert_eq!(f.mu_k(0), 1);
        assert_eq!(f.mu_k(1), 2);
        assert_eq!(f.mu_k(2), 1);
    }

    #[test]
    fn test_count_by_index() {
        let f = MorseFunction::height_torus();
        let counts = f.count_by_index();
        assert_eq!(counts, vec![1, 2, 1]);
    }

    #[test]
    fn test_builder() {
        let f = MorseFunctionBuilder::new("custom", 2)
            .critical_point(DVector::zeros(2), 0, 0.0)
            .critical_point(DVector::from_vec(vec![1.0, 0.0]), 1, 1.0)
            .critical_point(DVector::from_vec(vec![0.0, 1.0]), 1, 1.5)
            .critical_point(DVector::from_vec(vec![1.0, 1.0]), 2, 3.0)
            .build();
        assert_eq!(f.total_critical_points(), 4);
        assert_eq!(f.mu_k(0), 1);
        assert_eq!(f.mu_k(1), 2);
        assert_eq!(f.mu_k(2), 1);
    }
}
