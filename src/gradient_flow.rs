//! Gradient flow lines and stable/unstable manifolds.

use crate::critical_point::CriticalPoint;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// A gradient flow line connecting two critical points.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlowLine {
    /// Starting critical point (higher value).
    pub source: CriticalPoint,
    /// Ending critical point (lower value).
    pub target: CriticalPoint,
    /// Sampled points along the flow line.
    pub trajectory: Vec<DVector<f64>>,
    /// Duration parameter.
    pub duration: f64,
}

impl FlowLine {
    /// Create a flow line with sampled trajectory.
    pub fn new(
        source: CriticalPoint,
        target: CriticalPoint,
        trajectory: Vec<DVector<f64>>,
    ) -> Self {
        Self {
            source,
            target,
            trajectory,
            duration: 1.0,
        }
    }

    /// Length of the flow line (sum of segment lengths).
    pub fn length(&self) -> f64 {
        self.trajectory
            .windows(2)
            .map(|w| {
                if w[0].len() == w[1].len() {
                    (&w[1] - &w[0]).norm()
                } else {
                    f64::NAN
                }
            })
            .sum()
    }

    /// Number of trajectory samples.
    pub fn num_samples(&self) -> usize {
        self.trajectory.len()
    }

    /// Start point of the flow.
    pub fn start(&self) -> &DVector<f64> {
        self.trajectory.first().unwrap_or(&self.source.position)
    }

    /// End point of the flow.
    pub fn end(&self) -> &DVector<f64> {
        self.trajectory.last().unwrap_or(&self.target.position)
    }

    /// Interpolate the flow line at parameter t ∈ [0, 1].
    pub fn interpolate(&self, t: f64) -> DVector<f64> {
        // Outside [0, 1] there is no point of the line.
        if !(0.0..=1.0).contains(&t) {
            return DVector::from_element(self.source.position.len(), f64::NAN);
        }
        if self.trajectory.is_empty() {
            return self.source.position.clone();
        }
        let idx = t * (self.trajectory.len() - 1) as f64;
        let lo = idx.floor() as usize;
        let hi = (lo + 1).min(self.trajectory.len() - 1);
        let frac = idx - lo as f64;
        if self.trajectory[lo].len() != self.trajectory[hi].len() {
            return DVector::from_element(self.source.position.len(), f64::NAN);
        }
        &self.trajectory[lo] * (1.0 - frac) + &self.trajectory[hi] * frac
    }
}

/// Stable manifold of a critical point: the points that flow *to* it under the
/// negative gradient flow, of dimension `n - index`. Only the dimension is
/// recorded; `boundary_points` starts empty and nothing computes it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StableManifold {
    /// The critical point.
    pub critical_point: CriticalPoint,
    /// Dimension of the stable manifold = n - index.
    pub dimension: usize,
    /// Sample boundary points.
    pub boundary_points: Vec<DVector<f64>>,
}

impl StableManifold {
    /// `None` if the index exceeds `n`.
    pub fn new(cp: &CriticalPoint, n: usize) -> Option<Self> {
        Some(Self {
            dimension: n.checked_sub(cp.index)?,
            critical_point: cp.clone(),
            boundary_points: Vec::new(),
        })
    }

    /// Is the stable manifold open (dimension > 0)?
    pub fn is_open(&self) -> bool {
        self.dimension > 0
    }
}

/// Unstable manifold of a critical point: the points that flow *out of* it
/// under the negative gradient flow, of dimension `index`. Only the dimension
/// is recorded; `boundary_points` starts empty and nothing computes it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnstableManifold {
    /// The critical point.
    pub critical_point: CriticalPoint,
    /// Dimension of the unstable manifold = index.
    pub dimension: usize,
    /// Sample boundary points.
    pub boundary_points: Vec<DVector<f64>>,
}

impl UnstableManifold {
    /// Dimension = index. Records dimensions only; no points are computed.
    pub fn new(cp: &CriticalPoint) -> Self {
        Self {
            dimension: cp.index,
            critical_point: cp.clone(),
            boundary_points: Vec::new(),
        }
    }

    /// Is the unstable manifold open (dimension > 0)?
    pub fn is_open(&self) -> bool {
        self.dimension > 0
    }
}

/// Numerical gradient flow integration using forward Euler.
pub struct GradientFlowIntegrator {
    /// Step size.
    pub step_size: f64,
    /// Maximum number of steps.
    pub max_steps: usize,
    /// Convergence threshold.
    pub tolerance: f64,
}

impl GradientFlowIntegrator {
    /// Forward Euler with step `step_size`, at most `max_steps` steps, stopping
    /// when the gradient norm is below `tolerance`.
    pub fn new(step_size: f64, max_steps: usize, tolerance: f64) -> Self {
        Self {
            step_size,
            max_steps,
            tolerance,
        }
    }

    /// Integrate `x_{n+1} = x_n - step_size * grad(x_n)` from `start`. Returns
    /// every iterate including `start`. Stops early when the gradient norm is
    /// below `tolerance`, not finite, or the gradient has the wrong length.
    /// No step-size control: too large a step diverges or oscillates.
    pub fn integrate(
        &self,
        start: &DVector<f64>,
        gradient: fn(&DVector<f64>) -> DVector<f64>,
    ) -> Vec<DVector<f64>> {
        let mut trajectory = vec![start.clone()];
        let mut x = start.clone();

        for _ in 0..self.max_steps {
            let grad = gradient(&x);
            let norm = grad.norm();
            if grad.len() != x.len() || !norm.is_finite() || norm < self.tolerance {
                break;
            }
            // Negative gradient flow: x_{n+1} = x_n - ε ∇f(x_n)
            x = &x - self.step_size * &grad;
            trajectory.push(x.clone());
        }

        trajectory
    }

    /// Integrate, and if the final gradient norm is below `tolerance`, return
    /// the position in `critical_points` of the nearest one of matching
    /// dimension. `None` if the flow did not come to rest.
    pub fn flow_to_critical(
        &self,
        start: &DVector<f64>,
        gradient: fn(&DVector<f64>) -> DVector<f64>,
        critical_points: &[CriticalPoint],
    ) -> Option<usize> {
        let trajectory = self.integrate(start, gradient);
        let final_point = trajectory.last()?;
        // Only a flow that has come to rest has reached a critical point.
        let grad = gradient(final_point);
        if !matches!(grad.norm(), g if g < self.tolerance) {
            return None;
        }

        // Find nearest critical point
        critical_points
            .iter()
            .enumerate()
            .filter(|(_, c)| c.position.len() == final_point.len())
            .min_by(|(_, a), (_, b)| {
                (&a.position - final_point)
                    .norm()
                    .total_cmp(&(&b.position - final_point).norm())
            })
            .map(|(i, _)| i)
    }
}

/// Generate a flow line between two critical points by linear interpolation.
/// The straight segment between two points (not a computed flow), in `steps`
/// parts. `None` if `steps` is 0 or above 1 000 000, or the lengths differ.
pub fn interpolate_flow_line(
    source: &CriticalPoint,
    target: &CriticalPoint,
    steps: usize,
) -> Option<FlowLine> {
    if steps == 0 || steps > 1_000_000 || source.position.len() != target.position.len() {
        return None;
    }
    let trajectory: Vec<DVector<f64>> = (0..=steps)
        .map(|i| {
            let t = i as f64 / steps as f64;
            &source.position * (1.0 - t) + &target.position * t
        })
        .collect();
    Some(FlowLine::new(source.clone(), target.clone(), trajectory))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flow_line_creation() {
        let src = CriticalPoint::new(DVector::from_vec(vec![1.0, 1.0]), 1, 1.0);
        let tgt = CriticalPoint::new(DVector::zeros(2), 0, 0.0);
        let fl = interpolate_flow_line(&src, &tgt, 10).unwrap();
        assert_eq!(fl.num_samples(), 11);
    }

    #[test]
    fn test_flow_line_length() {
        let src = CriticalPoint::new(DVector::from_vec(vec![1.0, 0.0]), 1, 1.0);
        let tgt = CriticalPoint::new(DVector::zeros(2), 0, 0.0);
        let fl = interpolate_flow_line(&src, &tgt, 100).unwrap();
        let len = fl.length();
        assert!((len - 1.0).abs() < 0.05);
    }

    #[test]
    fn test_flow_line_interpolation() {
        let src = CriticalPoint::new(DVector::from_vec(vec![2.0, 0.0]), 1, 1.0);
        let tgt = CriticalPoint::new(DVector::zeros(2), 0, 0.0);
        let fl = interpolate_flow_line(&src, &tgt, 100).unwrap();
        let mid = fl.interpolate(0.5);
        assert!((mid[0] - 1.0).abs() < 0.05);
    }

    #[test]
    fn test_stable_manifold() {
        let cp = CriticalPoint::new(DVector::zeros(3), 1, 0.0);
        let sm = StableManifold::new(&cp, 3).unwrap();
        assert_eq!(sm.dimension, 2); // n - index = 3 - 1 = 2
    }

    #[test]
    fn test_unstable_manifold() {
        let cp = CriticalPoint::new(DVector::zeros(3), 1, 0.0);
        let um = UnstableManifold::new(&cp);
        assert_eq!(um.dimension, 1); // index = 1
    }

    #[test]
    fn test_gradient_flow_integration() {
        // f(x) = x1^2 + x2^2, ∇f = (2x1, 2x2)
        let integrator = GradientFlowIntegrator::new(0.1, 1000, 1e-6);
        let start = DVector::from_vec(vec![1.0, 1.0]);
        let trajectory = integrator.integrate(&start, |x| 2.0 * x.clone());
        let final_point = trajectory.last().unwrap();
        assert!(final_point.norm() < 0.1);
    }

    #[test]
    fn test_flow_to_critical() {
        let integrator = GradientFlowIntegrator::new(0.1, 1000, 1e-6);
        let start = DVector::from_vec(vec![0.9, 0.9]);
        let cps = vec![
            CriticalPoint::new(DVector::zeros(2), 0, 0.0),
            CriticalPoint::new(DVector::from_vec(vec![5.0, 5.0]), 1, 50.0),
        ];
        let idx = integrator.flow_to_critical(&start, |x| 2.0 * x.clone(), &cps);
        assert_eq!(idx, Some(0));
    }

    #[test]
    fn test_stable_manifold_minimum() {
        let cp = CriticalPoint::new(DVector::zeros(2), 0, 0.0);
        let sm = StableManifold::new(&cp, 2).unwrap();
        assert_eq!(sm.dimension, 2); // Whole manifold flows to minimum
    }

    #[test]
    fn test_unstable_manifold_minimum() {
        let cp = CriticalPoint::new(DVector::zeros(2), 0, 0.0);
        let um = UnstableManifold::new(&cp);
        assert_eq!(um.dimension, 0); // Just the point itself
    }
}
