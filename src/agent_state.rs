//! Agent state spaces as manifolds with Morse theory.

use crate::critical_point::CriticalPoint;
use crate::gradient_flow::FlowLine;
use crate::manifold::Manifold;
use crate::morse_function::MorseFunction;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// An agent state as a point on a manifold.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentState {
    /// State vector in R^n.
    pub state: DVector<f64>,
    /// Timestamp or step.
    pub step: f64,
    /// Optional label.
    pub label: String,
}

impl AgentState {
    /// A state at step 0 with an empty label.
    pub fn new(state: DVector<f64>) -> Self {
        Self {
            state,
            step: 0.0,
            label: String::new(),
        }
    }

    /// Builder: set the label.
    pub fn with_label(mut self, label: &str) -> Self {
        self.label = label.to_string();
        self
    }

    /// Builder: set the step.
    pub fn at_step(mut self, step: f64) -> Self {
        self.step = step;
        self
    }

    /// Dimension of the state space.
    pub fn dimension(&self) -> usize {
        self.state.len()
    }

    /// Euclidean distance to another state; NaN if the dimensions differ.
    pub fn distance_to(&self, other: &AgentState) -> f64 {
        distance(&self.state, &other.state)
    }
}

/// An agent state space: a manifold with a Morse function describing fitness/energy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentStateSpace {
    /// The underlying manifold.
    pub manifold: Manifold,
    /// The Morse function (objective/energy landscape).
    pub morse_function: MorseFunction,
    /// Current state.
    pub current_state: Option<AgentState>,
    /// History of states.
    pub trajectory: Vec<AgentState>,
}

impl AgentStateSpace {
    /// Create a new agent state space.
    pub fn new(manifold: Manifold, morse_function: MorseFunction) -> Self {
        Self {
            manifold,
            morse_function,
            current_state: None,
            trajectory: Vec::new(),
        }
    }

    /// Set the current state.
    pub fn set_state(&mut self, state: AgentState) {
        self.trajectory.push(state.clone());
        self.current_state = Some(state);
    }

    /// Get the nearest critical point to the current state.
    /// The closest critical point of the same dimension as the state.
    pub fn nearest_critical_point(&self) -> Option<&CriticalPoint> {
        let current = self.current_state.as_ref()?;
        nearest(&self.morse_function.critical_points, &current.state, |_| {
            true
        })
    }

    /// The closest index-0 critical point to the current state; `None` if
    /// there is no current state or no minimum of matching dimension.
    pub fn nearest_minimum(&self) -> Option<&CriticalPoint> {
        let current = self.current_state.as_ref()?;
        nearest(&self.morse_function.critical_points, &current.state, |c| {
            c.is_minimum()
        })
    }

    /// Move the current state a straight-line step of length `step_size`
    /// toward `target` (landing on it if closer), record it, and return it.
    /// `None` if there is no current state, the dimensions differ, the state is
    /// already within 1e-10 of the target, the distance is not finite, or
    /// `step_size` is not positive. This is not a gradient flow.
    pub fn transition_toward(
        &mut self,
        target: &CriticalPoint,
        step_size: f64,
    ) -> Option<AgentState> {
        let current = self.current_state.as_ref()?;
        if target.position.len() != current.state.len() {
            return None;
        }
        let direction = &target.position - &current.state;
        let dist = direction.norm();
        if !dist.is_finite() || dist < 1e-10 || !matches!(step_size, s if s > 0.0) {
            return None;
        }
        let new_state = if dist < step_size {
            AgentState::new(target.position.clone()).at_step(current.step + 1.0)
        } else {
            let step = direction.normalize() * step_size;
            AgentState::new(&current.state + &step).at_step(current.step + 1.0)
        };
        self.set_state(new_state.clone());
        Some(new_state)
    }

    /// The Morse index of the critical point nearest (Euclidean) to the
    /// current state. A nearest-point heuristic: it does not decide which
    /// stable manifold (basin) the state lies in. `None` without a current
    /// state or a critical point of matching dimension.
    pub fn classify_region(&self) -> Option<usize> {
        let cp = self.nearest_critical_point()?;
        Some(cp.index)
    }

    /// Get all stable states (local minima).
    pub fn stable_states(&self) -> Vec<&CriticalPoint> {
        self.morse_function
            .critical_points
            .iter()
            .filter(|cp| cp.is_minimum())
            .collect()
    }

    /// Get all unstable states (local maxima).
    pub fn unstable_states(&self) -> Vec<&CriticalPoint> {
        self.morse_function
            .critical_points
            .iter()
            .filter(|cp| cp.is_maximum())
            .collect()
    }

    /// Get all saddle states.
    pub fn saddle_states(&self) -> Vec<&CriticalPoint> {
        self.morse_function
            .critical_points
            .iter()
            .filter(|cp| cp.is_saddle())
            .collect()
    }

    /// Generate a trajectory following gradient descent.
    pub fn gradient_descent_trajectory(
        &self,
        start: &AgentState,
        gradient: fn(&DVector<f64>) -> DVector<f64>,
        step_size: f64,
        max_steps: usize,
    ) -> Vec<AgentState> {
        let mut trajectory = vec![start.clone()];
        let mut x = start.state.clone();

        for i in 0..max_steps {
            let grad = gradient(&x);
            if grad.len() != x.len() || !grad.norm().is_finite() || grad.norm() < 1e-8 {
                break;
            }
            x = &x - step_size * &grad;
            trajectory.push(AgentState::new(x.clone()).at_step(i as f64 + 1.0));
        }

        trajectory
    }

    /// Count transitions between regions (barriers).
    /// Times the nearest critical point changes along the trajectory.
    pub fn count_barrier_crossings(&self) -> usize {
        let points = &self.morse_function.critical_points;
        let near: Vec<*const CriticalPoint> = self
            .trajectory
            .iter()
            .filter_map(|s| nearest(points, &s.state, |_| true))
            .map(std::ptr::from_ref)
            .collect();
        near.windows(2).filter(|w| w[0] != w[1]).count()
    }
}

/// NaN if the lengths differ.
fn distance(a: &DVector<f64>, b: &DVector<f64>) -> f64 {
    if a.len() == b.len() {
        (a - b).norm()
    } else {
        f64::NAN
    }
}

fn nearest<'a>(
    points: &'a [CriticalPoint],
    state: &DVector<f64>,
    keep: impl Fn(&CriticalPoint) -> bool,
) -> Option<&'a CriticalPoint> {
    points
        .iter()
        .filter(|c| keep(c) && distance(&c.position, state).is_finite())
        .min_by(|a, b| distance(&a.position, state).total_cmp(&distance(&b.position, state)))
}

/// A recorded move between two agent states, with a flow line and a
/// caller-supplied barrier height (not computed).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTransition {
    /// Source state.
    pub from: AgentState,
    /// Target state.
    pub to: AgentState,
    /// The flow line.
    pub flow_line: FlowLine,
    /// Energy barrier crossed.
    pub energy_barrier: f64,
}

impl AgentTransition {
    /// Create a transition from one state to another.
    pub fn new(from: AgentState, to: AgentState, flow_line: FlowLine, barrier: f64) -> Self {
        Self {
            from,
            to,
            flow_line,
            energy_barrier: barrier,
        }
    }

    /// Duration of the transition.
    pub fn duration(&self) -> f64 {
        self.to.step - self.from.step
    }

    /// Distance traveled.
    pub fn distance(&self) -> f64 {
        self.from.distance_to(&self.to)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_agent_state_creation() {
        let state = AgentState::new(DVector::from_vec(vec![1.0, 2.0, 3.0]));
        assert_eq!(state.dimension(), 3);
    }

    #[test]
    fn test_agent_state_distance() {
        let s1 = AgentState::new(DVector::from_vec(vec![0.0, 0.0]));
        let s2 = AgentState::new(DVector::from_vec(vec![3.0, 4.0]));
        assert!((s1.distance_to(&s2) - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_agent_state_space() {
        let manifold = Manifold::sphere(2);
        let morse = MorseFunction::height_s2();
        let space = AgentStateSpace::new(manifold, morse);
        assert!(!space.stable_states().is_empty());
        assert_eq!(space.stable_states().len(), 1);
    }

    #[test]
    fn test_set_and_get_state() {
        let manifold = Manifold::euclidean(2);
        let morse = MorseFunction::standard(2);
        let mut space = AgentStateSpace::new(manifold, morse);
        space.set_state(AgentState::new(DVector::from_vec(vec![1.0, 1.0])));
        assert!(space.current_state.is_some());
        assert_eq!(space.trajectory.len(), 1);
    }

    #[test]
    fn test_nearest_critical_point() {
        let manifold = Manifold::euclidean(2);
        let morse = MorseFunction::height_torus();
        let mut space = AgentStateSpace::new(manifold, morse);
        space.set_state(AgentState::new(DVector::from_vec(vec![0.1, 0.1])));
        let nearest = space.nearest_critical_point().unwrap();
        assert_eq!(nearest.index, 0); // Nearest to the minimum
    }

    #[test]
    fn test_transition_toward() {
        let manifold = Manifold::euclidean(2);
        let morse = MorseFunction::standard(2);
        let mut space = AgentStateSpace::new(manifold, morse);
        space.set_state(AgentState::new(DVector::from_vec(vec![1.0, 0.0])));
        let target = CriticalPoint::new(DVector::zeros(2), 0, 0.0);
        let new_state = space.transition_toward(&target, 0.5).unwrap();
        assert!((new_state.state[0] - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_classify_region() {
        let manifold = Manifold::euclidean(2);
        let morse = MorseFunction::height_torus();
        let mut space = AgentStateSpace::new(manifold, morse);
        space.set_state(AgentState::new(DVector::from_vec(vec![0.1, 0.1])));
        let region = space.classify_region().unwrap();
        assert_eq!(region, 0); // Near the minimum
    }

    #[test]
    fn test_gradient_descent() {
        let manifold = Manifold::euclidean(2);
        let morse = MorseFunction::standard(2);
        let space = AgentStateSpace::new(manifold, morse);
        let start = AgentState::new(DVector::from_vec(vec![2.0, 2.0]));
        let traj = space.gradient_descent_trajectory(
            &start,
            |x| 2.0 * x.clone(), // gradient of x^2 + y^2
            0.1,
            100,
        );
        assert!(traj.len() > 1);
        let final_state = traj.last().unwrap();
        assert!(final_state.state.norm() < 0.5);
    }

    #[test]
    fn test_agent_transition() {
        let from = AgentState::new(DVector::from_vec(vec![1.0, 0.0])).at_step(0.0);
        let to = AgentState::new(DVector::zeros(2)).at_step(1.0);
        let fl = crate::gradient_flow::interpolate_flow_line(
            &CriticalPoint::new(DVector::from_vec(vec![1.0, 0.0]), 0, 0.0),
            &CriticalPoint::new(DVector::zeros(2), 0, 0.0),
            10,
        )
        .unwrap();
        let transition = AgentTransition::new(from, to, fl, 0.5);
        assert_eq!(transition.duration(), 1.0);
        assert!((transition.distance() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_saddle_states() {
        let manifold = Manifold::euclidean(2);
        let morse = MorseFunction::height_torus();
        let space = AgentStateSpace::new(manifold, morse);
        assert_eq!(space.saddle_states().len(), 2);
    }

    #[test]
    fn test_stable_states_count() {
        let manifold = Manifold::euclidean(2);
        let morse = MorseFunction::height_torus();
        let space = AgentStateSpace::new(manifold, morse);
        assert_eq!(space.stable_states().len(), 1); // One minimum
        assert_eq!(space.unstable_states().len(), 1); // One maximum
    }
}
