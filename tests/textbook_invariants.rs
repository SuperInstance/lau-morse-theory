//! Invariants stated in the README, plus regression pins for documentation
//! errors corrected in 0.2.1.

use lau_morse_theory::*;
use nalgebra::{DMatrix, DVector};

fn cp(x: f64, index: usize, value: f64) -> CriticalPoint {
    CriticalPoint::new(DVector::from_vec(vec![x]), index, value)
}

/// A circle with two minima (values 0, 0.5) and two maxima (1, 2); each
/// maximum flows down to both minima.
fn wavy_circle() -> (Vec<CriticalPoint>, Vec<(usize, usize)>) {
    let pts = vec![
        cp(0.0, 0, 0.0),
        cp(2.0, 0, 0.5),
        cp(1.0, 1, 1.0),
        cp(3.0, 1, 2.0),
    ];
    let lines = vec![(2, 0), (2, 1), (3, 0), (3, 1)];
    (pts, lines)
}

/// Worked example: circle Betti numbers [1, 1] from 4 critical points, and the
/// persistence pairing (0.5, 1) by hand.
#[test]
fn wavy_circle_homology_and_persistence() {
    let (pts, lines) = wavy_circle();
    let c = MorseSmaleComplex::from_flow_lines(1, &pts, &lines).unwrap();
    assert_eq!(
        BoundaryMatrix::from_complex(&c).betti_numbers_z2().unwrap(),
        vec![1, 1]
    );
    let d = PersistenceDiagram::from_complex("circle", &c).unwrap();
    assert_eq!(d.num_essential(), 2);
    assert_eq!(d.betti_numbers(), vec![1, 1]);
    let finite: Vec<_> = d.bars.iter().filter(|b| b.is_finite()).collect();
    assert_eq!(finite.len(), 1);
    assert_eq!((finite[0].birth, finite[0].death), (0.5, Some(1.0)));
    assert_eq!(finite[0].persistence(), Some(0.5));
    assert_eq!(d.max_finite_persistence(), Some(0.5));
}

/// Correction: `PersistenceBar::persistence` was documented as "Infinity for
/// essential features"; it returns `None`.
#[test]
fn essential_persistence_is_none_not_infinity() {
    let (pts, lines) = wavy_circle();
    let c = MorseSmaleComplex::from_flow_lines(1, &pts, &lines).unwrap();
    let d = PersistenceDiagram::from_complex("circle", &c).unwrap();
    for b in d.bars.iter().filter(|b| b.is_essential()) {
        assert_eq!(b.persistence(), None);
    }
}

/// Correction: `birth_index` / `death_index` were documented as "critical
/// point index" / "indices of the critical points" (read as list positions).
/// They are Morse indices: birth_index == dimension, death_index == dimension + 1.
#[test]
fn bar_indices_are_morse_indices() {
    let (pts, lines) = wavy_circle();
    let c = MorseSmaleComplex::from_flow_lines(1, &pts, &lines).unwrap();
    let d = PersistenceDiagram::from_complex("circle", &c).unwrap();
    for b in &d.bars {
        assert_eq!(b.birth_index, b.dimension);
        if let Some(di) = b.death_index {
            assert_eq!(di, b.dimension + 1);
        }
    }
    // The finite bar is born at list position 1 but has birth_index 0.
    let finite = d.bars.iter().find(|b| b.is_finite()).unwrap();
    assert_eq!(finite.birth_index, 0);
}

/// Correction: `strong_morse_inequality` was documented with the alternating
/// sum `μ_0 - μ_1 + ... ± μ_k`. The code (and the theorem) use
/// `μ_k - μ_{k-1} + ... ± μ_0`; for odd k these differ by sign.
#[test]
fn strong_inequality_sign_orientation() {
    // k = 1, mu = [1, 2]: mu_1 - mu_0 = 1 (the old doc's mu_0 - mu_1 would be -1).
    assert_eq!(strong_morse_inequality(&[1, 2], &[1, 1], 1), (1, 0, true));
    // Sweep: for k = 0..=5 and short random-ish vectors, lhs equals the
    // (-1)^(k-j) sum computed directly.
    let mu = [3usize, 5, 2, 7];
    for k in 0..=5 {
        let direct: i64 = (0..=k)
            .map(|j| {
                let m = *mu.get(j).unwrap_or(&0) as i64;
                if (k - j) % 2 == 0 {
                    m
                } else {
                    -m
                }
            })
            .sum();
        assert_eq!(strong_morse_inequality(&mu, &[], k).0, direct, "k={k}");
    }
}

/// Theorem check on the reference functions: weak, strong and Euler hold
/// against the true Betti numbers; a function with too few critical points
/// fails the weak inequality.
#[test]
fn inequalities_on_reference_functions() {
    let cases = [
        (MorseFunction::height_s1(), vec![1, 1]),
        (MorseFunction::height_s2(), vec![1, 0, 1]),
        (MorseFunction::height_torus(), vec![1, 2, 1]),
        (MorseFunction::standard(3), vec![1]),
    ];
    for (f, b) in cases {
        let r = verify_morse_inequalities(&f, &BettiNumbers::new(b));
        assert!(
            r.weak_satisfied && r.strong_satisfied && r.euler_equality,
            "{}",
            f.name
        );
        assert!(f.is_morse());
    }
    let r = verify_morse_inequalities(
        &MorseFunction::height_s2(),
        &BettiNumbers::new(vec![1, 2, 1]),
    );
    assert!(!r.weak_satisfied && !r.euler_equality);
    assert_eq!(r.euler_from_critical, 2);
    assert_eq!(r.euler_from_betti, 0);
}

/// Morse lemma: for a quadratic f the linear coordinates are exact.
/// f = -x^2 + y^2 at the origin (Hessian diag(-2, 2)), f(0.3, 0.4) = 0.07.
#[test]
fn morse_lemma_quadratic_exact() {
    let h = DMatrix::from_row_slice(2, 2, &[-2.0, 0.0, 0.0, 2.0]);
    let p = CriticalPoint::with_hessian(DVector::zeros(2), 1, 0.0, h.clone());
    let m = MorseLemmaResult::apply(&p).unwrap();
    let x = DVector::from_vec(vec![0.3, 0.4]);
    let y = m.to_morse_coordinates(&x);
    assert!((m.canonical_form(&y) - 0.07).abs() < 1e-12);
    // Errors: wrong index, degenerate, asymmetric.
    let wrong = CriticalPoint::with_hessian(DVector::zeros(2), 0, 0.0, h);
    assert!(MorseLemmaResult::apply(&wrong).is_err());
    let flat = CriticalPoint::with_hessian(DVector::zeros(1), 0, 0.0, DMatrix::zeros(1, 1));
    assert!(MorseLemmaResult::apply(&flat).is_err());
    let asym = DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 0.0, 1.0]);
    let a = CriticalPoint::with_hessian(DVector::zeros(2), 0, 0.0, asym);
    assert!(MorseLemmaResult::apply(&a).is_err());
}

/// Correction: `classify_region` was documented as "which stable manifold it
/// belongs to". It returns the Morse index of the nearest critical point.
#[test]
fn classify_region_is_nearest_point_index() {
    let f = MorseFunction::height_torus();
    let mut s = AgentStateSpace::new(Manifold::torus(2), f);
    s.set_state(AgentState::new(DVector::from_vec(vec![0.1, 0.1])));
    assert_eq!(s.classify_region(), Some(0));
    s.set_state(AgentState::new(DVector::from_vec(vec![3.0, 0.1])));
    assert_eq!(s.classify_region(), Some(1)); // nearest is the saddle at (pi, 0)
    s.set_state(AgentState::new(DVector::from_vec(vec![1.0])));
    assert_eq!(s.classify_region(), None); // no point of matching dimension
}

/// Handle counts equal critical point counts; Euler characteristic of T^2 is 0.
#[test]
fn torus_handles() {
    let h = HandlebodyDecomposition::from_morse_function(&MorseFunction::height_torus());
    assert_eq!(h.handle_counts(), vec![1, 2, 1]);
    assert_eq!(h.euler_characteristic(), 0);
    assert!(h.is_sorted_by_index());
    assert_eq!(h.sublevel_set(1.5).len(), 2);
    assert_eq!(h.handles[0].attachment_sphere_dim, -1);
    assert_eq!(h.handles[3].belt_sphere_dim, -1);
}

/// Refusals of `from_flow_lines`.
#[test]
fn flow_line_refusals() {
    let (pts, _) = wavy_circle();
    // Index gap of 0 (min to min).
    assert!(MorseSmaleComplex::from_flow_lines(1, &pts, &[(1, 0)]).is_none());
    // Upward line (value of source not above target).
    let up = vec![cp(0.0, 0, 5.0), cp(1.0, 1, 1.0)];
    assert!(MorseSmaleComplex::from_flow_lines(1, &up, &[(1, 0)]).is_none());
    // Out-of-range point.
    assert!(MorseSmaleComplex::from_flow_lines(1, &pts, &[(9, 0)]).is_none());
    // Boundary of boundary non-zero: one line max->saddle, one saddle->min in 2D.
    let p2 = vec![
        CriticalPoint::new(DVector::zeros(2), 0, 0.0),
        CriticalPoint::new(DVector::from_vec(vec![1.0, 0.0]), 1, 1.0),
        CriticalPoint::new(DVector::from_vec(vec![1.0, 1.0]), 2, 2.0),
    ];
    assert!(MorseSmaleComplex::from_flow_lines(2, &p2, &[(2, 1), (1, 0)]).is_none());
    // Critical points alone with adjacent indices: refused.
    assert!(MorseSmaleComplex::from_critical_points(1, &pts).is_none());
    // S^2 (indices 0 and 2): accepted, Betti [1, 0, 1].
    let s2 = MorseFunction::height_s2();
    let c = MorseSmaleComplex::from_critical_points(2, &s2.critical_points).unwrap();
    assert_eq!(
        BoundaryMatrix::from_complex(&c).betti_numbers_z2().unwrap(),
        vec![1, 0, 1]
    );
}
