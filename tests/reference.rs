//! Homology and persistence are compared with union-find on random graphs, and
//! the lemma with direct evaluation of a quadratic.
use lau_morse_theory::*;
use nalgebra::{DMatrix, DVector};

fn rng(mut seed: u64) -> impl FnMut() -> u64 {
    move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed >> 40
    }
}

fn point(index: usize, value: f64, id: usize) -> CriticalPoint {
    CriticalPoint::new(DVector::from_vec(vec![id as f64]), index, value)
}

/// (components, independent loops) of the part of a graph at or below `t`.
fn graph_betti(vertices: &[f64], edges: &[(usize, usize, f64)], t: f64) -> (usize, usize) {
    let mut parent: Vec<usize> = (0..vertices.len()).collect();
    fn root(p: &[usize], mut i: usize) -> usize {
        while p[i] != i {
            i = p[i];
        }
        i
    }
    let mut components = vertices.iter().filter(|&&v| v <= t).count();
    let mut loops = 0;
    for &(a, b, value) in edges {
        if value <= t {
            let (ra, rb) = (root(&parent, a), root(&parent, b));
            if ra == rb {
                loops += 1;
            } else {
                parent[ra] = rb;
                components -= 1;
            }
        }
    }
    (components, loops)
}

#[test]
fn betti_numbers_and_persistence_of_random_graphs() {
    let mut next = rng(3);
    for _ in 0..200 {
        let v = 2 + (next() % 6) as usize;
        let vertices: Vec<f64> = (0..v).map(|_| (next() % 5) as f64).collect();
        let mut edges = Vec::new();
        for _ in 0..next() % 8 {
            let a = (next() as usize) % v;
            let b = (a + 1 + (next() as usize) % (v - 1)) % v;
            let value = vertices[a].max(vertices[b]) + 1.0 + (next() % 3) as f64;
            edges.push((a, b, value));
        }
        let mut cells: Vec<CriticalPoint> = vertices
            .iter()
            .enumerate()
            .map(|(i, &x)| point(0, x, i))
            .collect();
        let mut lines = Vec::new();
        for (i, &(a, b, value)) in edges.iter().enumerate() {
            cells.push(point(1, value, v + i));
            lines.push((v + i, a));
            lines.push((v + i, b));
        }
        let complex = MorseSmaleComplex::from_flow_lines(1, &cells, &lines).unwrap();
        let betti = BoundaryMatrix::from_complex(&complex)
            .betti_numbers_z2()
            .unwrap();
        let (b0, b1) = graph_betti(&vertices, &edges, f64::INFINITY);
        assert_eq!(betti[0], b0);
        assert_eq!(betti.get(1).copied().unwrap_or(0), b1);

        let diagram = PersistenceDiagram::from_complex("g", &complex).unwrap();
        for t in 0..12 {
            let t = t as f64;
            let alive = |k| {
                diagram
                    .bars_of_dimension(k)
                    .iter()
                    .filter(|bar| bar.birth <= t && bar.death.is_none_or(|d| d > t))
                    .count()
            };
            assert_eq!((alive(0), alive(1)), graph_betti(&vertices, &edges, t));
        }
    }
}

#[test]
fn torus_needs_its_flow_lines() {
    let f = MorseFunction::height_torus();
    assert!(PersistenceDiagram::from_morse_function(&f).is_none());
    // Each saddle has two lines down and receives two from the top.
    let lines = [
        (1, 0),
        (1, 0),
        (2, 0),
        (2, 0),
        (3, 1),
        (3, 1),
        (3, 2),
        (3, 2),
    ];
    let complex = MorseSmaleComplex::from_flow_lines(2, &f.critical_points, &lines).unwrap();
    let diagram = PersistenceDiagram::from_complex("torus", &complex).unwrap();
    assert_eq!(diagram.betti_numbers(), vec![1, 2, 1]);
}

#[test]
fn strong_inequality_signs_start_at_the_top_degree() {
    assert_eq!(
        strong_morse_inequality(&[1, 2, 1], &[1, 2, 1], 1),
        (1, 1, true)
    );
    let mu = [3, 5, 4];
    for k in 0..6usize {
        let want: i64 = (0..=k)
            .map(|i| (-1i64).pow(i as u32) * mu.get(k - i).map_or(0, |&c| c as i64))
            .sum();
        assert_eq!(strong_morse_inequality(&mu, &[], k).0, want, "k={k}");
    }
}

#[test]
fn morse_coordinates_reproduce_quadratics() {
    let mut next = rng(4);
    let mut tried = 0;
    while tried < 100 {
        let n = 1 + (next() % 4) as usize;
        let raw = DMatrix::from_fn(n, n, |_, _| (next() % 9) as f64 - 4.0);
        let h = &raw + raw.transpose();
        if h.determinant().abs() < 1.0 {
            continue;
        }
        tried += 1;
        let index = CriticalPoint::compute_index_from_hessian(&h).unwrap();
        let cp = CriticalPoint::with_hessian(DVector::zeros(n), index, 2.0, h.clone());
        let r = MorseLemmaResult::apply(&cp).unwrap();
        let x = DVector::from_fn(n, |_, _| (next() % 9) as f64 - 4.0);
        let want = 2.0 + 0.5 * x.dot(&(&h * &x));
        let got = r.canonical_form(&r.to_morse_coordinates(&x));
        assert!((got - want).abs() < 1e-8, "{h} {x}");
    }
}

#[test]
fn the_circle_minimum_is_below_its_maximum() {
    let f = MorseFunction::height_s1();
    let value = |i| {
        f.critical_points
            .iter()
            .find(|c| c.index == i)
            .unwrap()
            .value
    };
    assert!(value(0) < value(1));
}

#[test]
fn a_line_to_a_point_listed_twice_is_refused() {
    // Two loops on one vertex pair: the two minima look the same, so a line to
    // the second would be booked on the first and change the Betti numbers.
    let cells = [point(0, 0.0, 7), point(0, 0.0, 7), point(1, 1.0, 8)];
    assert!(MorseSmaleComplex::from_flow_lines(1, &cells, &[(2, 0), (2, 1)]).is_none());
    assert!(MorseSmaleComplex::from_flow_lines(1, &cells, &[(2, 0), (2, 0)]).is_some());
}
