# lau-morse-theory

The combinatorial side of Morse theory: from critical points (with
indices and values) and flow lines that **you supply**, build the Morse
complex over Z/2, compute its Betti numbers and sublevel-set
persistence, check the Morse inequalities, and count handles. The crate
does not find critical points or flow lines on a manifold.

```toml
[dependencies]
lau-morse-theory = "0.2.1"
```

## Why it exists

Given the critical points of a function and the gradient flow lines
between them, what is the homology of the space, and which features are
born and killed as the level rises? Morse theory answers this
combinatorially: the critical points are cells, flow lines are the
boundary map, and homology is linear algebra mod 2. This crate does that
linear algebra and checks the classical inequalities.

What it deliberately is **not**:

- **Not a critical-point finder.** `MorseFunction` holds a list you
  provide (plus optional function pointers). `GradientFlowIntegrator` is
  fixed-step forward Euler, not a flow-line finder between saddles.
- **Not counting-only.** Critical point counts give inequalities, not
  homology: flow lines decide which cells cancel. The wavy circle below
  has `μ = [2, 2]` but `β = [1, 1]`.
- **Not persistent homology of point clouds or simplicial complexes.**
  Use a TDA library (e.g. Ripser, GUDHI) or
  [lau-algebraic-topology](https://github.com/SuperInstance/lau-algebraic-topology)
  for simplicial homology.
- **Not an optimiser.** "Agent state space" helpers are nearest-point
  bookkeeping, not landscape analysis.

Corrected in 0.2.1 (each pinned in `tests/textbook_invariants.rs`):
`strong_morse_inequality` was documented with the alternating sum
`μ₀ − μ₁ + …` (the code and the theorem use `μ_k − μ_{k−1} + …`; these
differ in sign for odd k); `PersistenceBar::persistence` was said to be
infinite for essential bars (it is `None`); `birth_index`/`death_index`
were described as critical-point indices in the sense of list positions
(they are Morse indices); the persistence module claimed Reeb graphs
(there are none); `classify_region` claimed stable-manifold membership
(it is the index of the nearest critical point); `Manifold` claimed
charts (it is a dimension and a name). Metaphors were removed.

## Theory

**Definitions.** A smooth `f: M → ℝ` on a closed n-manifold is *Morse*
if every critical point `p` (`∇f(p) = 0`) is non-degenerate (Hessian
invertible). Its *index* `λ(p)` is the number of negative Hessian
eigenvalues. Let `μ_k` be the number of index-k critical points and
`β_k = dim H_k(M; Z/2)`.

**Morse lemma.** Near a non-degenerate `p` there are coordinates with
`f = f(p) − y₁² − … − y_λ² + y_{λ+1}² + … + y_n²`.
`MorseLemmaResult::apply` computes the *linear* part: with Hessian
eigen-decomposition `H = QDQᵀ`, rows `T_i = √(|d_i|/2)·q_iᵀ` ordered
negative-first, so `y = T(x − p)` and the quadratic Taylor term equals the
canonical form. Exact for quadratic `f`; the non-linear change of
coordinates is not computed. Errors: no/ill-sized/non-finite/asymmetric
Hessian, a zero eigenvalue (`|d| ≤ 1e-10`), or a stated index that
disagrees with the Hessian.

**Morse inequalities** (theorems for Morse `f` on closed `M`):

- weak: `μ_k ≥ β_k` for every k;
- strong: `Σ_{j≤k} (−1)^{k−j} μ_j ≥ Σ_{j≤k} (−1)^{k−j} β_j` for every k;
- Euler: `Σ (−1)^k μ_k = χ(M) = Σ (−1)^k β_k`.

`verify_morse_inequalities` *checks* these for supplied numbers; it
proves nothing about a function the numbers did not come from. All flags
are false when there is nothing to compare or an index exceeds
`MAX_INDEX = 1024`.

**Morse complex.** Chain group `C_k` = Z/2-span of index-k critical
points; `∂p = Σ_q n(p, q)·q` over index-(k−1) points `q`, where
`n(p, q)` is the number of flow lines from `p` down to `q`, mod 2. For a
Morse–Smale function `∂∂ = 0` and `H_*(C, ∂) ≅ H_*(M; Z/2)`.
`MorseSmaleComplex::from_flow_lines(dim, points, lines)` takes
`(i, j)` = one flow line from `points[i]` down to `points[j]` (repeat a
pair for multiple lines) and refuses (`None`) unless every line drops
index by exactly 1, strictly decreases value, refers to existing
points, does not touch a point that exactly duplicates an earlier one
(same index, value, position), and `∂∂ = 0` mod 2.
`BoundaryMatrix::betti_numbers_z2` computes
`β_k = #cells_k − rank ∂_k − rank ∂_{k+1}` by Gaussian elimination over
Z/2.

**Sublevel persistence.** Order cells by value (ties: lower dimension
first) and run the standard column reduction (Edelsbrunner–Harer). Each
pivot pairs a birth cell of dimension d with a death cell of dimension
d+1, giving bar `[birth value, death value)`; unpaired cells are
essential bars. The number of essential bars in degree k equals the
Betti number `β_k`. `PersistenceDiagram::from_morse_function` works only
when no two indices are adjacent (then no flow lines are possible);
otherwise build the complex with flow lines first.

**Handles.** Each index-k critical point attaches a k-handle
`D^k × D^{n−k}`, with attaching sphere dimension `k − 1` and belt sphere
`n − k − 1` (−1 meaning empty). `HandlebodyDecomposition` sorts handles
by value; the handle counts equal `μ_k`.

What is tested: the four reference functions (`height_s1`, `height_s2`,
`height_torus`, `standard(3)`) satisfy all inequalities against the true
Betti numbers; Morse-complex homology of the torus is `[1, 2, 1]`, of S²
`[1, 0, 1]`; the persistence pairing of the worked example below;
`tests/reference.rs` compares against independently computed answers.

## Worked examples

**Torus** (min 0, saddles 1 and 2, max 3). Each saddle has two flow
lines to the minimum, the maximum two to each saddle, so every boundary
is 0 mod 2: `β = [1, 2, 1]`, all four bars essential, `χ = 0`.

```rust
use lau_morse_theory::*;

let torus = MorseFunction::height_torus();
let lines = [(1, 0), (1, 0), (2, 0), (2, 0), (3, 1), (3, 1), (3, 2), (3, 2)];
let complex = MorseSmaleComplex::from_flow_lines(2, &torus.critical_points, &lines).unwrap();

let betti = BoundaryMatrix::from_complex(&complex).betti_numbers_z2().unwrap();
assert_eq!(betti, vec![1, 2, 1]);

let result = verify_morse_inequalities(&torus, &BettiNumbers::new(betti));
assert!(result.weak_satisfied && result.strong_satisfied && result.euler_equality);
assert_eq!(result.euler_from_critical, 0);

let diagram = PersistenceDiagram::from_complex("torus", &complex).unwrap();
assert_eq!(diagram.num_essential(), 4);
```

**A wavy circle, by hand.** Minima `a` (value 0) and `c` (0.5), maxima
`b` (1) and `d` (2); each maximum flows to both minima, so
`∂b = ∂d = a + c`. In value order `a, c, b, d`: `b` kills the younger
component `c` (bar `[0.5, 1)`), `∂d` reduces to 0 so `d` is born as the
loop (essential, degree 1), and `a` is the essential component. Counts
`μ = [2, 2]`, Betti `[1, 1]`.

```rust
use lau_morse_theory::*;
use nalgebra::DVector;

let p = |x: f64, i, v| CriticalPoint::new(DVector::from_vec(vec![x]), i, v);
let pts = vec![p(0.0, 0, 0.0), p(2.0, 0, 0.5), p(1.0, 1, 1.0), p(3.0, 1, 2.0)];
let c = MorseSmaleComplex::from_flow_lines(1, &pts, &[(2, 0), (2, 1), (3, 0), (3, 1)]).unwrap();
assert_eq!(BoundaryMatrix::from_complex(&c).betti_numbers_z2(), Some(vec![1, 1]));

let d = PersistenceDiagram::from_complex("circle", &c).unwrap();
let finite: Vec<_> = d.bars.iter().filter(|b| b.is_finite()).collect();
assert_eq!(finite.len(), 1);
assert_eq!((finite[0].birth, finite[0].death), (0.5, Some(1.0)));
assert_eq!(finite[0].death_index, Some(1)); // a Morse index, not a list position
assert_eq!(d.betti_numbers(), vec![1, 1]);

// The strong inequality at k = 1: (mu_1 - mu_0) >= (b_1 - b_0), i.e. 0 >= 0.
assert_eq!(strong_morse_inequality(&[2, 2], &[1, 1], 1), (0, 0, true));
```

**Morse lemma, exact on a quadratic.** `f = −x² + y²` (Hessian
`diag(−2, 2)`, index 1): `f(0.3, 0.4) = 0.07` is recovered from Morse
coordinates.

```rust
use lau_morse_theory::*;
use nalgebra::{DMatrix, DVector};

let h = DMatrix::from_row_slice(2, 2, &[-2.0, 0.0, 0.0, 2.0]);
let p = CriticalPoint::with_hessian(DVector::zeros(2), 1, 0.0, h);
assert!(p.is_non_degenerate() && p.is_saddle());
let m = MorseLemmaResult::apply(&p).unwrap();
let y = m.to_morse_coordinates(&DVector::from_vec(vec![0.3, 0.4]));
assert!((m.canonical_form(&y) - 0.07).abs() < 1e-12);
```

## API guide

All modules are re-exported at the crate root. Nothing in the library
panics; failure is `Option`/`Result`, NaN, or a `false` flag, as listed.

| Item | Behaviour / failure mode |
|---|---|
| `CriticalPoint::new(position: DVector<f64>, index: usize, value: f64)`, `with_hessian(.., hessian: DMatrix<f64>)` | no validation |
| `is_non_degenerate() -> bool` | `false` without a finite symmetric Hessian |
| `compute_index_from_hessian(&DMatrix<f64>) -> Option<usize>`, `nullity() -> Option<usize>` | `None` unless finite, square, symmetric (tol `1e-9` relative); eigenvalue zero threshold `1e-10` |
| `is_minimum / is_maximum / is_saddle` | maximum means `index == position.len()` |
| `MorseFunction::new(name, dim, eval, grad, hessian)` (fn pointers), `from_critical_points(name, dim, Vec<CriticalPoint>)`, `MorseFunctionBuilder` | — |
| `evaluate / gradient / hessian_at -> Option<_>` | `None` if that pointer is absent |
| `count_by_index() -> Vec<usize>` | empty if no points or an index > `MAX_INDEX` |
| `mu_k(k)`, `total_critical_points()`, `is_morse()` (non-empty and all non-degenerate) | — |
| `height_s1()`, `height_s2()`, `height_torus()`, `standard(dim)` | reference functions with diagonal Hessians; `standard` caps `dim` at 1024 |
| `verify_morse_inequalities(&MorseFunction, &BettiNumbers) -> MorseInequalityResult` | per-k results plus `weak_satisfied`, `strong_satisfied`, `euler_equality` |
| `strong_morse_inequality(mu: &[usize], betti: &[usize], k: usize) -> (i64, i64, bool)` | missing entries are 0 |
| `morse_polynomial(&[usize])`, `poincare_polynomial(&[usize]) -> Vec<(usize, usize)>` | non-zero `(k, coefficient)` pairs |
| `MorseSmaleComplex::from_flow_lines(dimension, &[CriticalPoint], &[(usize, usize)]) -> Option<Self>` | refusals listed in Theory; also > `MAX_CELLS = 4096` points, non-finite values |
| `MorseSmaleComplex::from_critical_points(dimension, &[CriticalPoint]) -> Option<Self>` | `None` when two indices are adjacent |
| `cells_of_dimension`, `cell_counts`, `euler_characteristic`, `num_flow_lines`, `boundary(k)` | `cell.vertices` is always empty |
| `BoundaryMatrix::from_complex(&complex)`, `.betti_numbers_z2() -> Option<Vec<usize>>` | `None` unless a Z/2 chain complex |
| `PersistenceDiagram::from_complex(name, &complex) -> Option<Self>` | `None` if not a chain complex, non-finite values, or a line runs upward in the filtration |
| `PersistenceDiagram::from_morse_function(&f) -> Option<Self>` | `None` when indices are adjacent |
| `bars_of_dimension`, `num_essential`, `max_finite_persistence() -> Option<f64>`, `betti_numbers()` (`[0]` if empty) | — |
| `PersistenceBar::{persistence() -> Option<f64>, is_essential, is_finite}` | `None` for essential bars |
| `MorseLemmaResult::apply(&CriticalPoint) -> Result<Self, String>` | errors listed in Theory |
| `canonical_form(&y)`, `to_morse_coordinates(&x)` | NaN on wrong length |
| `LocalMorseData::from_critical_point`, `StableManifold::new(&cp, n)` | `None` if index > n; record dimensions only |
| `HandlebodyDecomposition::from_morse_function(&f)`, `handle_counts`, `sublevel_set(value)`, `euler_characteristic` | `handle_counts` empty above `MAX_INDEX` |
| `GradientFlowIntegrator::new(step, max_steps, tol)`, `.integrate(&x0, grad) -> Vec<DVector<f64>>`, `.flow_to_critical(..) -> Option<usize>` | forward Euler, no step control; `None` if not at rest |
| `interpolate_flow_line(&a, &b, steps) -> Option<FlowLine>` | straight segment, not a flow; `None` for `steps` 0 or > 10⁶ |
| `FlowLine::{length, interpolate(t)}` | NaN for `t ∉ [0, 1]` or mismatched lengths |
| `Manifold::{new, named, sphere, torus, euclidean, euler_characteristic(&[usize])}`, `BettiNumbers` | labels; no topology computed |
| `AgentStateSpace::{nearest_critical_point, nearest_minimum, classify_region, transition_toward, count_barrier_crossings, gradient_descent_trajectory}` | nearest-point (Euclidean) heuristics; `None` without a current state |

Costs: `betti_numbers_z2` and persistence are O(c³) worst case for `c`
cells (dense Z/2 elimination with `BTreeSet` columns); `from_flow_lines`
is O(L·c) for `L` lines.

## Honest limitations

- Critical points and flow lines are inputs. Nothing finds them, and
  nothing checks that the flow lines you list are the true ones.
- Coefficients Z/2 only: orientation signs are ignored, so torsion (e.g.
  ℝP²'s `H₁ = Z/2`) is not distinguished from free homology.
- Dense matrices: at most 4096 cells.
- `MorseLemmaResult` is the quadratic (linear-coordinate) part only.
- `StableManifold`/`UnstableManifold` store dimensions; their
  `boundary_points` are never filled.
- Function pointers (`fn`), not closures, and they are skipped by serde.

## Not this? Look next

- **Homology of a simplicial complex or network?** Use
  [lau-algebraic-topology](https://github.com/SuperInstance/lau-algebraic-topology)
  — it takes simplices; this crate takes critical points and flow lines.
- **Harmonic forms / Hodge star / torus Betti numbers `C(n, k)` in
  closed form?** Use
  [lau-hodge-theory](https://github.com/SuperInstance/lau-hodge-theory).
- **Smooth manifolds, degree theory, Stokes?** Use
  [lau-differential-topology](https://github.com/SuperInstance/lau-differential-topology).
- **Symplectic/Floer flavour (action functionals, Floer homology)?** See
  [lau-symplectic-topology](https://github.com/SuperInstance/lau-symplectic-topology).
- **Persistent homology of point clouds?** Use a TDA library (Ripser,
  GUDHI); this crate has no Vietoris–Rips construction.

## Goes with

- Recipe — homology from a sampled landscape: find critical points with
  your own optimiser/Newton solver → `CriticalPoint::with_hessian`
  (`DVector<f64>`, `DMatrix<f64>`) → `compute_index_from_hessian`
  (`Option<usize>`) → trace saddle-to-extremum flow lines (e.g. with
  `GradientFlowIntegrator::integrate`) → list them as `(usize, usize)`
  pairs → `MorseSmaleComplex::from_flow_lines` →
  `betti_numbers_z2` (`Vec<usize>`) and `PersistenceDiagram` (bars as
  `f64` birth/death values).
- Cross-check: torus Betti numbers `[1, 2, 1]` here equal
  `HodgeSpectralSequence::new(2)?.total_cohomology()` in
  [lau-hodge-theory](https://github.com/SuperInstance/lau-hodge-theory);
  and simplicial homology of a triangulated torus in
  [lau-algebraic-topology](https://github.com/SuperInstance/lau-algebraic-topology)
  must agree.
- Arriving from lau-hodge-theory for Betti numbers of something other
  than a torus? Start with `from_flow_lines` above.
- Map: synergy `INTERCONNECTIONS.md` (SuperInstance estate catalog).

## Help improve / expand

- **Integer coefficients.** Add signed flow-line counts and a Smith
  normal form in `src/morse_smale.rs`. Pin: ℝP² (one cell per index 0,1,2,
  boundary `∂e₂ = 2e₁`) gives `H₁ = Z/2`, while the current Z/2 code gives
  `β = [1, 1, 1]`. Done: new test green.
- **Typed errors.** `MorseLemmaResult::apply` returns `Result<_, String>`;
  add an error enum (additive `try_apply`). Done: one test per variant.
- **Persistence stability check.** Property test in `tests/`: perturbing
  values by ε moves each finite bar endpoint by at most ε (bottleneck
  stability) on random 1-D examples.

## References

- Milnor, J. (1963). *Morse Theory*. Annals of Mathematics Studies 51,
  Princeton University Press.
- Matsumoto, Y. (2002). *An Introduction to Morse Theory*. AMS
  Translations of Mathematical Monographs 208.
- Banyaga, A. & Hurtubise, D. (2004). *Lectures on Morse Homology*.
  Kluwer. (Morse complex, ∂∂ = 0, Morse–Smale condition.)
- Edelsbrunner, H. & Harer, J. (2010). *Computational Topology: An
  Introduction*. AMS. (Persistence by column reduction.)

MIT. Dependencies: `nalgebra`, `serde`.
