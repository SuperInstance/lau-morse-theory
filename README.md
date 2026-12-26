# lau-morse-theory

**The combinatorial side of Morse theory only: you give the critical points and flow lines; the crate does not find them on a manifold.**

A Morse function tells you the shape of a space by counting where it's flat. Every peak, valley, and saddle point is a critical point, and the *index* of each one tells you what dimension of "handle" to glue on.

Like a hermit crab surveying the ocean floor — every bump and depression tells it something about the terrain ahead.

## The math in 60 seconds

A **Morse function** f: M → ℝ is a smooth function whose critical points are all non-degenerate (the Hessian is full-rank). At each critical point p, the **index** λ(p) is the number of negative eigenvalues of the Hessian.

- **Weak Morse inequalities:** cₖ ≥ bₖ
- **Strong Morse inequalities:** cₖ − cₖ₋₁ + ... ± c₀ ≥ bₖ − bₖ₋₁ + ... ± b₀
- **Morse complex:** flow lines between critical points of adjacent index give the boundary maps, and from them homology

Counting critical points alone does not give homology: the flow lines matter.

References: Milnor, *Morse Theory* (1963); Matsumoto, *An Introduction to Morse Theory* (2002)

## Quick start

```rust
use lau_morse_theory::*;

let torus = MorseFunction::height_torus(); // min, two saddles, max

// Each saddle has two flow lines down to the minimum and two from the maximum.
let lines = [(1, 0), (1, 0), (2, 0), (2, 0), (3, 1), (3, 1), (3, 2), (3, 2)];
let complex = MorseSmaleComplex::from_flow_lines(2, &torus.critical_points, &lines).unwrap();

let betti = BoundaryMatrix::from_complex(&complex).betti_numbers_z2().unwrap();
assert_eq!(betti, vec![1, 2, 1]);

let result = verify_morse_inequalities(&torus, &BettiNumbers::new(betti));
assert!(result.weak_satisfied && result.strong_satisfied);

let diagram = PersistenceDiagram::from_complex("torus", &complex).unwrap();
assert_eq!(diagram.num_essential(), 4);
```

## Key types

| Type | What it is |
|------|-----------|
| `Manifold` | A dimension and a name |
| `MorseFunction` | A list of critical points, optionally with the function, gradient and Hessian |
| `CriticalPoint` | Position, index, value and optional Hessian |
| `MorseLemmaResult` | Linear coordinates putting the quadratic part in normal form |
| `HandlebodyDecomposition` | One handle per critical point, in order of value |
| `GradientFlowIntegrator` | Fixed-step gradient descent |
| `MorseSmaleComplex` | Cells and the flow lines you list |
| `BoundaryMatrix` | Betti numbers over Z/2 |
| `PersistenceDiagram` | Birth-death pairs over Z/2 from a complex with values |
| `AgentStateSpace` | Agent states with the nearest critical point |

## Install

```toml
[dependencies]
lau-morse-theory = "0.2"
```

See crates.io for the published versions.

## Version history

See [CHANGELOG.md](CHANGELOG.md).

## Contributing

Found a bug? Have a cool application of Morse theory to agent systems? [Open an issue](https://github.com/SuperInstance/lau-morse-theory/issues) or send a PR. We're especially interested in:

- Numerical stability improvements for Hessian computation
- New manifold types (projective spaces, Grassmannians)
- Visualization tools for gradient flows
- Applications to optimization landscapes in ML

## License

MIT
