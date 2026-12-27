# Changelog

## 0.2.1

Documentation corrections (behaviour unchanged), each pinned in
`tests/textbook_invariants.rs`:

- `strong_morse_inequality`: the sum is `μ_k − μ_{k−1} + … ± μ_0` (the doc
  said `μ_0 − μ_1 + …`, which has the opposite sign for odd k).
- `PersistenceBar::persistence` is `None` for essential bars (doc said infinity).
- `birth_index` / `death_index` are Morse indices, not list positions.
- The persistence module does not use Reeb graphs.
- `AgentStateSpace::classify_region` is the index of the nearest critical
  point, not stable-manifold membership.
- `Manifold` stores a dimension and a name only (doc claimed charts).
- README rewritten as a textbook chapter and used as the crate docs
  (doctests); `#![warn(missing_docs)]`; Cargo metadata completed; unused
  `num-traits` dependency removed; `rust-version = "1.87"`.

## 0.2.0

### Fixed
- Betti numbers of the torus came out as [0, 1, 1] and persistence as [0, 0, 1].
- Two identical critical points can no longer both carry flow lines.
- Flow lines were invented between every pair of adjacent index.
- Strong Morse inequalities had the wrong signs.
- The Morse lemma coordinates did not reproduce the function.
- `height_s1` had its minimum above its maximum.
- A critical point without a Hessian counted as non-degenerate.
- `flow_to_critical` answered even when the flow had not come to rest.

### Changed
- `MorseSmaleComplex::from_flow_lines` is new; `from_critical_points` returns
  `None` when flow lines could exist. `PersistenceDiagram::from_complex` is new;
  `from_morse_function` returns `Option`.
- `betti_numbers_z2`, `compute_index_from_hessian`, `nullity`,
  `StableManifold::new`, `LocalMorseData::from_critical_point` and
  `interpolate_flow_line` return `Option`.
- `MorseLemmaResult::apply` needs a Hessian that matches the index.

### Removed
- `cancel_handle_pairs` cancelled any two handles of adjacent index.
- `ReebGraph` cannot be found from critical points alone.
- `is_transverse` only compared indices.
