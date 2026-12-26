# Changelog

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
