//! Sublevel-set persistence over Z/2 of a Morse–Smale complex (standard
//! column reduction). There are no Reeb graphs here.

use crate::morse_function::MorseFunction;
use crate::morse_smale::{BoundaryMatrix, MorseSmaleComplex};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};

/// A persistence bar: interval [birth, death) for a topological feature.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistenceBar {
    /// Dimension of the feature (homology degree).
    pub dimension: usize,
    /// Birth value (function value where feature appears).
    pub birth: f64,
    /// Death value (function value where feature disappears). None = infinite persistence.
    pub death: Option<f64>,
    /// Morse index of the critical point that creates the feature (equal to
    /// `dimension`). Not a position in the critical point list.
    pub birth_index: usize,
    /// Morse index of the critical point that kills it (`dimension + 1`), or
    /// `None` for an essential feature.
    pub death_index: Option<usize>,
}

impl PersistenceBar {
    /// `death - birth`; `None` (not infinity) for an essential feature.
    pub fn persistence(&self) -> Option<f64> {
        self.death.map(|d| d - self.birth)
    }

    /// Is this an essential feature (infinite persistence)?
    pub fn is_essential(&self) -> bool {
        self.death.is_none()
    }

    /// Is this a non-essential feature with finite persistence?
    pub fn is_finite(&self) -> bool {
        self.death.is_some()
    }
}

/// A persistence diagram: collection of persistence bars.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersistenceDiagram {
    /// Name of the function.
    pub function_name: String,
    /// Persistence bars.
    pub bars: Vec<PersistenceBar>,
}

impl PersistenceDiagram {
    /// Persistence over Z/2 of the sublevel filtration of a complex, by the
    /// standard column reduction. `birth_index` and `death_index` are the
    /// Morse indices of the paired critical points. Ties in value are broken by
    /// dimension (faces first). `None` if the complex is not a chain
    /// complex or a line runs upwards.
    pub fn from_complex(name: &str, complex: &MorseSmaleComplex) -> Option<Self> {
        let boundary = BoundaryMatrix::from_complex(complex).columns()?;
        let values: Vec<f64> = complex
            .cells
            .iter()
            .map(|c| c.critical_point.value)
            .collect();
        let dims: Vec<usize> = complex.cells.iter().map(|c| c.dimension).collect();
        if values.iter().any(|v| !v.is_finite()) {
            return None;
        }
        // Cells in order of value, faces first.
        let mut order: Vec<usize> = (0..values.len()).collect();
        order.sort_by(|&a, &b| values[a].total_cmp(&values[b]).then(dims[a].cmp(&dims[b])));
        let mut place = vec![0; order.len()];
        for (p, &c) in order.iter().enumerate() {
            place[c] = p;
        }

        let mut pivots: HashMap<usize, BTreeSet<usize>> = HashMap::new();
        let mut paired = vec![false; order.len()];
        let mut bars = Vec::new();
        for (p, &cell) in order.iter().enumerate() {
            let mut column: BTreeSet<usize> = boundary[cell].iter().map(|&t| place[t]).collect();
            if column.iter().any(|&q| q > p) {
                return None;
            }
            while let Some(&low) = column.last() {
                match pivots.get(&low) {
                    Some(other) => column = &column ^ other,
                    None => {
                        pivots.insert(low, column);
                        let born = order[low];
                        paired[low] = true;
                        paired[p] = true;
                        bars.push(PersistenceBar {
                            dimension: dims[born],
                            birth: values[born],
                            death: Some(values[cell]),
                            birth_index: dims[born],
                            death_index: Some(dims[cell]),
                        });
                        break;
                    }
                }
            }
        }
        for (p, &cell) in order.iter().enumerate() {
            if !paired[p] {
                bars.push(PersistenceBar {
                    dimension: dims[cell],
                    birth: values[cell],
                    death: None,
                    birth_index: dims[cell],
                    death_index: None,
                });
            }
        }

        Some(PersistenceDiagram {
            function_name: name.to_string(),
            bars,
        })
    }

    /// Critical points alone do not say which cells cancel, so this succeeds
    /// only when no two indices differ by one. Otherwise use
    /// [`Self::from_complex`].
    pub fn from_morse_function(f: &MorseFunction) -> Option<Self> {
        let complex = MorseSmaleComplex::from_critical_points(f.dimension, &f.critical_points)?;
        Self::from_complex(&f.name, &complex)
    }

    /// Bars of homological degree `dim`.
    pub fn bars_of_dimension(&self, dim: usize) -> Vec<&PersistenceBar> {
        self.bars.iter().filter(|b| b.dimension == dim).collect()
    }

    /// Number of essential features.
    pub fn num_essential(&self) -> usize {
        self.bars.iter().filter(|b| b.is_essential()).count()
    }

    /// Maximum finite persistence value.
    pub fn max_finite_persistence(&self) -> Option<f64> {
        self.bars
            .iter()
            .filter_map(|b| b.persistence())
            .max_by(f64::total_cmp)
    }

    /// Essential bars per degree. For an empty diagram this is `[0]`.
    pub fn betti_numbers(&self) -> Vec<usize> {
        let max_dim = self.bars.iter().map(|b| b.dimension).max().unwrap_or(0);
        (0..=max_dim)
            .map(|k| {
                self.bars
                    .iter()
                    .filter(|b| b.dimension == k && b.is_essential())
                    .count()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_persistence_s1() {
        let f = MorseFunction::height_s1();
        // The two arcs from the maximum to the minimum have to be given.
        let complex =
            MorseSmaleComplex::from_flow_lines(1, &f.critical_points, &[(1, 0), (1, 0)]).unwrap();
        let pd = PersistenceDiagram::from_complex(&f.name, &complex).unwrap();
        // S^1 has 1 essential H_0 feature and 1 essential H_1 feature
        assert_eq!(pd.num_essential(), 2);
    }

    #[test]
    fn test_persistence_s2() {
        let f = MorseFunction::height_s2();
        let pd = PersistenceDiagram::from_morse_function(&f).unwrap();
        // S^2: min (index 0) and max (index 2), both essential
        assert_eq!(pd.num_essential(), 2);
    }

    #[test]
    fn test_persistence_bars() {
        let bar = PersistenceBar {
            dimension: 0,
            birth: 0.0,
            death: Some(1.0),
            birth_index: 0,
            death_index: Some(1),
        };
        assert!(!bar.is_essential());
        assert!(bar.is_finite());
        assert_eq!(bar.persistence(), Some(1.0));
    }

    #[test]
    fn test_essential_bar() {
        let bar = PersistenceBar {
            dimension: 0,
            birth: 0.0,
            death: None,
            birth_index: 0,
            death_index: None,
        };
        assert!(bar.is_essential());
        assert!(!bar.is_finite());
        assert_eq!(bar.persistence(), None);
    }

    #[test]
    fn test_betti_from_persistence_s2() {
        let f = MorseFunction::height_s2();
        let pd = PersistenceDiagram::from_morse_function(&f).unwrap();
        let betti = pd.betti_numbers();
        assert!(!betti.is_empty());
        assert_eq!(betti[0], 1);
    }

    #[test]
    fn test_persistence_diagram_dimension_filter() {
        let f = MorseFunction::height_torus();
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
        let pd = PersistenceDiagram::from_complex(&f.name, &complex).unwrap();
        let dim0 = pd.bars_of_dimension(0);
        assert!(!dim0.is_empty());
    }
}
