//! Morse-Smale complexes from transverse gradient flows.

use crate::critical_point::CriticalPoint;
use crate::gradient_flow::FlowLine;
use crate::morse_function::MAX_INDEX;
use nalgebra::DVector;
use serde::{Deserialize, Serialize};

/// A Morse-Smale complex cell, dual to the stable/unstable manifold decomposition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorseSmaleCell {
    /// The critical point this cell is associated with.
    pub critical_point: CriticalPoint,
    /// Dimension of the cell.
    pub dimension: usize,
    /// Always empty: reserved, never filled by this crate.
    pub vertices: Vec<DVector<f64>>,
}

/// A Morse-Smale complex.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorseSmaleComplex {
    /// Dimension of the manifold.
    pub dimension: usize,
    /// Cells of the complex, one per critical point.
    pub cells: Vec<MorseSmaleCell>,
    /// Flow lines connecting critical points of adjacent index.
    pub flow_lines: Vec<FlowLine>,
}

/// Largest number of cells accepted (the boundary matrix is dense).
pub const MAX_CELLS: usize = 4096;

impl MorseSmaleComplex {
    /// The complex of these critical points and flow lines. A line (i, j) runs
    /// from point i down to point j, whose index is one less; list a line once
    /// per time it occurs. `None` if a line breaks that, or if the boundary of
    /// a boundary is not zero, or a line ends at a point that repeats an earlier
    /// one exactly (same index, value and position).
    pub fn from_flow_lines(
        dimension: usize,
        critical_points: &[CriticalPoint],
        lines: &[(usize, usize)],
    ) -> Option<Self> {
        if critical_points.len() > MAX_CELLS
            || critical_points
                .iter()
                .any(|c| c.index > MAX_INDEX || !c.value.is_finite())
        {
            return None;
        }
        let cells = critical_points
            .iter()
            .map(|cp| MorseSmaleCell {
                dimension: cp.index,
                critical_point: cp.clone(),
                vertices: Vec::new(),
            })
            .collect();
        let mut flow_lines = Vec::new();
        for &(i, j) in lines {
            let (high, low) = (critical_points.get(i)?, critical_points.get(j)?);
            if high.index != low.index + 1 || high.value <= low.value {
                return None;
            }
            // Lines are booked by the point, so it must be the only one like it.
            let repeats = |n: usize| {
                let p = &critical_points[n];
                critical_points[..n]
                    .iter()
                    .any(|c| c.index == p.index && c.value == p.value && c.position == p.position)
            };
            if repeats(i) || repeats(j) {
                return None;
            }
            flow_lines.push(FlowLine::new(
                high.clone(),
                low.clone(),
                vec![high.position.clone(), low.position.clone()],
            ));
        }
        let complex = MorseSmaleComplex {
            dimension,
            cells,
            flow_lines,
        };
        BoundaryMatrix::from_complex(&complex).betti_numbers_z2()?;
        Some(complex)
    }

    /// Flow lines cannot be found from critical points alone, so this succeeds
    /// only when no two indices differ by one and there can be none.
    pub fn from_critical_points(
        dimension: usize,
        critical_points: &[CriticalPoint],
    ) -> Option<Self> {
        let indices: std::collections::HashSet<usize> =
            critical_points.iter().map(|c| c.index).collect();
        if indices
            .iter()
            .any(|&i| i.checked_add(1).is_some_and(|j| indices.contains(&j)))
        {
            return None;
        }
        Self::from_flow_lines(dimension, critical_points, &[])
    }

    /// The cells whose critical point has index `dim`.
    pub fn cells_of_dimension(&self, dim: usize) -> Vec<&MorseSmaleCell> {
        self.cells.iter().filter(|c| c.dimension == dim).collect()
    }

    /// Cells of each dimension; empty above [`MAX_INDEX`].
    pub fn cell_counts(&self) -> Vec<usize> {
        match self.cells.iter().map(|c| c.dimension).max() {
            Some(max) if max <= MAX_INDEX => (0..=max)
                .map(|d| self.cells_of_dimension(d).len())
                .collect(),
            _ => Vec::new(),
        }
    }

    /// `sum (-1)^dim` over cells.
    pub fn euler_characteristic(&self) -> i64 {
        self.cells
            .iter()
            .map(|c| if c.dimension % 2 == 0 { 1i64 } else { -1i64 })
            .sum()
    }

    /// Number of flow lines (with multiplicity).
    pub fn num_flow_lines(&self) -> usize {
        self.flow_lines.len()
    }

    /// The cell a flow line starts or ends at.
    fn cell_at(&self, cp: &CriticalPoint) -> Option<usize> {
        self.cells.iter().position(|c| {
            c.dimension == cp.index
                && c.critical_point.value == cp.value
                && c.critical_point.position == cp.position
        })
    }

    /// For each k-cell, the (k-1)-cells its flow lines reach, one entry a line.
    pub fn boundary(&self, k: usize) -> Vec<Vec<usize>> {
        (0..self.cells.len())
            .filter(|&c| self.cells[c].dimension == k)
            .map(|c| {
                self.flow_lines
                    .iter()
                    .filter(|fl| self.cell_at(&fl.source) == Some(c))
                    .filter_map(|fl| self.cell_at(&fl.target))
                    .collect()
            })
            .collect()
    }
}

/// The Morse boundary operator as a dense integer matrix; reduced mod 2 for
/// homology.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundaryMatrix {
    /// `matrix[source][target]` counts flow lines.
    pub matrix: Vec<Vec<usize>>,
    /// `dimensions[c]` is the index of cell `c`.
    pub dimensions: Vec<usize>,
}

impl BoundaryMatrix {
    /// A line whose end is not a cell leaves the matrix empty, so that
    /// [`Self::betti_numbers_z2`] gives `None`.
    pub fn from_complex(complex: &MorseSmaleComplex) -> Self {
        let n = complex.cells.len().min(MAX_CELLS + 1);
        let mut matrix = vec![vec![0usize; n]; n];
        let dimensions: Vec<usize> = complex.cells.iter().map(|c| c.dimension).collect();

        for fl in &complex.flow_lines {
            match (complex.cell_at(&fl.source), complex.cell_at(&fl.target)) {
                (Some(s), Some(t)) if s < n && t < n => matrix[s][t] += 1,
                _ => {
                    matrix.clear();
                    break;
                }
            }
        }

        BoundaryMatrix { matrix, dimensions }
    }

    /// The boundary of each cell over Z/2, as a sorted list of cells. `None`
    /// unless this is a chain complex: square, entries only one dimension
    /// down, and boundary of boundary zero.
    pub(crate) fn columns(&self) -> Option<Vec<std::collections::BTreeSet<usize>>> {
        let n = self.dimensions.len();
        if n > MAX_CELLS
            || self.matrix.len() != n
            || self.matrix.iter().any(|row| row.len() != n)
            || self.dimensions.iter().any(|&d| d > MAX_INDEX)
        {
            return None;
        }
        let mut columns = vec![std::collections::BTreeSet::new(); n];
        for (s, row) in self.matrix.iter().enumerate() {
            for (t, &count) in row.iter().enumerate() {
                if count != 0 {
                    if self.dimensions[s] != self.dimensions[t] + 1 {
                        return None;
                    }
                    if count % 2 == 1 {
                        columns[s].insert(t);
                    }
                }
            }
        }
        for column in &columns {
            let mut twice = std::collections::BTreeSet::new();
            for &t in column {
                for &u in &columns[t] {
                    if !twice.remove(&u) {
                        twice.insert(u);
                    }
                }
            }
            if !twice.is_empty() {
                return None;
            }
        }
        Some(columns)
    }

    /// Betti numbers over Z/2: cells in degree k, less the ranks of the
    /// boundary maps out of degrees k and k+1. `None` if not a chain complex.
    pub fn betti_numbers_z2(&self) -> Option<Vec<usize>> {
        let columns = self.columns()?;
        let Some(&max_dim) = self.dimensions.iter().max() else {
            return Some(Vec::new());
        };
        // Gaussian elimination: one reduced column for each leading cell.
        let mut pivots = std::collections::HashMap::new();
        let mut betti = vec![0usize; max_dim + 1];
        for &d in &self.dimensions {
            betti[d] += 1;
        }
        for (s, column) in columns.into_iter().enumerate() {
            let mut column = column;
            while let Some(&low) = column.last() {
                match pivots.get(&low) {
                    Some(other) => column = &column ^ other,
                    None => {
                        pivots.insert(low, column);
                        let d = self.dimensions[s];
                        betti[d] -= 1;
                        betti[d - 1] -= 1;
                        break;
                    }
                }
            }
        }
        Some(betti)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_morse_smale_s1() {
        let cps = vec![
            CriticalPoint::new(DVector::from_vec(vec![0.0]), 0, -1.0),
            CriticalPoint::new(DVector::from_vec(vec![1.0]), 1, 1.0),
        ];
        let ms = MorseSmaleComplex::from_flow_lines(1, &cps, &[(1, 0), (1, 0)]).unwrap();
        assert_eq!(ms.cells.len(), 2);
        assert_eq!(ms.cell_counts(), vec![1, 1]);
        assert_eq!(ms.euler_characteristic(), 0);
    }

    #[test]
    fn test_morse_smale_s2() {
        let cps = vec![
            CriticalPoint::new(DVector::zeros(2), 0, -1.0),
            CriticalPoint::new(DVector::from_vec(vec![1.0, 1.0]), 2, 1.0),
        ];
        let ms = MorseSmaleComplex::from_critical_points(2, &cps).unwrap();
        assert_eq!(ms.cells.len(), 2);
        assert_eq!(ms.euler_characteristic(), 1 + 1); // 2
    }

    #[test]
    fn test_morse_smale_torus() {
        let cps = vec![
            CriticalPoint::new(DVector::from_vec(vec![0.0, 0.0]), 0, 0.0),
            CriticalPoint::new(DVector::from_vec(vec![1.0, 0.0]), 1, 1.0),
            CriticalPoint::new(DVector::from_vec(vec![0.0, 1.0]), 1, 1.5),
            CriticalPoint::new(DVector::from_vec(vec![1.0, 1.0]), 2, 2.0),
        ];
        let ms = MorseSmaleComplex::from_flow_lines(
            2,
            &cps,
            &[
                (1, 0),
                (1, 0),
                (2, 0),
                (2, 0),
                (3, 1),
                (3, 1),
                (3, 2),
                (3, 2),
            ],
        )
        .unwrap();
        assert_eq!(ms.cells.len(), 4);
        assert_eq!(ms.cell_counts(), vec![1, 2, 1]);
        assert_eq!(ms.euler_characteristic(), 0);
    }

    #[test]
    fn test_flow_lines_adjacent_index() {
        let cps = vec![
            CriticalPoint::new(DVector::zeros(2), 0, 0.0),
            CriticalPoint::new(DVector::from_vec(vec![1.0, 0.0]), 1, 1.0),
            CriticalPoint::new(DVector::from_vec(vec![2.0, 2.0]), 2, 3.0),
        ];
        // Which lines exist cannot be told from the points alone.
        assert!(MorseSmaleComplex::from_critical_points(2, &cps).is_none());
        let ms = MorseSmaleComplex::from_flow_lines(2, &cps, &[(1, 0), (1, 0)]).unwrap();
        assert_eq!(ms.num_flow_lines(), 2);
    }

    #[test]
    fn test_boundary_matrix() {
        let cps = vec![
            CriticalPoint::new(DVector::from_vec(vec![0.0]), 0, 0.0),
            CriticalPoint::new(DVector::from_vec(vec![1.0]), 1, 1.0),
        ];
        let ms = MorseSmaleComplex::from_flow_lines(1, &cps, &[(1, 0)]).unwrap();
        let bm = BoundaryMatrix::from_complex(&ms);
        assert_eq!(bm.dimensions, vec![0, 1]);
    }

    #[test]
    fn test_betti_z2_simple() {
        // A single point
        let cps = vec![CriticalPoint::new(DVector::zeros(1), 0, 0.0)];
        let ms = MorseSmaleComplex::from_critical_points(1, &cps).unwrap();
        let bm = BoundaryMatrix::from_complex(&ms);
        let betti = bm.betti_numbers_z2().unwrap();
        assert_eq!(betti[0], 1);
    }
}
