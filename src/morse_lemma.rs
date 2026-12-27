//! Morse lemma: near a non-degenerate critical point, coordinates exist
//! such that f = f(p) - x1^2 - ... - xλ^2 + x_{λ+1}^2 + ... + x_n^2.

use crate::critical_point::{symmetric_eigen, CriticalPoint};
use nalgebra::{DMatrix, DVector};

/// Result of applying the Morse lemma at a critical point.
#[derive(Debug, Clone)]
pub struct MorseLemmaResult {
    /// The critical point.
    pub critical_point: CriticalPoint,
    /// The Morse index (number of negative terms).
    pub index: usize,
    /// The function value at the critical point.
    pub critical_value: f64,
    /// The transformation matrix to Morse coordinates.
    pub coordinate_transform: DMatrix<f64>,
}

impl MorseLemmaResult {
    /// Linear coordinates in which the second-order part of the function is
    /// -y1^2 - ... + ... yn^2. Exact for quadratic functions; the Morse lemma's
    /// non-linear change of coordinates is not computed.
    pub fn apply(cp: &CriticalPoint) -> Result<Self, String> {
        let n = cp.ambient_dimension();
        let eigen = cp
            .hessian
            .as_ref()
            .filter(|h| h.nrows() == n)
            .and_then(symmetric_eigen)
            .ok_or("A finite symmetric Hessian of the right size is needed")?;
        let d = &eigen.eigenvalues;
        if d.iter().any(|&e| e.abs() <= 1e-10) {
            return Err("Critical point is degenerate; Morse lemma does not apply".to_string());
        }
        let negative = d.iter().filter(|&&e| e < 0.0).count();
        if negative != cp.index {
            return Err(format!(
                "Index {} does not match the Hessian, which has index {}",
                cp.index, negative
            ));
        }
        // Negative directions first; f - c = sum d_i z_i^2 / 2.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| d[a].total_cmp(&d[b]));
        let transform = DMatrix::from_fn(n, n, |row, col| {
            let i = order[row];
            (d[i].abs() / 2.0).sqrt() * eigen.eigenvectors[(col, i)]
        });
        Ok(Self {
            critical_point: cp.clone(),
            index: cp.index,
            critical_value: cp.value,
            coordinate_transform: transform,
        })
    }

    /// `f(p) - y_1^2 - ... - y_index^2 + ... + y_n^2`. NaN if `y` has the
    /// wrong length.
    pub fn canonical_form(&self, y: &DVector<f64>) -> f64 {
        if y.len() != self.critical_point.ambient_dimension() {
            return f64::NAN;
        }
        let mut result = self.critical_value;
        for i in 0..y.len() {
            if i < self.index {
                result -= y[i] * y[i];
            } else {
                result += y[i] * y[i];
            }
        }
        result
    }

    /// `T (x - p)`: Morse coordinates of `x`. All NaN if `x` has the wrong
    /// length.
    pub fn to_morse_coordinates(&self, x: &DVector<f64>) -> DVector<f64> {
        let n = self.critical_point.ambient_dimension();
        if x.len() != n {
            return DVector::from_element(n, f64::NAN);
        }
        &self.coordinate_transform * (x - &self.critical_point.position)
    }
}

/// Dimensions of the local ascending and descending disks at a critical point.
#[derive(Debug, Clone)]
pub struct LocalMorseData {
    /// The ascending disk dimension (n - index).
    pub ascending_dimension: usize,
    /// The descending disk dimension (index).
    pub descending_dimension: usize,
    /// The Morse index.
    pub index: usize,
    /// The ambient dimension.
    pub ambient_dimension: usize,
}

impl LocalMorseData {
    /// `None` if the index exceeds the dimension.
    pub fn from_critical_point(cp: &CriticalPoint) -> Option<Self> {
        let n = cp.ambient_dimension();
        Some(Self {
            ascending_dimension: n.checked_sub(cp.index)?,
            descending_dimension: cp.index,
            index: cp.index,
            ambient_dimension: n,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_morse_lemma_minimum() {
        // Minimum: Hessian positive definite, index 0
        let h = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 3.0]);
        let cp = CriticalPoint::with_hessian(DVector::zeros(2), 0, 5.0, h);
        let result = MorseLemmaResult::apply(&cp).unwrap();
        assert_eq!(result.index, 0);
        assert_eq!(result.critical_value, 5.0);
    }

    #[test]
    fn test_morse_lemma_saddle() {
        // Saddle: index 1 in R^2
        let h = DMatrix::from_row_slice(2, 2, &[-1.0, 0.0, 0.0, 1.0]);
        let cp = CriticalPoint::with_hessian(DVector::zeros(2), 1, 0.0, h);
        let result = MorseLemmaResult::apply(&cp).unwrap();
        assert_eq!(result.index, 1);
    }

    #[test]
    fn test_morse_lemma_maximum() {
        // Maximum: Hessian negative definite, index 2 in R^2
        let h = DMatrix::from_row_slice(2, 2, &[-2.0, 0.0, 0.0, -3.0]);
        let cp = CriticalPoint::with_hessian(DVector::zeros(2), 2, 10.0, h);
        let result = MorseLemmaResult::apply(&cp).unwrap();
        assert_eq!(result.index, 2);
    }

    #[test]
    fn test_canonical_form_minimum() {
        let h = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, 2.0]);
        let cp = CriticalPoint::with_hessian(DVector::zeros(2), 0, 5.0, h);
        let result = MorseLemmaResult::apply(&cp).unwrap();
        // f(y) = 5 + y1^2 + y2^2
        let y = DVector::from_vec(vec![1.0, 2.0]);
        assert_eq!(result.canonical_form(&y), 5.0 + 1.0 + 4.0);
    }

    #[test]
    fn test_canonical_form_saddle() {
        let h = DMatrix::from_row_slice(2, 2, &[-2.0, 0.0, 0.0, 2.0]);
        let cp = CriticalPoint::with_hessian(DVector::zeros(2), 1, 0.0, h);
        let result = MorseLemmaResult::apply(&cp).unwrap();
        // f(y) = 0 - y1^2 + y2^2
        let y = DVector::from_vec(vec![3.0, 4.0]);
        assert_eq!(result.canonical_form(&y), 0.0 - 9.0 + 16.0);
    }

    #[test]
    fn test_degenerate_rejected() {
        let h = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 0.0]);
        let cp = CriticalPoint::with_hessian(DVector::zeros(2), 0, 0.0, h);
        assert!(MorseLemmaResult::apply(&cp).is_err());
    }

    #[test]
    fn test_local_morse_data() {
        let cp = CriticalPoint::new(DVector::zeros(3), 1, 0.0);
        let data = LocalMorseData::from_critical_point(&cp).unwrap();
        assert_eq!(data.ascending_dimension, 2);
        assert_eq!(data.descending_dimension, 1);
        assert_eq!(data.index, 1);
    }
}
