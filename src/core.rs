// Copyright (C) 2025-2026 Changkai Zhang.
//
// This file is part of Yuzuha library.
//
// Yuzuha is free software: you can redistribute it and/or modify it
// under the terms of the GNU General Public License as published
// by the Free Software Foundation, either version 3 of the License,
// or (at your option) any later version.
//
// Yuzuha is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Yuzuha. If not, see <https://www.gnu.org/licenses/>.

//! Core data structures for SU(2) representation theory
//!
//! This module provides fundamental types for working with SU(2) spins,
//! Clebsch-Gordan (CG) tensors, and tensor network contractions.

use crate::error::{Result, YuzuhaError};
use std::fmt;

/// Spin quantum number stored as a doubled integer (J = 2j)
///
/// Using doubled integers avoids floating-point arithmetic:
/// - j = 1/2 is represented as J = 1
/// - j = 1 is represented as J = 2
/// - j = 3/2 is represented as J = 3
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Spin(i32);

impl Spin {
    /// Create a new spin quantum number from a doubled integer
    ///
    /// # Arguments
    /// * `j_doubled` - The doubled spin value (2j)
    ///
    /// # Errors
    /// Returns an error if the value is negative
    pub fn new(j_doubled: i32) -> Result<Self> {
        if j_doubled < 0 {
            return Err(YuzuhaError::InvalidSpin(j_doubled));
        }
        Ok(Spin(j_doubled))
    }

    /// Get the doubled value (2j)
    #[inline]
    pub fn twice(&self) -> i32 {
        self.0
    }

    /// Get the floating-point value of j
    #[inline]
    pub fn value(&self) -> f64 {
        self.0 as f64 / 2.0
    }

    /// Get the dimension of this spin representation (2j + 1)
    #[inline]
    pub fn dimension(&self) -> usize {
        (self.0 + 1) as usize
    }

    /// Check if this is an integer spin (j is integer)
    #[inline]
    pub fn is_integer(&self) -> bool {
        self.0 % 2 == 0
    }

    /// Check if this is a half-integer spin (j is half-integer)
    #[inline]
    pub fn is_half_integer(&self) -> bool {
        self.0 % 2 == 1
    }
}

impl fmt::Display for Spin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 % 2 == 0 {
            write!(f, "{}", self.0 / 2)
        } else {
            write!(f, "{}/2", self.0)
        }
    }
}

/// Magnetic quantum number stored as a doubled integer (M = 2m)
///
/// For a given spin J, valid values are M ∈ {-J, -J+2, ..., J-2, J}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MagneticNumber(i32);

impl MagneticNumber {
    /// Create a new magnetic quantum number
    ///
    /// # Arguments
    /// * `m_doubled` - The doubled magnetic quantum number (2m)
    /// * `j` - The associated spin quantum number for validation
    ///
    /// # Errors
    /// Returns an error if m is out of range for the given j
    pub fn new(m_doubled: i32, j: Spin) -> Result<Self> {
        let j_val = j.twice();
        if m_doubled < -j_val || m_doubled > j_val || (m_doubled - j_val) % 2 != 0 {
            return Err(YuzuhaError::InvalidMagneticNumber {
                j: j_val,
                m: m_doubled,
            });
        }
        Ok(MagneticNumber(m_doubled))
    }

    /// Create without validation (use carefully!)
    #[inline]
    pub fn new_unchecked(m_doubled: i32) -> Self {
        MagneticNumber(m_doubled)
    }

    /// Get the doubled value (2m)
    #[inline]
    pub fn twice(&self) -> i32 {
        self.0
    }

    /// Get the floating-point value of m
    #[inline]
    pub fn value(&self) -> f64 {
        self.0 as f64 / 2.0
    }

    /// Negate the magnetic quantum number
    #[inline]
    pub fn negate(&self) -> Self {
        MagneticNumber(-self.0)
    }

    /// Convert to array index for a given spin
    /// Returns (M + J) / 2
    #[inline]
    pub fn to_index(&self, j: Spin) -> usize {
        ((self.0 + j.twice()) / 2) as usize
    }

    /// Create from array index for a given spin
    /// M = -J + 2*index
    #[inline]
    pub fn from_index(index: usize, j: Spin) -> Self {
        MagneticNumber(-j.twice() + 2 * index as i32)
    }
}

impl std::ops::Add for MagneticNumber {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        MagneticNumber(self.0 + rhs.0)
    }
}

impl fmt::Display for MagneticNumber {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 % 2 == 0 {
            write!(f, "{}", self.0 / 2)
        } else {
            write!(f, "{}/2", self.0)
        }
    }
}

/// Arrow direction for tensor edges
///
/// In tensor category theory:
/// - `Incoming` (+1): edge points into the tensor
/// - `Outgoing` (-1): edge points out of the tensor
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Direction {
    /// Incoming edge (arrow points in)
    Incoming,
    /// Outgoing edge (arrow points out)
    Outgoing,
}

impl Direction {
    /// Get the numerical sign (+1 or -1)
    #[inline]
    pub fn sign(&self) -> i32 {
        match self {
            Direction::Incoming => 1,
            Direction::Outgoing => -1,
        }
    }

    /// Flip the direction
    #[inline]
    pub fn flip(&self) -> Self {
        match self {
            Direction::Incoming => Direction::Outgoing,
            Direction::Outgoing => Direction::Incoming,
        }
    }

    /// Create from sign value
    ///
    /// # Errors
    /// Returns [`YuzuhaError::InvalidCGTSpec`] if `sign` is neither `+1` nor `-1`.
    pub fn from_sign(sign: i32) -> Result<Self> {
        match sign {
            1 => Ok(Direction::Incoming),
            -1 => Ok(Direction::Outgoing),
            _ => Err(YuzuhaError::InvalidCGTSpec(format!(
                "Invalid direction sign: {sign}"
            ))),
        }
    }

    /// Canonical arrow direction for `axis` in a `num_edges`-edge tensor:
    /// the first `num_edges - 1` edges are incoming, and the last is outgoing.
    #[inline]
    pub(crate) fn canonical(axis: usize, num_edges: usize) -> Self {
        if axis + 1 < num_edges {
            Direction::Incoming
        } else {
            Direction::Outgoing
        }
    }
}

impl fmt::Display for Direction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Direction::Incoming => write!(f, "→"),
            Direction::Outgoing => write!(f, "←"),
        }
    }
}

/// Edge of a tensor in the category-theoretic sense
///
/// Each edge has a spin quantum number and arrow direction.
/// Edges are identified by their position/index in the edge list.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Edge {
    /// Spin quantum number (doubled)
    pub j: Spin,
    /// Arrow direction
    pub dir: Direction,
}

impl Edge {
    /// Create a new edge
    pub fn new(j: Spin, dir: Direction) -> Self {
        Edge { j, dir }
    }

    /// Create with incoming direction
    pub fn incoming(j: Spin) -> Self {
        Self::new(j, Direction::Incoming)
    }

    /// Create with outgoing direction
    pub fn outgoing(j: Spin) -> Self {
        Self::new(j, Direction::Outgoing)
    }

    /// Flip the arrow direction
    pub fn with_flipped_direction(&self) -> Self {
        Edge {
            j: self.j,
            dir: self.dir.flip(),
        }
    }

    /// Get the dimension of this edge (2j+1)
    #[inline]
    pub fn dimension(&self) -> usize {
        self.j.dimension()
    }
}

impl fmt::Display for Edge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[j={}, {}]", self.j, self.dir)
    }
}

/// Clebsch-Gordan (CG) Specification
///
/// Represents the topology and outer multiplicity (OM) structure
/// for a tensor with multiple external edges.
///
/// CGSpec encompasses ALL valid OM configurations (alphas) for the
/// given external edge structure.
///
/// Uses the deterministic Condon-Shortley convention for CG coefficients.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CGSpec {
    /// Ordered external edges
    pub edges: Vec<Edge>,
    /// ALL valid internal spin configurations (OM basis)
    /// Each alpha is a vector of internal spins for a left-associative fusion tree
    pub alphas: Vec<Vec<Spin>>,
}

impl CGSpec {
    /// Create a new CG specification with given edges and OM configurations
    ///
    /// # Arguments
    /// * `edges` - External edges in fusion order
    /// * `alphas` - All valid OM configurations
    ///
    /// # Errors
    /// Returns [`YuzuhaError::InvalidCGTSpec`] if any entry in `alphas` does not
    /// have length `edges.len() - 2` (or `0` when `edges.len() < 3`).
    pub fn new(edges: Vec<Edge>, alphas: Vec<Vec<Spin>>) -> Result<Self> {
        let n = edges.len();
        let expected_alpha_len = if n >= 3 { n - 2 } else { 0 };

        for alpha in &alphas {
            if alpha.len() != expected_alpha_len {
                return Err(YuzuhaError::InvalidCGTSpec(format!(
                    "Expected {} internal spins for {} edges, got {}",
                    expected_alpha_len,
                    n,
                    alpha.len()
                )));
            }
        }

        Ok(CGSpec { edges, alphas })
    }

    /// Create from edges, automatically enumerating all valid OM configurations
    ///
    /// This is the primary constructor - it computes all valid fusion trees
    /// for the given external edges using the Condon-Shortley convention.
    ///
    /// # Errors
    ///
    /// Returns an error if the edge spins cannot satisfy SU(2) angular momentum
    /// conservation (i.e., cannot couple to total j=0). This can happen for:
    /// - An odd number of half-integer spins (their sum cannot be an integer)
    /// - Edge configurations that violate triangle inequalities
    pub fn from_edges(edges: Vec<Edge>) -> Result<Self> {
        let j_list: Vec<Spin> = edges.iter().map(|e| e.j).collect();
        let alphas = crate::builders::om_basis::enumerate_alpha(&j_list);

        if alphas.is_empty() {
            return Err(YuzuhaError::InvalidCGTSpec(format!(
                "Edge spins {:?} do not satisfy SU(2) angular momentum conservation. \
                     Cannot construct valid fusion tree coupling to j=0. \
                     Common causes: an odd number of half-integer spins or incompatible spin values.",
                j_list.iter().map(|j| format!("j={j}")).collect::<Vec<_>>()
            )));
        }

        Ok(CGSpec { edges, alphas })
    }

    /// Get the number of external edges
    #[inline]
    pub fn num_external(&self) -> usize {
        self.edges.len()
    }

    /// Get the orthonormal multiplicity dimension (number of valid OM configurations)
    #[inline]
    pub fn om_dimension(&self) -> usize {
        self.alphas.len()
    }

    /// Get the full tensor shape: [external_dims..., om_dim]
    pub fn shape(&self) -> Vec<usize> {
        let mut shape: Vec<usize> = self.edges.iter().map(|e| e.dimension()).collect();
        shape.push(self.om_dimension());
        shape
    }

    /// Get the spin of a specific edge by index
    ///
    /// # Errors
    /// Returns [`YuzuhaError::IndexOutOfBounds`] if `idx >= self.num_external()`.
    pub fn edge_spin_at(&self, idx: usize) -> Result<Spin> {
        self.edges
            .get(idx)
            .map(|edge| edge.j)
            .ok_or(YuzuhaError::IndexOutOfBounds(idx, self.edges.len()))
    }

    /// Return a new CGSpec with the edge directions at the given axes flipped.
    ///
    /// The OM configurations (alphas) are reused unchanged because they depend
    /// only on spin values, not directions.
    ///
    /// # Arguments
    /// * `axes` - Indices of edges whose direction should be flipped.
    ///
    /// # Errors
    /// Returns an error if any axis index is out of bounds.
    pub fn with_inverted_axes(&self, axes: &[usize]) -> Result<Self> {
        let n = self.edges.len();
        for &ax in axes {
            if ax >= n {
                return Err(YuzuhaError::IndexOutOfBounds(ax, n));
            }
        }
        let flip_set: std::collections::HashSet<usize> = axes.iter().copied().collect();
        let new_edges = self
            .edges
            .iter()
            .enumerate()
            .map(|(i, e)| {
                if flip_set.contains(&i) {
                    e.with_flipped_direction()
                } else {
                    e.clone()
                }
            })
            .collect();
        CGSpec::new(new_edges, self.alphas.clone())
    }
}

/// Clebsch-Gordan (CG) Tensor
///
/// A tensor over external indices and OM configurations.
/// The data array has shape [external_dims..., om_dim] where the last
/// axis corresponds to the outer multiplicity.
#[derive(Debug, Clone)]
pub struct CGTensor {
    /// Specification (topology and OM structure)
    pub spec: CGSpec,
    /// Tensor data: shape = [external_dims..., om_dim]
    pub data: ndarray::ArrayD<f64>,
}

impl CGTensor {
    /// Create a zero tensor from a specification
    pub fn zeros(spec: CGSpec) -> Self {
        let shape = spec.shape();
        let data = ndarray::ArrayD::zeros(ndarray::IxDyn(&shape));
        CGTensor { spec, data }
    }

    /// Create a tensor from spec and data
    ///
    /// # Errors
    /// Returns error if data shape doesn't match spec shape
    pub fn new(spec: CGSpec, data: ndarray::ArrayD<f64>) -> Result<Self> {
        let expected_shape = spec.shape();
        let actual_shape = data.shape();

        if expected_shape.as_slice() != actual_shape {
            return Err(YuzuhaError::DimensionMismatch {
                expected: format!("{expected_shape:?}"),
                actual: format!("{actual_shape:?}"),
            });
        }

        Ok(CGTensor { spec, data })
    }

    /// Get the number of external edges
    #[inline]
    pub fn num_external(&self) -> usize {
        self.spec.num_external()
    }

    /// Get the OM dimension
    #[inline]
    pub fn om_dimension(&self) -> usize {
        self.spec.om_dimension()
    }

    /// Get a view of data for a specific OM configuration
    ///
    /// Returns a view of shape [external_dims...]
    ///
    /// # Errors
    /// Returns [`YuzuhaError::InvalidCGTSpec`] if `om_idx >= self.om_dimension()`.
    pub fn om_slice(&self, om_idx: usize) -> Result<ndarray::ArrayViewD<'_, f64>> {
        if om_idx >= self.om_dimension() {
            return Err(YuzuhaError::InvalidCGTSpec(format!(
                "OM index {} out of range (OM dimension: {})",
                om_idx,
                self.om_dimension()
            )));
        }

        Ok(self
            .data
            .index_axis(ndarray::Axis(self.num_external()), om_idx))
    }

    /// Set data for a specific OM configuration
    ///
    /// # Errors
    /// Returns [`YuzuhaError::InvalidCGTSpec`] if `om_idx >= self.om_dimension()`,
    /// or [`YuzuhaError::DimensionMismatch`] if `slice_data` does not match the
    /// tensor's external edge dimensions.
    pub fn set_om_slice(
        &mut self,
        om_idx: usize,
        slice_data: ndarray::ArrayViewD<f64>,
    ) -> Result<()> {
        if om_idx >= self.om_dimension() {
            return Err(YuzuhaError::InvalidCGTSpec(format!(
                "OM index {} out of range (OM dimension: {})",
                om_idx,
                self.om_dimension()
            )));
        }

        let n_external = self.num_external();
        let mut view = self.data.index_axis_mut(ndarray::Axis(n_external), om_idx);
        if slice_data.shape() != view.shape() {
            return Err(YuzuhaError::DimensionMismatch {
                expected: format!("{:?}", view.shape()),
                actual: format!("{:?}", slice_data.shape()),
            });
        }
        view.assign(&slice_data);

        Ok(())
    }

    /// Create a canonical basis tensor from edges
    ///
    /// Automatically enumerates OM configurations and computes the canonical
    /// basis for the given external edges using SU(2) fusion rules.
    ///
    /// # Arguments
    /// * `edges` - External edges in fusion order
    ///
    /// # Returns
    /// CGTensor containing the canonical basis data
    ///
    /// # Errors
    /// Returns [`YuzuhaError::InvalidCGTSpec`] if the edges cannot couple to
    /// total spin zero or if fewer than two edges are provided.
    pub fn canonical_basis_from_edges(edges: Vec<Edge>) -> Result<Self> {
        let spec = CGSpec::from_edges(edges)?;
        let data = crate::builders::builders::build_canonical_basis_data(&spec)?;
        Ok(CGTensor { spec, data })
    }

    /// Create a canonical basis tensor from an existing CGSpec
    ///
    /// Computes the canonical basis for all OM configurations in the spec.
    ///
    /// # Arguments
    /// * `spec` - CG specification with edges and alphas
    ///
    /// # Returns
    /// CGTensor containing the canonical basis data
    ///
    /// # Errors
    /// Returns [`YuzuhaError::InvalidCGTSpec`] if the canonical basis cannot be
    /// built for `spec` (e.g. fewer than two external edges).
    pub fn canonical_basis_from_spec(spec: CGSpec) -> Result<Self> {
        let data = crate::builders::builders::build_canonical_basis_data(&spec)?;
        Ok(CGTensor { spec, data })
    }
}

/// Specification for contracting two CGTs
///
/// Defines which edges from CGT A connect to which edges from CGT B.
/// Similar to numpy's tensordot axes parameter.
///
/// # Examples
///
/// Single edge contraction:
/// ```
/// # use yuzuha::Contraction;
/// // Contract edge 1 from A with edge 0 from B
/// let contraction = Contraction::new(&[1], &[0]);
/// ```
///
/// Multiple edge contraction (like numpy.tensordot):
/// ```
/// # use yuzuha::Contraction;
/// // Contract edges 1,2 from A with edges 0,3 from B
/// // Similar to: np.tensordot(A, B, axes=([1, 2], [0, 3]))
/// let contraction = Contraction::new(&[1, 2], &[0, 3]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Contraction {
    /// Edge indices from tensor A to contract
    pub axes_a: Vec<usize>,
    /// Edge indices from tensor B to contract (must have same length as axes_a)
    pub axes_b: Vec<usize>,
}

impl Contraction {
    /// Create a new contraction specification (numpy tensordot style)
    ///
    /// # Arguments
    /// * `axes_a` - Edge indices from tensor A
    /// * `axes_b` - Edge indices from tensor B
    ///
    /// # Panics
    /// Panics if the two arrays have different lengths.
    pub fn new(axes_a: &[usize], axes_b: &[usize]) -> Self {
        assert_eq!(
            axes_a.len(),
            axes_b.len(),
            "Contraction axes must have same length"
        );
        Contraction {
            axes_a: axes_a.to_vec(),
            axes_b: axes_b.to_vec(),
        }
    }

    /// Create an empty contraction (no edges contracted)
    pub fn empty() -> Self {
        Contraction {
            axes_a: Vec::new(),
            axes_b: Vec::new(),
        }
    }

    /// Check if this is an empty contraction
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.axes_a.is_empty()
    }

    /// Get the number of contracted edge pairs
    #[inline]
    pub fn num_pairs(&self) -> usize {
        self.axes_a.len()
    }

    /// Validate that the contraction is compatible with two CG specs
    ///
    /// # Errors
    /// Returns [`YuzuhaError::IndexOutOfBounds`] if any axis is out of range for
    /// its spec, [`YuzuhaError::IncompatibleEdges`] if a paired edge has
    /// mismatched spins, or [`YuzuhaError::InvalidContraction`] if `axes_a` and
    /// `axes_b` differ in length, contain duplicate axes, or pair edges with the
    /// same direction.
    pub fn validate(&self, spec_a: &CGSpec, spec_b: &CGSpec) -> Result<()> {
        if self.axes_a.len() != self.axes_b.len() {
            return Err(YuzuhaError::InvalidContraction(format!(
                "Contraction axes must have same length: got {} and {}",
                self.axes_a.len(),
                self.axes_b.len()
            )));
        }

        for (pos, (&axis_a, &axis_b)) in self.axes_a.iter().zip(self.axes_b.iter()).enumerate() {
            let edge_a = spec_a
                .edges
                .get(axis_a)
                .ok_or(YuzuhaError::IndexOutOfBounds(axis_a, spec_a.edges.len()))?;
            let edge_b = spec_b
                .edges
                .get(axis_b)
                .ok_or(YuzuhaError::IndexOutOfBounds(axis_b, spec_b.edges.len()))?;

            if self.axes_a[..pos].contains(&axis_a) {
                return Err(YuzuhaError::InvalidContraction(format!(
                    "Duplicate axis {axis_a} in axes_a"
                )));
            }
            if self.axes_b[..pos].contains(&axis_b) {
                return Err(YuzuhaError::InvalidContraction(format!(
                    "Duplicate axis {axis_b} in axes_b"
                )));
            }

            if edge_a.j != edge_b.j {
                return Err(YuzuhaError::IncompatibleEdges(
                    edge_a.j.twice(),
                    edge_b.j.twice(),
                ));
            }

            if edge_a.dir == edge_b.dir {
                return Err(YuzuhaError::InvalidContraction(format!(
                    "Contracted edges at axes ({axis_a}, {axis_b}) have the same direction ({})",
                    edge_a.dir
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builders::TestCacheGuard;

    /// Build a spin from its doubled value.
    fn j(doubled: i32) -> Spin {
        Spin::new(doubled).unwrap()
    }

    /// A 4-edge j=1/2 spec with the canonical direction pattern; om_dim = 2.
    fn four_half_spec() -> CGSpec {
        CGSpec::from_edges(vec![
            Edge::incoming(j(1)),
            Edge::incoming(j(1)),
            Edge::incoming(j(1)),
            Edge::outgoing(j(1)),
        ])
        .unwrap()
    }

    #[test]
    fn test_spin_basic() {
        let j0 = Spin::new(0).unwrap();
        assert_eq!(j0.twice(), 0);
        assert_eq!(j0.value(), 0.0);
        assert_eq!(j0.dimension(), 1);
        assert!(j0.is_integer());

        let j_half = Spin::new(1).unwrap();
        assert_eq!(j_half.twice(), 1);
        assert_eq!(j_half.value(), 0.5);
        assert_eq!(j_half.dimension(), 2);
        assert!(j_half.is_half_integer());

        let j1 = Spin::new(2).unwrap();
        assert_eq!(j1.twice(), 2);
        assert_eq!(j1.value(), 1.0);
        assert_eq!(j1.dimension(), 3);

        assert!(Spin::new(-1).is_err());
    }

    #[test]
    fn test_spin_display() {
        assert_eq!(j(0).to_string(), "0");
        assert_eq!(j(1).to_string(), "1/2");
        assert_eq!(j(2).to_string(), "1");
        assert_eq!(j(3).to_string(), "3/2");
    }

    #[test]
    fn test_magnetic_number() {
        let j1 = Spin::new(2).unwrap();

        let m = MagneticNumber::new(2, j1).unwrap();
        assert_eq!(m.twice(), 2);
        assert_eq!(m.value(), 1.0);

        let m_neg = m.negate();
        assert_eq!(m_neg.twice(), -2);

        // Test index conversion
        assert_eq!(m.to_index(j1), 2);
        assert_eq!(MagneticNumber::from_index(2, j1).twice(), 2);

        // Test out of range
        assert!(MagneticNumber::new(4, j1).is_err());
        assert!(MagneticNumber::new(1, j1).is_err()); // Wrong parity
    }

    #[test]
    fn test_magnetic_number_unchecked_skips_validation() {
        // new_unchecked accepts values new() would reject, for hot paths where
        // the caller has already established the range.
        let j1 = Spin::new(2).unwrap();
        assert!(MagneticNumber::new(8, j1).is_err());
        assert_eq!(MagneticNumber::new_unchecked(8).twice(), 8);
    }

    #[test]
    fn test_magnetic_number_add() {
        let m1 = MagneticNumber::new_unchecked(1);
        let m2 = MagneticNumber::new_unchecked(3);
        assert_eq!((m1 + m2).twice(), 4);
        assert_eq!((m1 + m2.negate()).twice(), -2);
    }

    #[test]
    fn test_magnetic_number_display() {
        assert_eq!(MagneticNumber::new_unchecked(0).to_string(), "0");
        assert_eq!(MagneticNumber::new_unchecked(2).to_string(), "1");
        assert_eq!(MagneticNumber::new_unchecked(1).to_string(), "1/2");
        assert_eq!(MagneticNumber::new_unchecked(-3).to_string(), "-3/2");
    }

    #[test]
    fn test_direction() {
        let dir_in = Direction::Incoming;
        let dir_out = Direction::Outgoing;

        assert_eq!(dir_in.sign(), 1);
        assert_eq!(dir_out.sign(), -1);

        assert_eq!(dir_in.flip(), dir_out);
        assert_eq!(dir_out.flip(), dir_in);
    }

    #[test]
    fn test_direction_from_sign() {
        assert_eq!(Direction::from_sign(1).unwrap(), Direction::Incoming);
        assert_eq!(Direction::from_sign(-1).unwrap(), Direction::Outgoing);

        let err = Direction::from_sign(0).unwrap_err();
        assert!(matches!(err, YuzuhaError::InvalidCGTSpec(_)));
        assert!(Direction::from_sign(2).is_err());
    }

    #[test]
    fn test_direction_display() {
        assert_eq!(Direction::Incoming.to_string(), "→");
        assert_eq!(Direction::Outgoing.to_string(), "←");
    }

    #[test]
    fn test_edge() {
        let j1 = Spin::new(2).unwrap();
        let edge = Edge::incoming(j1);

        assert_eq!(edge.j, j1);
        assert_eq!(edge.dir, Direction::Incoming);
        assert_eq!(edge.dimension(), 3);

        let flipped = edge.with_flipped_direction();
        assert_eq!(flipped.dir, Direction::Outgoing);
    }

    #[test]
    fn test_edge_display() {
        assert_eq!(Edge::incoming(j(2)).to_string(), "[j=1, →]");
        assert_eq!(Edge::outgoing(j(1)).to_string(), "[j=1/2, ←]");
    }

    #[test]
    fn test_edge_directions_preserved_in_spec() {
        let spec = CGSpec::from_edges(vec![
            Edge::incoming(j(2)),
            Edge::outgoing(j(2)),
            Edge::incoming(j(2)),
        ])
        .unwrap();

        assert_eq!(spec.edges.len(), 3);
        assert_eq!(spec.edges[0].dir, Direction::Incoming);
        assert_eq!(spec.edges[1].dir, Direction::Outgoing);
        assert_eq!(spec.edges[2].dir, Direction::Incoming);
    }

    #[test]
    fn test_edge_spin_at() {
        let spec = CGSpec::from_edges(vec![
            Edge::incoming(j(1)),
            Edge::incoming(j(3)),
            Edge::incoming(j(4)),
            Edge::incoming(j(2)),
        ])
        .unwrap();

        assert_eq!(spec.edge_spin_at(0).unwrap(), j(1));
        assert_eq!(spec.edge_spin_at(1).unwrap(), j(3));
        assert_eq!(spec.edge_spin_at(2).unwrap(), j(4));
        assert_eq!(spec.edge_spin_at(3).unwrap(), j(2));

        let err = spec.edge_spin_at(4).unwrap_err();
        assert!(matches!(err, YuzuhaError::IndexOutOfBounds(4, 4)));
    }

    #[test]
    fn test_cg_spec() {
        let j1 = Spin::new(2).unwrap();
        let j2 = Spin::new(2).unwrap();
        let j3 = Spin::new(2).unwrap();

        let edges = vec![Edge::incoming(j1), Edge::incoming(j2), Edge::outgoing(j3)];

        // For 3 edges, need 1 internal spin per alpha
        let j12 = Spin::new(2).unwrap();
        let alphas = vec![vec![j12]];
        let cg = CGSpec::new(edges, alphas).unwrap();

        assert_eq!(cg.num_external(), 3);
        assert_eq!(cg.om_dimension(), 1);
        assert_eq!(cg.edges.len(), 3);
        assert_eq!(cg.edge_spin_at(0).unwrap(), j1);

        // Test shape computation
        let shape = cg.shape();
        assert_eq!(shape, vec![3, 3, 3, 1]); // [dim(j1), dim(j2), dim(j3), om_dim]
    }

    #[test]
    fn test_cg_spec_new_rejects_wrong_alpha_length() {
        // Four edges need n-2 = 2 internal spins per alpha.
        let edges = vec![
            Edge::incoming(j(1)),
            Edge::incoming(j(1)),
            Edge::incoming(j(1)),
            Edge::outgoing(j(1)),
        ];
        let err = CGSpec::new(edges, vec![vec![j(2)]]).unwrap_err();
        assert!(matches!(err, YuzuhaError::InvalidCGTSpec(_)));
    }

    #[test]
    fn test_cg_spec_from_edges_rejects_unconservable_spins() {
        // An odd number of half-integer spins cannot couple to j=0.
        let err = CGSpec::from_edges(vec![
            Edge::incoming(j(1)),
            Edge::incoming(j(2)),
            Edge::outgoing(j(2)),
        ])
        .unwrap_err();
        assert!(matches!(err, YuzuhaError::InvalidCGTSpec(_)));
    }

    #[test]
    fn test_cg_spec_shape() {
        let spec = CGSpec::from_edges(vec![
            Edge::incoming(j(1)), // dim 2
            Edge::incoming(j(2)), // dim 3
            Edge::incoming(j(3)), // dim 4
            Edge::incoming(j(2)), // dim 3
        ])
        .unwrap();

        let shape = spec.shape();
        assert_eq!(shape[..4], [2, 3, 4, 3]);
        assert_eq!(shape[4], spec.om_dimension());
    }

    #[test]
    fn test_with_inverted_axes_flips_only_listed_axes() {
        let spec = four_half_spec();

        let one = spec.with_inverted_axes(&[0]).unwrap();
        assert_eq!(one.edges[0].dir, Direction::Outgoing);
        assert_eq!(one.edges[1].dir, Direction::Incoming);
        assert_eq!(one.edges[2].dir, Direction::Incoming);
        assert_eq!(one.edges[3].dir, Direction::Outgoing);

        let two = spec.with_inverted_axes(&[1, 3]).unwrap();
        assert_eq!(two.edges[0].dir, Direction::Incoming);
        assert_eq!(two.edges[1].dir, Direction::Outgoing);
        assert_eq!(two.edges[2].dir, Direction::Incoming);
        assert_eq!(two.edges[3].dir, Direction::Incoming);

        let all = spec.with_inverted_axes(&[0, 1, 2, 3]).unwrap();
        assert_eq!(all.edges[0].dir, Direction::Outgoing);
        assert_eq!(all.edges[1].dir, Direction::Outgoing);
        assert_eq!(all.edges[2].dir, Direction::Outgoing);
        assert_eq!(all.edges[3].dir, Direction::Incoming);

        // The original must not be mutated.
        assert_eq!(spec.edges[0].dir, Direction::Incoming);
        assert_eq!(spec.edges[3].dir, Direction::Outgoing);
    }

    #[test]
    fn test_with_inverted_axes_preserves_spins_and_alphas() {
        let spec = four_half_spec();

        let empty = spec.with_inverted_axes(&[]).unwrap();
        assert_eq!(empty.edges, spec.edges);

        // Alphas depend only on spin values, so direction flips reuse them.
        let flipped = spec.with_inverted_axes(&[0, 2]).unwrap();
        assert_eq!(flipped.alphas, spec.alphas);
        assert_eq!(flipped.om_dimension(), 2);
        for (orig, new) in spec.edges.iter().zip(flipped.edges.iter()) {
            assert_eq!(orig.j, new.j);
        }

        // Flipping the same axes twice is the identity.
        let restored = flipped.with_inverted_axes(&[0, 2]).unwrap();
        assert_eq!(restored.edges, spec.edges);
    }

    #[test]
    fn test_with_inverted_axes_rejects_out_of_bounds() {
        let spec = four_half_spec();
        assert!(matches!(
            spec.with_inverted_axes(&[4]).unwrap_err(),
            YuzuhaError::IndexOutOfBounds(4, 4)
        ));
        assert!(spec.with_inverted_axes(&[0, 99]).is_err());
    }

    #[test]
    fn test_cg_tensor_zeros_and_accessors() {
        let spec = four_half_spec();
        let expected_shape = spec.shape();
        let om_dim = spec.om_dimension();

        let tensor = CGTensor::zeros(spec);

        assert_eq!(tensor.data.shape(), expected_shape.as_slice());
        assert_eq!(tensor.num_external(), 4);
        assert_eq!(tensor.om_dimension(), om_dim);
        assert!(tensor.data.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn test_cg_tensor_new_checks_shape() {
        let spec = four_half_spec();
        let shape = spec.shape();

        let data = ndarray::ArrayD::zeros(ndarray::IxDyn(&shape));
        assert!(CGTensor::new(spec.clone(), data).is_ok());

        let wrong = ndarray::ArrayD::zeros(ndarray::IxDyn(&[2, 2, 2, 2, 99]));
        let err = CGTensor::new(spec, wrong).unwrap_err();
        assert!(matches!(err, YuzuhaError::DimensionMismatch { .. }));
    }

    #[test]
    fn test_cg_tensor_om_slice_roundtrip() {
        let spec = four_half_spec();
        let om_dim = spec.om_dimension();
        let mut tensor = CGTensor::zeros(spec);

        // Write a distinct constant into each OM slice, then read it back.
        for om_idx in 0..om_dim {
            let filled =
                ndarray::ArrayD::from_elem(ndarray::IxDyn(&[2, 2, 2, 2]), om_idx as f64 + 1.0);
            tensor.set_om_slice(om_idx, filled.view()).unwrap();
        }

        for om_idx in 0..om_dim {
            let slice = tensor.om_slice(om_idx).unwrap();
            assert_eq!(slice.shape(), &[2, 2, 2, 2]);
            assert!(slice.iter().all(|&x| x == om_idx as f64 + 1.0));
        }
    }

    #[test]
    fn test_cg_tensor_om_index_out_of_range() {
        let spec = four_half_spec();
        let om_dim = spec.om_dimension();
        let mut tensor = CGTensor::zeros(spec);

        assert!(matches!(
            tensor.om_slice(om_dim).unwrap_err(),
            YuzuhaError::InvalidCGTSpec(_)
        ));

        let data = ndarray::ArrayD::zeros(ndarray::IxDyn(&[2, 2, 2, 2]));
        assert!(matches!(
            tensor.set_om_slice(om_dim, data.view()).unwrap_err(),
            YuzuhaError::InvalidCGTSpec(_)
        ));

        // Wrong slice shape surfaces as DimensionMismatch instead of panicking.
        let wrong_shape = ndarray::ArrayD::zeros(ndarray::IxDyn(&[2, 2, 4]));
        assert!(matches!(
            tensor.set_om_slice(0, wrong_shape.view()).unwrap_err(),
            YuzuhaError::DimensionMismatch { .. }
        ));

        // An empty OM dimension must return an error rather than underflow.
        let empty_spec = CGSpec::new(four_half_spec().edges, vec![]).unwrap();
        let mut empty_tensor = CGTensor::zeros(empty_spec);
        assert!(matches!(
            empty_tensor.om_slice(0).unwrap_err(),
            YuzuhaError::InvalidCGTSpec(_)
        ));
        assert!(matches!(
            empty_tensor.set_om_slice(0, data.view()).unwrap_err(),
            YuzuhaError::InvalidCGTSpec(_)
        ));
    }

    #[test]
    fn test_cg_tensor_canonical_basis_constructors_agree() {
        let _guard = TestCacheGuard::new();

        let edges = vec![
            Edge::incoming(j(1)),
            Edge::incoming(j(1)),
            Edge::outgoing(j(2)),
        ];
        let spec = CGSpec::from_edges(edges.clone()).unwrap();

        let from_edges = CGTensor::canonical_basis_from_edges(edges).unwrap();
        let from_spec = CGTensor::canonical_basis_from_spec(spec.clone()).unwrap();

        assert_eq!(from_edges.data.shape(), spec.shape().as_slice());
        assert_eq!(from_edges.data, from_spec.data);
        assert_eq!(from_edges.spec, from_spec.spec);
    }

    #[test]
    fn test_cg_tensor_canonical_basis_propagates_spec_error() {
        let _guard = TestCacheGuard::new();

        // An odd number of half-integer spins fails inside CGSpec::from_edges.
        let err = CGTensor::canonical_basis_from_edges(vec![
            Edge::incoming(j(1)),
            Edge::incoming(j(2)),
            Edge::outgoing(j(2)),
        ])
        .unwrap_err();
        assert!(matches!(err, YuzuhaError::InvalidCGTSpec(_)));
    }

    #[test]
    fn test_contraction() {
        let contr = Contraction::empty();
        assert!(contr.is_empty());
        assert_eq!(contr.num_pairs(), 0);

        // Single contraction
        let contr1 = Contraction::new(&[1], &[0]);
        assert_eq!(contr1.num_pairs(), 1);
        assert!(!contr1.is_empty());

        // Multiple contractions (tensordot style)
        let contr2 = Contraction::new(&[0, 2], &[1, 3]);
        assert_eq!(contr2.num_pairs(), 2);
        assert_eq!(contr2.axes_a, vec![0, 2]);
        assert_eq!(contr2.axes_b, vec![1, 3]);
    }

    #[test]
    #[should_panic(expected = "Contraction axes must have same length")]
    fn test_contraction_new_requires_equal_lengths() {
        Contraction::new(&[0, 1], &[0]);
    }

    #[test]
    fn test_contraction_validate() {
        let spec_a = CGSpec::from_edges(vec![
            Edge::incoming(j(1)),
            Edge::incoming(j(1)),
            Edge::outgoing(j(2)),
        ])
        .unwrap();
        let spec_b = CGSpec::from_edges(vec![
            Edge::incoming(j(2)),
            Edge::incoming(j(1)),
            Edge::outgoing(j(1)),
        ])
        .unwrap();

        // Edge 2 of A (j=1) matches edge 0 of B (j=1).
        assert!(
            Contraction::new(&[2], &[0])
                .validate(&spec_a, &spec_b)
                .is_ok()
        );
        assert!(Contraction::empty().validate(&spec_a, &spec_b).is_ok());

        // Edge 0 of A is j=1/2 while edge 0 of B is j=1.
        let err = Contraction::new(&[0], &[0])
            .validate(&spec_a, &spec_b)
            .unwrap_err();
        assert!(matches!(err, YuzuhaError::IncompatibleEdges(1, 2)));

        // An out-of-range axis surfaces through edge_spin_at.
        let err = Contraction::new(&[9], &[0])
            .validate(&spec_a, &spec_b)
            .unwrap_err();
        assert!(matches!(err, YuzuhaError::IndexOutOfBounds(9, 3)));

        // Contracting two edges with the same direction is rejected.
        let err = Contraction::new(&[0], &[1])
            .validate(&spec_a, &spec_b)
            .unwrap_err();
        assert!(matches!(err, YuzuhaError::InvalidContraction(_)));

        // Duplicate axes in axes_a or axes_b are rejected.
        let err = Contraction::new(&[2, 2], &[0, 0])
            .validate(&spec_a, &spec_b)
            .unwrap_err();
        assert!(matches!(err, YuzuhaError::InvalidContraction(_)));

        let err = Contraction::new(&[0, 1], &[2, 2])
            .validate(&spec_a, &spec_b)
            .unwrap_err();
        assert!(matches!(err, YuzuhaError::InvalidContraction(_)));

        // Mismatched lengths constructed directly via pub fields are rejected.
        let err = Contraction {
            axes_a: vec![2, 0],
            axes_b: vec![0],
        }
        .validate(&spec_a, &spec_b)
        .unwrap_err();
        assert!(matches!(err, YuzuhaError::InvalidContraction(_)));
    }
}
