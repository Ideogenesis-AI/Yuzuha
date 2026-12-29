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

//! Python bindings for Yuzuha library using PyO3
//!
//! This module provides Python bindings for computing X-symbols and R-symbols,
//! uncached and cached, and for managing the persistent caches.

use std::path::PathBuf;

use numpy::{PyArray2, PyArray3, PyArrayDyn, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::builders::dualize::{
    compute_conjugate as rust_compute_conjugate, fs_phase_for_spin as rust_fs_phase_for_spin,
};
use crate::builders::{
    RSymbol, XSymbol, build_canonical_basis_data as rust_build_canonical_basis_data,
    compute_rsymbol as rust_compute_rsymbol, compute_xsymbol as rust_compute_xsymbol,
    fetch_rsymbol as rust_fetch_rsymbol, fetch_xsymbol as rust_fetch_xsymbol,
};
use crate::cache;
use crate::core::{
    CGSpec as RustCGSpec, Contraction as RustContraction, Direction, Edge as RustEdge,
    Spin as RustSpin,
};
use crate::database::{self, StartupConfig, StartupEvent};
use crate::error::YuzuhaError;

/// Convert Rust YuzuhaError to Python exception
impl From<YuzuhaError> for PyErr {
    fn from(err: YuzuhaError) -> PyErr {
        match err {
            YuzuhaError::InvalidSpin(j) => {
                PyValueError::new_err(format!("Invalid spin value: {j}"))
            }
            YuzuhaError::InvalidMagneticNumber { m, j } => {
                PyValueError::new_err(format!("Invalid magnetic number {m} for spin {j}"))
            }
            YuzuhaError::InvalidCGTSpec(msg) => {
                PyValueError::new_err(format!("Invalid CGSpec: {msg}"))
            }
            YuzuhaError::TriangleViolation(j1, j2, j3) => PyValueError::new_err(format!(
                "Triangle inequality violation: j1={j1}, j2={j2}, j3={j3}"
            )),
            YuzuhaError::InvalidContraction(msg) => {
                PyValueError::new_err(format!("Invalid contraction: {msg}"))
            }
            YuzuhaError::IncompatibleEdges(j1, j2) => PyValueError::new_err(format!(
                "Incompatible edge spins for contraction: J1={j1}, J2={j2}"
            )),
            YuzuhaError::IndexOutOfBounds(idx, len) => PyIndexError::new_err(format!(
                "Edge index {idx} out of bounds (number of edges: {len})"
            )),
            YuzuhaError::CacheError(msg) => PyRuntimeError::new_err(format!("Cache error: {msg}")),
            YuzuhaError::EdgeNotFound(_) | YuzuhaError::DimensionMismatch { .. } => {
                PyRuntimeError::new_err(format!("Yuzuha error: {err}"))
            }
        }
    }
}

/// Python wrapper for Spin quantum number
///
/// Represents a spin quantum number stored as a doubled integer (2j).
///
/// Examples
/// --------
/// >>> import yuzuha
/// >>> j_half = yuzuha.Spin(1)  # j=1/2
/// >>> print(j_half.value())
/// 0.5
/// >>> j1 = yuzuha.Spin(2)  # j=1
/// >>> print(j1.dimension())
/// 3
#[pyclass(name = "Spin", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct PySpin {
    inner: RustSpin,
}

#[pymethods]
impl PySpin {
    /// Create a new Spin from a doubled integer value.
    ///
    /// Parameters
    /// ----------
    /// j_doubled : int
    ///     The doubled spin value (2j). Must be non-negative.
    ///
    /// Returns
    /// -------
    /// Spin
    ///     A new Spin object.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If j_doubled is negative.
    #[new]
    fn new(j_doubled: i32) -> PyResult<Self> {
        Ok(PySpin {
            inner: RustSpin::new(j_doubled)?,
        })
    }

    /// Get the floating-point value of the spin (j).
    ///
    /// Returns
    /// -------
    /// float
    ///     The spin value j = j_doubled / 2.
    fn value(&self) -> f64 {
        self.inner.value()
    }

    /// Get the doubled integer value (2j).
    ///
    /// Returns
    /// -------
    /// int
    ///     The doubled spin value.
    fn twice(&self) -> i32 {
        self.inner.twice()
    }

    /// Get the dimension of this spin representation (2j + 1).
    ///
    /// Returns
    /// -------
    /// int
    ///     The dimension 2j + 1.
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    /// Check if this is an integer spin.
    ///
    /// Returns
    /// -------
    /// bool
    ///     True if j is an integer, False if half-integer.
    fn is_integer(&self) -> bool {
        self.inner.is_integer()
    }

    /// Check if this is a half-integer spin.
    ///
    /// Returns
    /// -------
    /// bool
    ///     True if j is a half-integer, False if integer.
    fn is_half_integer(&self) -> bool {
        self.inner.is_half_integer()
    }

    fn __repr__(&self) -> String {
        format!("Spin({})", self.inner)
    }

    fn __str__(&self) -> String {
        format!("{}", self.inner)
    }

    fn __eq__(&self, other: &PySpin) -> bool {
        self.inner == other.inner
    }

    fn __hash__(&self) -> i32 {
        self.inner.twice()
    }

    fn __lt__(&self, other: &PySpin) -> bool {
        self.inner < other.inner
    }
}

/// Python wrapper for Direction (edge orientation)
///
/// Represents the orientation of a tensor edge: incoming (+1) or outgoing (-1).
///
/// Examples
/// --------
/// >>> import yuzuha
/// >>> d = yuzuha.Direction.incoming()
/// >>> print(d.sign())
/// 1
/// >>> print(d.flip())
/// Direction.outgoing
#[pyclass(name = "Direction", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct PyDirection {
    inner: Direction,
}

#[pymethods]
impl PyDirection {
    /// Create an incoming Direction.
    ///
    /// Returns
    /// -------
    /// Direction
    ///     An incoming direction (sign = +1).
    #[staticmethod]
    fn incoming() -> Self {
        PyDirection {
            inner: Direction::Incoming,
        }
    }

    /// Create an outgoing Direction.
    ///
    /// Returns
    /// -------
    /// Direction
    ///     An outgoing direction (sign = -1).
    #[staticmethod]
    fn outgoing() -> Self {
        PyDirection {
            inner: Direction::Outgoing,
        }
    }

    /// Create a Direction from its sign value (+1 or -1).
    ///
    /// Parameters
    /// ----------
    /// sign : int
    ///     +1 for incoming, -1 for outgoing.
    ///
    /// Returns
    /// -------
    /// Direction
    ///     The corresponding Direction.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If sign is not +1 or -1.
    #[staticmethod]
    fn from_sign(sign: i32) -> PyResult<Self> {
        Ok(PyDirection {
            inner: Direction::from_sign(sign)?,
        })
    }

    /// Get the numerical sign of this direction.
    ///
    /// Returns
    /// -------
    /// int
    ///     +1 for incoming, -1 for outgoing.
    fn sign(&self) -> i32 {
        self.inner.sign()
    }

    /// Return the flipped Direction.
    ///
    /// Returns
    /// -------
    /// Direction
    ///     The opposite direction.
    fn flip(&self) -> Self {
        PyDirection {
            inner: self.inner.flip(),
        }
    }

    /// Check if this direction is incoming.
    ///
    /// Returns
    /// -------
    /// bool
    ///     True if incoming.
    fn is_incoming(&self) -> bool {
        self.inner == Direction::Incoming
    }

    /// Check if this direction is outgoing.
    ///
    /// Returns
    /// -------
    /// bool
    ///     True if outgoing.
    fn is_outgoing(&self) -> bool {
        self.inner == Direction::Outgoing
    }

    fn __repr__(&self) -> String {
        match self.inner {
            Direction::Incoming => "Direction.incoming".to_string(),
            Direction::Outgoing => "Direction.outgoing".to_string(),
        }
    }

    fn __str__(&self) -> String {
        self.__repr__()
    }

    fn __eq__(&self, other: &PyDirection) -> bool {
        self.inner == other.inner
    }

    fn __hash__(&self) -> i32 {
        self.inner.sign()
    }
}

/// Python wrapper for Edge (tensor index)
///
/// Represents a tensor edge with a spin quantum number and direction.
///
/// Examples
/// --------
/// >>> import yuzuha
/// >>> j = yuzuha.Spin(1)
/// >>> edge_in = yuzuha.Edge.incoming(j)
/// >>> edge_out = yuzuha.Edge.outgoing(j)
#[pyclass(name = "Edge", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct PyEdge {
    inner: RustEdge,
}

#[pymethods]
impl PyEdge {
    /// Create an incoming edge with the given spin.
    ///
    /// Parameters
    /// ----------
    /// spin : Spin
    ///     The spin quantum number for this edge.
    ///
    /// Returns
    /// -------
    /// Edge
    ///     An incoming edge.
    #[staticmethod]
    fn incoming(spin: &PySpin) -> Self {
        PyEdge {
            inner: RustEdge::incoming(spin.inner),
        }
    }

    /// Create an outgoing edge with the given spin.
    ///
    /// Parameters
    /// ----------
    /// spin : Spin
    ///     The spin quantum number for this edge.
    ///
    /// Returns
    /// -------
    /// Edge
    ///     An outgoing edge.
    #[staticmethod]
    fn outgoing(spin: &PySpin) -> Self {
        PyEdge {
            inner: RustEdge::outgoing(spin.inner),
        }
    }

    /// Get the spin of this edge.
    ///
    /// Returns
    /// -------
    /// Spin
    ///     The spin quantum number.
    #[getter]
    fn j(&self) -> PySpin {
        PySpin {
            inner: self.inner.j,
        }
    }

    /// Get the direction of this edge.
    ///
    /// Returns
    /// -------
    /// Direction
    ///     The edge direction (incoming or outgoing).
    #[getter]
    fn dir(&self) -> PyDirection {
        PyDirection {
            inner: self.inner.dir,
        }
    }

    /// Check if this edge is incoming.
    ///
    /// Returns
    /// -------
    /// bool
    ///     True if incoming, False if outgoing.
    fn is_incoming(&self) -> bool {
        self.inner.dir == Direction::Incoming
    }

    /// Check if this edge is outgoing.
    ///
    /// Returns
    /// -------
    /// bool
    ///     True if outgoing, False if incoming.
    fn is_outgoing(&self) -> bool {
        self.inner.dir == Direction::Outgoing
    }

    fn __repr__(&self) -> String {
        let dir = if self.inner.dir == Direction::Incoming {
            "incoming"
        } else {
            "outgoing"
        };
        format!("Edge.{}(Spin({}))", dir, self.inner.j)
    }

    fn __eq__(&self, other: &PyEdge) -> bool {
        self.inner == other.inner
    }

    fn __hash__(&self) -> isize {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut h = DefaultHasher::new();
        self.inner.hash(&mut h);
        h.finish() as isize
    }
}

/// Python wrapper for CGSpec (Clebsch-Gordan Specification)
///
/// Represents a Clebsch-Gordan tensor with external edges and outer multiplicity configurations.
///
/// Examples
/// --------
/// >>> import yuzuha
/// >>> j_half = yuzuha.Spin(1)
/// >>> j1 = yuzuha.Spin(2)
/// >>> edges = [
/// ...     yuzuha.Edge.incoming(j_half),
/// ...     yuzuha.Edge.incoming(j_half),
/// ...     yuzuha.Edge.outgoing(j1),
/// ... ]
/// >>> spec = yuzuha.CGSpec.from_edges(edges)
/// >>> print(spec.num_external())
/// 3
/// >>> print(spec.om_dimension())
/// 1
#[pyclass(name = "CGSpec", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct PyCGSpec {
    inner: RustCGSpec,
}

#[pymethods]
impl PyCGSpec {
    /// Create a CGSpec from a list of edges.
    ///
    /// Parameters
    /// ----------
    /// edges : list[Edge]
    ///     List of edges defining the tensor structure.
    ///
    /// Returns
    /// -------
    /// CGSpec
    ///     A new CGSpec with automatically enumerated OM configurations.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If the edge configuration is invalid.
    #[staticmethod]
    fn from_edges(edges: Vec<PyRef<PyEdge>>) -> PyResult<Self> {
        let rust_edges: Vec<RustEdge> = edges.iter().map(|e| e.inner.clone()).collect();
        Ok(PyCGSpec {
            inner: RustCGSpec::from_edges(rust_edges)?,
        })
    }

    /// Get the number of external edges.
    ///
    /// Returns
    /// -------
    /// int
    ///     Number of external edges.
    fn num_external(&self) -> usize {
        self.inner.num_external()
    }

    /// Get the outer multiplicity dimension.
    ///
    /// Returns
    /// -------
    /// int
    ///     Number of distinct OM configurations.
    fn om_dimension(&self) -> usize {
        self.inner.om_dimension()
    }

    /// Get the edges of this CGSpec.
    ///
    /// Returns
    /// -------
    /// list[Edge]
    ///     List of edges defining the tensor structure.
    #[getter]
    fn edges(&self) -> Vec<PyEdge> {
        self.inner
            .edges
            .iter()
            .map(|e| PyEdge { inner: e.clone() })
            .collect()
    }

    /// Get the spin values (doubled) for all edges.
    ///
    /// Returns
    /// -------
    /// list[int]
    ///     List of doubled spin values (2j) for each edge.
    fn get_spins(&self) -> Vec<i32> {
        self.inner.edges.iter().map(|e| e.j.twice()).collect()
    }

    /// Get the directions for all edges.
    ///
    /// Returns
    /// -------
    /// list[int]
    ///     List of directions: +1 for incoming, -1 for outgoing.
    fn get_directions(&self) -> Vec<i8> {
        self.inner
            .edges
            .iter()
            .map(|e| match e.dir {
                Direction::Incoming => 1,
                Direction::Outgoing => -1,
            })
            .collect()
    }

    /// Return a new CGSpec with the edge directions at the given axes flipped.
    ///
    /// The OM configurations are reused unchanged because they depend only on
    /// spin values, not directions.
    ///
    /// Parameters
    /// ----------
    /// axes : list[int]
    ///     Indices of edges whose direction should be flipped.
    ///
    /// Returns
    /// -------
    /// CGSpec
    ///     A new CGSpec with the specified edge directions inverted.
    ///
    /// Raises
    /// ------
    /// IndexError
    ///     If any axis index is out of bounds.
    ///
    /// Examples
    /// --------
    /// >>> import yuzuha
    /// >>> j = yuzuha.Spin(2)
    /// >>> spec = yuzuha.CGSpec.from_edges([
    /// ...     yuzuha.Edge.incoming(j),
    /// ...     yuzuha.Edge.incoming(j),
    /// ...     yuzuha.Edge.outgoing(j),
    /// ... ])
    /// >>> flipped = spec.with_inverted_axes([0, 1])
    /// >>> [e.dir for e in flipped.edges]
    /// [Direction.outgoing, Direction.outgoing, Direction.outgoing]
    fn with_inverted_axes(&self, axes: Vec<usize>) -> PyResult<Self> {
        Ok(PyCGSpec {
            inner: self.inner.with_inverted_axes(&axes)?,
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "CGSpec(num_external={}, om_dim={})",
            self.inner.num_external(),
            self.inner.om_dimension()
        )
    }

    fn __eq__(&self, other: &PyCGSpec) -> bool {
        self.inner == other.inner
    }

    fn __hash__(&self) -> isize {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut h = DefaultHasher::new();
        for e in &self.inner.edges {
            e.j.twice().hash(&mut h);
            e.dir.sign().hash(&mut h);
        }
        h.finish() as isize
    }
}

/// Python wrapper for Contraction specification
///
/// Specifies which edges to contract between two CGSpecs.
///
/// Examples
/// --------
/// >>> import yuzuha
/// >>> # Contract edge 2 from A with edge 0 from B
/// >>> contraction = yuzuha.Contraction([2], [0])
#[pyclass(name = "Contraction", frozen, skip_from_py_object)]
#[derive(Clone)]
pub struct PyContraction {
    inner: RustContraction,
}

#[pymethods]
impl PyContraction {
    /// Create a new Contraction specification.
    ///
    /// Parameters
    /// ----------
    /// axes_a : list[int]
    ///     Indices of edges to contract from the first CGSpec.
    /// axes_b : list[int]
    ///     Indices of edges to contract from the second CGSpec.
    ///
    /// Returns
    /// -------
    /// Contraction
    ///     A new Contraction specification.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If `axes_a` and `axes_b` do not have the same length.
    #[new]
    fn new(axes_a: Vec<usize>, axes_b: Vec<usize>) -> PyResult<Self> {
        if axes_a.len() != axes_b.len() {
            return Err(PyValueError::new_err(format!(
                "Contraction axes must have same length: got {} and {}",
                axes_a.len(),
                axes_b.len()
            )));
        }
        Ok(PyContraction {
            inner: RustContraction::new(&axes_a, &axes_b),
        })
    }

    /// Get the axes from the first tensor.
    ///
    /// Returns
    /// -------
    /// list[int]
    ///     Indices of edges to contract from the first CGSpec.
    #[getter]
    fn axes_a(&self) -> Vec<usize> {
        self.inner.axes_a.clone()
    }

    /// Get the axes from the second tensor.
    ///
    /// Returns
    /// -------
    /// list[int]
    ///     Indices of edges to contract from the second CGSpec.
    #[getter]
    fn axes_b(&self) -> Vec<usize> {
        self.inner.axes_b.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "Contraction(axes_a={:?}, axes_b={:?})",
            self.inner.axes_a, self.inner.axes_b
        )
    }

    fn __eq__(&self, other: &PyContraction) -> bool {
        self.inner == other.inner
    }

    fn __hash__(&self) -> isize {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        let mut h = DefaultHasher::new();
        self.inner.axes_a.hash(&mut h);
        self.inner.axes_b.hash(&mut h);
        h.finish() as isize
    }
}

/// Compute X-symbol for tensor network contraction.
///
/// The X-symbol represents the coupling coefficients for contracting two
/// Clebsch-Gordan (CG) tensors with specified edges. It is computed afresh on
/// every call; ``fetch_xsymbol`` returns the same value through the X-symbol
/// cache.
///
/// Parameters
/// ----------
/// spec_a : CGSpec
///     First CGSpec to contract.
/// spec_b : CGSpec
///     Second CGSpec to contract.
/// contraction : Contraction
///     Specification of which edges to contract.
///
/// Returns
/// -------
/// tuple[numpy.ndarray, CGSpec]
///     A tuple containing:
///     - X-symbol array of shape [om_a, om_b, om_c] where om_a, om_b, om_c
///       are the outer multiplicity dimensions of A, B, and C respectively.
///     - Output CGSpec C representing the contracted tensor structure.
///
/// Raises
/// ------
/// IndexError
///     If any contraction axis is out of bounds.
/// ValueError
///     If the contraction specification is invalid.
/// RuntimeError
///     If computation fails.
///
/// Examples
/// --------
/// >>> import yuzuha
/// >>> j_half = yuzuha.Spin(1)
/// >>> spec_a = yuzuha.CGSpec.from_edges([
/// ...     yuzuha.Edge.incoming(j_half),
/// ...     yuzuha.Edge.incoming(j_half),
/// ...     yuzuha.Edge.outgoing(yuzuha.Spin(2))
/// ... ])
/// >>> spec_b = yuzuha.CGSpec.from_edges([
/// ...     yuzuha.Edge.incoming(yuzuha.Spin(2)),
/// ...     yuzuha.Edge.outgoing(j_half),
/// ...     yuzuha.Edge.outgoing(j_half)
/// ... ])
/// >>> contraction = yuzuha.Contraction([2], [0])
/// >>> x_array, spec_c = yuzuha.compute_xsymbol(spec_a, spec_b, contraction)
/// >>> print(x_array.shape)
/// (1, 1, 2)
#[pyfunction]
fn compute_xsymbol<'py>(
    py: Python<'py>,
    spec_a: &PyCGSpec,
    spec_b: &PyCGSpec,
    contraction: &PyContraction,
) -> PyResult<(Bound<'py, PyArray3<f64>>, PyCGSpec)> {
    let (a, b, c) = (
        spec_a.inner.clone(),
        spec_b.inner.clone(),
        contraction.inner.clone(),
    );
    let xsymbol = py.detach(move || rust_compute_xsymbol(&a, &b, &c))?;
    Ok(xsymbol_to_py(py, xsymbol))
}

/// Compute X-symbol for tensor network contraction, with caching.
///
/// Returns the same value as ``compute_xsymbol``. The first call for a given
/// ``(spec_a, spec_b, contraction)`` computes the result and stores it in
/// ``xsymbol.db``; later calls read it back. A cache that cannot be read or
/// written is bypassed, so cache failures never raise.
///
/// Parameters
/// ----------
/// spec_a : CGSpec
///     First CGSpec to contract.
/// spec_b : CGSpec
///     Second CGSpec to contract.
/// contraction : Contraction
///     Specification of which edges to contract.
///
/// Returns
/// -------
/// tuple[numpy.ndarray, CGSpec]
///     ``(x_array, spec_c)`` as returned by ``compute_xsymbol``.
///
/// Raises
/// ------
/// IndexError
///     If any contraction axis is out of bounds.
/// ValueError
///     If the contraction specification is invalid.
/// RuntimeError
///     If computation fails.
///
/// Examples
/// --------
/// >>> import yuzuha
/// >>> j_half = yuzuha.Spin(1)
/// >>> spec_a = yuzuha.CGSpec.from_edges([
/// ...     yuzuha.Edge.incoming(j_half),
/// ...     yuzuha.Edge.incoming(j_half),
/// ...     yuzuha.Edge.outgoing(yuzuha.Spin(2))
/// ... ])
/// >>> spec_b = yuzuha.CGSpec.from_edges([
/// ...     yuzuha.Edge.incoming(yuzuha.Spin(2)),
/// ...     yuzuha.Edge.outgoing(j_half),
/// ...     yuzuha.Edge.outgoing(j_half)
/// ... ])
/// >>> contraction = yuzuha.Contraction([2], [0])
/// >>> x_array, spec_c = yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)
/// >>> print(x_array.shape)
/// (1, 1, 2)
#[pyfunction]
fn fetch_xsymbol<'py>(
    py: Python<'py>,
    spec_a: &PyCGSpec,
    spec_b: &PyCGSpec,
    contraction: &PyContraction,
) -> PyResult<(Bound<'py, PyArray3<f64>>, PyCGSpec)> {
    let (a, b, c) = (
        spec_a.inner.clone(),
        spec_b.inner.clone(),
        contraction.inner.clone(),
    );
    let xsymbol = py.detach(move || rust_fetch_xsymbol(&a, &b, &c))?;
    Ok(xsymbol_to_py(py, xsymbol))
}

/// Compute R-symbol for tensor edge permutation, with caching.
///
/// Returns the same value as ``compute_rsymbol``. The first call for a given
/// ``(spec, permutation)`` computes the result and stores it in
/// ``rsymbol.db``; later calls read it back. A cache that cannot be read or
/// written is bypassed, so cache failures never raise.
///
/// Parameters
/// ----------
/// spec : CGSpec
///     The CGSpec to permute.
/// permutation : list[int]
///     Permutation of external edge indices. Must be a valid permutation
///     (each index from 0 to num_external-1 appears exactly once).
///
/// Returns
/// -------
/// tuple[numpy.ndarray, CGSpec]
///     ``(r_array, spec_permuted)`` as returned by ``compute_rsymbol``.
///
/// Raises
/// ------
/// IndexError
///     If any permutation axis is out of bounds.
/// ValueError
///     If the permutation is invalid.
/// RuntimeError
///     If computation fails.
///
/// Examples
/// --------
/// >>> import yuzuha
/// >>> j_half = yuzuha.Spin(1)
/// >>> spec = yuzuha.CGSpec.from_edges([yuzuha.Edge.incoming(j_half)] * 4)
/// >>> r_array, spec_permuted = yuzuha.fetch_rsymbol(spec, [1, 0, 2, 3])
/// >>> print(r_array.shape)
/// (2, 2)
#[pyfunction]
fn fetch_rsymbol<'py>(
    py: Python<'py>,
    spec: &PyCGSpec,
    permutation: Vec<usize>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, PyCGSpec)> {
    let s = spec.inner.clone();
    let rsymbol = py.detach(move || rust_fetch_rsymbol(&s, &permutation))?;
    Ok(rsymbol_to_py(py, rsymbol))
}

/// Compute R-symbol for tensor edge permutation.
///
/// The R-symbol represents how outer multiplicity indices transform under
/// permutation of tensor edges. It is computed afresh on every call;
/// ``fetch_rsymbol`` returns the same value through the R-symbol cache.
///
/// Parameters
/// ----------
/// spec : CGSpec
///     The CGSpec to permute.
/// permutation : list[int]
///     Permutation of external edge indices. Must be a valid permutation
///     (each index from 0 to num_external-1 appears exactly once).
///
/// Returns
/// -------
/// tuple[numpy.ndarray, CGSpec]
///     A tuple containing:
///     - R-symbol array of shape [om_original, om_permuted].
///     - Permuted CGSpec with edges reordered according to permutation.
///
/// Raises
/// ------
/// IndexError
///     If any permutation axis is out of bounds.
/// ValueError
///     If the permutation is invalid.
/// RuntimeError
///     If computation fails.
///
/// Examples
/// --------
/// >>> import yuzuha
/// >>> j_half = yuzuha.Spin(1)
/// >>> spec = yuzuha.CGSpec.from_edges([
/// ...     yuzuha.Edge.incoming(j_half),
/// ...     yuzuha.Edge.incoming(j_half),
/// ...     yuzuha.Edge.incoming(j_half),
/// ...     yuzuha.Edge.incoming(j_half)
/// ... ])
/// >>> # Swap first two edges
/// >>> permutation = [1, 0, 2, 3]
/// >>> r_array, spec_permuted = yuzuha.compute_rsymbol(spec, permutation)
/// >>> print(r_array.shape)
/// (2, 2)
#[pyfunction]
fn compute_rsymbol<'py>(
    py: Python<'py>,
    spec: &PyCGSpec,
    permutation: Vec<usize>,
) -> PyResult<(Bound<'py, PyArray2<f64>>, PyCGSpec)> {
    let s = spec.inner.clone();
    let rsymbol = py.detach(move || rust_compute_rsymbol(&s, &permutation))?;
    Ok(rsymbol_to_py(py, rsymbol))
}

/// Compute canonical basis data for a coupled gauge tree.
///
/// Computes the transformation matrix from magnetic quantum number basis to
/// outer multiplicity (OM) basis for a given CGSpec. The basis is cached for
/// efficiency in ``cgbasis.db``; a cache that cannot be read or written is
/// bypassed.
///
/// The canonical basis is only defined for CGSpecs with at least 2 external edges.
///
/// Parameters
/// ----------
/// spec : CGSpec
///     The CGSpec for which to compute the canonical basis.
///
/// Returns
/// -------
/// numpy.ndarray
///     The canonical basis transformation matrix. Shape depends on the CGSpec:
///     - For n external edges with spins j_i, shape is [d_1, d_2, ..., d_n, om_dim]
///       where d_i = 2*j_i + 1 is the dimension of the i-th edge, and om_dim
///       is the outer multiplicity dimension.
///
/// Raises
/// ------
/// ValueError
///     If the CGSpec has fewer than 2 external edges.
/// RuntimeError
///     If computation fails.
///
/// Examples
/// --------
/// >>> import yuzuha
/// >>> j_half = yuzuha.Spin(1)  # j=1/2
/// >>> spec = yuzuha.CGSpec.from_edges([
/// ...     yuzuha.Edge.incoming(j_half),
/// ...     yuzuha.Edge.incoming(j_half),
/// ...     yuzuha.Edge.incoming(j_half),
/// ...     yuzuha.Edge.incoming(j_half),
/// ... ])
/// >>> basis = yuzuha.canonical_basis(spec)
/// >>> print(basis.shape)
/// (2, 2, 2, 2, 2)
#[pyfunction]
fn canonical_basis<'py>(py: Python<'py>, spec: &PyCGSpec) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let s = spec.inner.clone();
    let basis = py.detach(move || rust_build_canonical_basis_data(&s))?;
    Ok(PyArrayDyn::from_owned_array(py, basis))
}

/// Return the Frobenius-Schur phase ``(-1)^{2j}`` for a single spin.
///
/// Parameters
/// ----------
/// spin : Spin
///     The spin quantum number.
///
/// Returns
/// -------
/// float
///     ``+1.0`` for integer spins, ``-1.0`` for half-integer spins.
///
/// Examples
/// --------
/// >>> import yuzuha
/// >>> yuzuha.fs_phase_for_spin(yuzuha.Spin(1))   # j=1/2, half-integer
/// -1.0
/// >>> yuzuha.fs_phase_for_spin(yuzuha.Spin(2))   # j=1, integer
/// 1.0
#[pyfunction]
fn fs_phase_for_spin(spin: &PySpin) -> f64 {
    rust_fs_phase_for_spin(spin.inner)
}

/// Compute the conjugate CGSpec and the cumulated Frobenius-Schur phase.
///
/// The conjugated spec has all edge directions reversed. The cumulated FS
/// phase corrects for edges in the conjugated spec that differ from the
/// canonical conjugate pattern (first ``n-1`` edges Outgoing, last edge
/// Incoming). Each such differing edge contributes a factor of ``(-1)^{2j}``.
///
/// Parameters
/// ----------
/// spec : CGSpec
///     The CGSpec to conjugate.
///
/// Returns
/// -------
/// tuple[float, CGSpec]
///     A tuple ``(phase, conj_spec)`` where ``phase`` is ``+1.0`` or ``-1.0``
///     and ``conj_spec`` has the same spins as ``spec`` with all directions
///     flipped.
///
/// Raises
/// ------
/// ValueError
///     If the conjugated edge configuration is invalid.
///
/// Examples
/// --------
/// >>> import yuzuha
/// >>> j_half = yuzuha.Spin(1)
/// >>> spec = yuzuha.CGSpec.from_edges([
/// ...     yuzuha.Edge.incoming(j_half),
/// ...     yuzuha.Edge.incoming(j_half),
/// ...     yuzuha.Edge.outgoing(yuzuha.Spin(2)),
/// ... ])
/// >>> phase, conj = yuzuha.compute_conjugate(spec)
/// >>> phase
/// 1.0
#[pyfunction]
fn compute_conjugate(spec: &PyCGSpec) -> PyResult<(f64, PyCGSpec)> {
    let (phase, conj_spec) = rust_compute_conjugate(&spec.inner)?;
    Ok((phase, PyCGSpec { inner: conj_spec }))
}

// ---------------------------------------------------------------------------
// Cache management
// ---------------------------------------------------------------------------

/// Set the cache directory for the whole process.
///
/// Outranks ``YUZUHA_CACHE_PATH`` but not an active ``TestCacheContext``.
/// ``None`` removes the override.
#[pyfunction]
#[pyo3(signature = (path))]
fn set_cache_path(path: Option<PathBuf>) {
    cache::set_cache_path(path);
}

/// Return the directory holding the cache databases for the calling thread.
#[pyfunction]
fn get_cache_dir() -> PathBuf {
    cache::cache_dir()
}

/// Close the connections of all three caches, keeping their data.
#[pyfunction]
fn reset_caches() {
    cache::reset_caches();
}

/// Delete all entries from the canonical basis, X-symbol and R-symbol caches.
#[pyfunction]
fn clear_all_caches() -> PyResult<()> {
    Ok(cache::clear_all_caches()?)
}

/// Delete all entries from the X-symbol and R-symbol caches only.
#[pyfunction]
fn clear_symbol_caches() -> PyResult<()> {
    Ok(cache::clear_symbol_caches()?)
}

/// Return statistics for all three caches.
///
/// The keys are ``'cgbasis'``, ``'xsymbol'`` and ``'rsymbol'``, each mapping to
/// a dict with ``'size'``, ``'db_path'`` and ``'db_size_bytes'``.
#[pyfunction]
fn get_cache_stats(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let all = cache::get_cache_stats()?;
    let dict = PyDict::new(py);
    dict.set_item("cgbasis", stats_to_dict(py, &all.cgbasis)?)?;
    dict.set_item("xsymbol", stats_to_dict(py, &all.xsymbol)?)?;
    dict.set_item("rsymbol", stats_to_dict(py, &all.rsymbol)?)?;
    Ok(dict)
}

/// Return the human-readable cache summary printed by ``print_cache_stats``.
#[pyfunction]
fn format_cache_stats() -> PyResult<String> {
    Ok(cache::get_cache_stats()?.to_string())
}

/// A process-wide cache that follows the cache directory, or one at a fixed path.
enum Handle<T: 'static> {
    Global(&'static T),
    Owned(T),
}

impl<T> std::ops::Deref for Handle<T> {
    type Target = T;
    fn deref(&self) -> &T {
        match self {
            Handle::Global(cache) => cache,
            Handle::Owned(cache) => cache,
        }
    }
}

/// Add the methods shared by the three cache classes, which wrap a ``Handle``,
/// to a class's single ``#[pymethods]`` block.
macro_rules! cache_class_methods {
    (impl $ty:ident { $($item:tt)* }) => {
        #[pymethods]
        impl $ty {
            $($item)*

            /// Path of the database file the next operation will use.
            #[getter]
            fn db_path(&self) -> PathBuf {
                self.inner.db_path()
            }

            /// Delete all cached entries, keeping the file and schema.
            fn clear(&self) -> PyResult<()> {
                Ok(self.inner.clear()?)
            }

            /// Return the number of cached entries.
            fn size(&self) -> PyResult<usize> {
                Ok(self.inner.size()?)
            }

            /// Return ``{'size', 'db_path', 'db_size_bytes'}`` for this cache.
            fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                stats_to_dict(py, &self.inner.stats()?)
            }

            /// Close the database connection; the next operation reopens it.
            fn close(&self) {
                self.inner.close()
            }
        }
    };
}

/// Canonical basis cache (``cgbasis.db``).
///
/// Parameters
/// ----------
/// db_path : str or os.PathLike, optional
///     Database file to use. If omitted, the process-wide cache in the
///     current cache directory is used.
#[pyclass(name = "CgBasisCache", frozen)]
pub struct PyCgBasisCache {
    inner: Handle<cache::CgBasisCache>,
}

cache_class_methods! {
impl PyCgBasisCache {
    #[new]
    #[pyo3(signature = (db_path=None))]
    fn new(db_path: Option<PathBuf>) -> Self {
        let inner = match db_path {
            Some(path) => Handle::Owned(cache::CgBasisCache::open(path)),
            None => Handle::Global(cache::cgbasis_cache()),
        };
        PyCgBasisCache { inner }
    }

    /// Return the cached canonical basis for the given external spins, or None.
    fn query<'py>(
        &self,
        py: Python<'py>,
        spins: Vec<PyRef<PySpin>>,
    ) -> PyResult<Option<Bound<'py, PyArrayDyn<f64>>>> {
        let spins: Vec<RustSpin> = spins.iter().map(|s| s.inner).collect();
        let found = self.inner.query(&spins)?;
        Ok(found.map(|data| PyArrayDyn::from_owned_array(py, data)))
    }

    /// Store a canonical basis for the given external spins.
    fn store(&self, spins: Vec<PyRef<PySpin>>, data: numpy::PyReadonlyArrayDyn<f64>) -> PyResult<()> {
        let spins: Vec<RustSpin> = spins.iter().map(|s| s.inner).collect();
        Ok(self.inner.store(&spins, &data.as_array().to_owned())?)
    }
}
}

/// X-symbol cache (``xsymbol.db``).
///
/// Parameters
/// ----------
/// db_path : str or os.PathLike, optional
///     Database file to use. If omitted, the process-wide cache in the
///     current cache directory is used.
#[pyclass(name = "XSymbolCache", frozen)]
pub struct PyXSymbolCache {
    inner: Handle<cache::XSymbolCache>,
}

cache_class_methods! {
impl PyXSymbolCache {
    #[new]
    #[pyo3(signature = (db_path=None))]
    fn new(db_path: Option<PathBuf>) -> Self {
        let inner = match db_path {
            Some(path) => Handle::Owned(cache::XSymbolCache::open(path)),
            None => Handle::Global(cache::xsymbol_cache()),
        };
        PyXSymbolCache { inner }
    }

    /// Return the cached ``(x_array, spec_c)``, or None on a miss.
    fn query<'py>(
        &self,
        py: Python<'py>,
        spec_a: &PyCGSpec,
        spec_b: &PyCGSpec,
        contraction: &PyContraction,
    ) -> PyResult<Option<(Bound<'py, PyArray3<f64>>, PyCGSpec)>> {
        let found = self.inner.query(&spec_a.inner, &spec_b.inner, &contraction.inner)?;
        Ok(found.map(|x| xsymbol_to_py(py, x)))
    }

    /// Store an X-symbol result, replacing any existing entry.
    fn store(
        &self,
        spec_a: &PyCGSpec,
        spec_b: &PyCGSpec,
        contraction: &PyContraction,
        x_data: PyReadonlyArray3<f64>,
        spec_c: &PyCGSpec,
    ) -> PyResult<()> {
        let x = XSymbol {
            data: x_data.as_array().to_owned(),
            spec_a: spec_a.inner.clone(),
            spec_b: spec_b.inner.clone(),
            spec_c: spec_c.inner.clone(),
        };
        Ok(self.inner.store(&contraction.inner, &x)?)
    }
}
}

/// R-symbol cache (``rsymbol.db``).
///
/// Parameters
/// ----------
/// db_path : str or os.PathLike, optional
///     Database file to use. If omitted, the process-wide cache in the
///     current cache directory is used.
#[pyclass(name = "RSymbolCache", frozen)]
pub struct PyRSymbolCache {
    inner: Handle<cache::RSymbolCache>,
}

cache_class_methods! {
impl PyRSymbolCache {
    #[new]
    #[pyo3(signature = (db_path=None))]
    fn new(db_path: Option<PathBuf>) -> Self {
        let inner = match db_path {
            Some(path) => Handle::Owned(cache::RSymbolCache::open(path)),
            None => Handle::Global(cache::rsymbol_cache()),
        };
        PyRSymbolCache { inner }
    }

    /// Return the cached ``(r_array, spec_permuted)``, or None on a miss.
    fn query<'py>(
        &self,
        py: Python<'py>,
        spec: &PyCGSpec,
        permutation: Vec<usize>,
    ) -> PyResult<Option<(Bound<'py, PyArray2<f64>>, PyCGSpec)>> {
        let found = self.inner.query(&spec.inner, &permutation)?;
        Ok(found.map(|r| rsymbol_to_py(py, r)))
    }

    /// Store an R-symbol result, replacing any existing entry.
    fn store(
        &self,
        spec: &PyCGSpec,
        permutation: Vec<usize>,
        r_data: PyReadonlyArray2<f64>,
        spec_permuted: &PyCGSpec,
    ) -> PyResult<()> {
        let r = RSymbol {
            data: r_data.as_array().to_owned(),
            spec_original: spec.inner.clone(),
            spec_permuted: spec_permuted.inner.clone(),
            permutation,
        };
        Ok(self.inner.store(&r)?)
    }
}
}

/// Redirects the creating thread's caches to a temporary directory until closed.
///
/// Backs ``TestCacheContext``; the redirection is thread-local, so the object
/// must be closed on the thread that created it.
#[pyclass(name = "_TestCacheGuard", unsendable)]
pub struct PyTestCacheGuard {
    guard: Option<cache::TestCacheGuard>,
    dir: PathBuf,
}

#[pymethods]
impl PyTestCacheGuard {
    #[new]
    fn new() -> Self {
        let guard = cache::TestCacheGuard::new();
        let dir = guard.dir().to_path_buf();
        PyTestCacheGuard {
            guard: Some(guard),
            dir,
        }
    }

    /// The temporary cache directory.
    #[getter]
    fn dir(&self) -> PathBuf {
        self.dir.clone()
    }

    /// Restore the previous cache directory and delete the temporary one.
    fn close(&mut self) {
        self.guard = None;
    }
}

// ---------------------------------------------------------------------------
// Database pre-computation
// ---------------------------------------------------------------------------

/// Run the canonical basis pre-computation, reporting events to ``callback``.
///
/// Backs ``yuzuha.startup_database``. Each event is a tuple whose first
/// element names its kind: ``('phase', order, total)``,
/// ``('progress', order, index, total, spins, shape)``,
/// ``('skipped', order, spins, message)``, ``('failed', order, spins, message)``
/// or ``('done', attempted, succeeded, failed)``. Returns
/// ``(attempted, succeeded, failed)``. If the callback raises, later events
/// are not delivered and the exception propagates after the sweep.
#[pyfunction(name = "_startup_database")]
fn startup_database_raw(
    py: Python<'_>,
    special_spins: Vec<i32>,
    general_spins: Vec<i32>,
    callback: Bound<'_, PyAny>,
) -> PyResult<(usize, usize, usize)> {
    let config = StartupConfig::from_doubled(&special_spins, &general_spins)?;
    let callback = callback.unbind();
    let (report, callback_error) = py.detach(|| {
        let mut callback_error: Option<PyErr> = None;
        let report = database::startup_database(&config, |event| {
            if callback_error.is_none() {
                callback_error = Python::attach(|py| {
                    let py_event = startup_event_to_py(py, event)?;
                    callback.bind(py).call1((py_event,))?;
                    Ok(())
                })
                .err();
            }
        });
        (report, callback_error)
    });
    match callback_error {
        Some(err) => Err(err),
        None => Ok((report.attempted, report.succeeded, report.failed)),
    }
}

/// Yuzuha: SU(2) X-symbols for Tensor Networks
///
/// A library for computing SU(2) X-symbols (recoupling coefficients) for
/// arbitrary tensor network contractions using left-associative fusion trees.
///
/// Features
/// --------
/// - Compute X-symbols for arbitrary tensor network contractions
/// - Compute R-symbols for tensor edge permutations
/// - Persistent SQLite caching of canonical bases, X-symbols and R-symbols
/// - Thread-safe database connection management
/// - Real-valued Condon-Shortley convention for CG coefficients
///
/// Configuration
/// -------------
/// Set the cache directory with set_cache_path or the YUZUHA_CACHE_PATH
/// environment variable. All cache databases will be stored in this directory:
/// - cgbasis.db (canonical basis cache)
/// - xsymbol.db (X-symbol cache)
/// - rsymbol.db (R-symbol cache)
/// Default directory: .yuzuha/
///
/// Examples
/// --------
/// >>> import yuzuha
/// >>> # Create spins
/// >>> j_half = yuzuha.Spin(1)  # j=1/2
/// >>> j1 = yuzuha.Spin(2)      # j=1
/// >>>
/// >>> # Create edges
/// >>> edges_a = [
/// ...     yuzuha.Edge.incoming(j_half),
/// ...     yuzuha.Edge.incoming(j_half),
/// ...     yuzuha.Edge.outgoing(j1),
/// ... ]
/// >>> edges_b = [
/// ...     yuzuha.Edge.incoming(j1),
/// ...     yuzuha.Edge.outgoing(j_half),
/// ...     yuzuha.Edge.outgoing(j_half),
/// ... ]
/// >>> spec_a = yuzuha.CGSpec.from_edges(edges_a)
/// >>> spec_b = yuzuha.CGSpec.from_edges(edges_b)
/// >>>
/// >>> # Compute X-symbol, with caching
/// >>> contraction = yuzuha.Contraction([2], [0])
/// >>> x_array, spec_c = yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)
#[pymodule]
fn yuzuha(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyDirection>()?;
    m.add_class::<PySpin>()?;
    m.add_class::<PyEdge>()?;
    m.add_class::<PyCGSpec>()?;
    m.add_class::<PyContraction>()?;
    m.add_class::<PyCgBasisCache>()?;
    m.add_class::<PyXSymbolCache>()?;
    m.add_class::<PyRSymbolCache>()?;
    m.add_class::<PyTestCacheGuard>()?;
    m.add_function(wrap_pyfunction!(compute_xsymbol, m)?)?;
    m.add_function(wrap_pyfunction!(compute_rsymbol, m)?)?;
    m.add_function(wrap_pyfunction!(fetch_xsymbol, m)?)?;
    m.add_function(wrap_pyfunction!(fetch_rsymbol, m)?)?;
    m.add_function(wrap_pyfunction!(canonical_basis, m)?)?;
    m.add_function(wrap_pyfunction!(fs_phase_for_spin, m)?)?;
    m.add_function(wrap_pyfunction!(compute_conjugate, m)?)?;
    m.add_function(wrap_pyfunction!(set_cache_path, m)?)?;
    m.add_function(wrap_pyfunction!(get_cache_dir, m)?)?;
    m.add_function(wrap_pyfunction!(reset_caches, m)?)?;
    m.add_function(wrap_pyfunction!(clear_all_caches, m)?)?;
    m.add_function(wrap_pyfunction!(clear_symbol_caches, m)?)?;
    m.add_function(wrap_pyfunction!(get_cache_stats, m)?)?;
    m.add_function(wrap_pyfunction!(format_cache_stats, m)?)?;
    m.add_function(wrap_pyfunction!(startup_database_raw, m)?)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

fn xsymbol_to_py(py: Python<'_>, x: XSymbol) -> (Bound<'_, PyArray3<f64>>, PyCGSpec) {
    (
        PyArray3::from_owned_array(py, x.data),
        PyCGSpec { inner: x.spec_c },
    )
}

fn rsymbol_to_py(py: Python<'_>, r: RSymbol) -> (Bound<'_, PyArray2<f64>>, PyCGSpec) {
    (
        PyArray2::from_owned_array(py, r.data),
        PyCGSpec {
            inner: r.spec_permuted,
        },
    )
}

fn stats_to_dict<'py>(py: Python<'py>, stats: &cache::CacheStats) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("size", stats.size)?;
    dict.set_item("db_path", stats.db_path.to_string_lossy())?;
    dict.set_item("db_size_bytes", stats.db_size_bytes)?;
    Ok(dict)
}

fn error_message(py: Python<'_>, err: &YuzuhaError) -> String {
    PyErr::from(err.clone()).value(py).to_string()
}

fn spins_to_py(spins: &[RustSpin]) -> Vec<PySpin> {
    spins.iter().map(|&inner| PySpin { inner }).collect()
}

/// Convert a startup event to the tuple passed to the Python callback.
fn startup_event_to_py<'py>(py: Python<'py>, event: &StartupEvent) -> PyResult<Bound<'py, PyAny>> {
    use pyo3::IntoPyObjectExt;
    match event {
        StartupEvent::Phase { order, total } => ("phase", *order, *total).into_bound_py_any(py),
        StartupEvent::Progress {
            order,
            index,
            total,
            spins,
            shape,
        } => (
            "progress",
            *order,
            *index,
            *total,
            spins_to_py(spins),
            shape.clone(),
        )
            .into_bound_py_any(py),
        StartupEvent::Skipped {
            order,
            spins,
            error,
        } => (
            "skipped",
            *order,
            spins_to_py(spins),
            error_message(py, error),
        )
            .into_bound_py_any(py),
        StartupEvent::Failed {
            order,
            spins,
            error,
        } => (
            "failed",
            *order,
            spins_to_py(spins),
            error_message(py, error),
        )
            .into_bound_py_any(py),
        StartupEvent::Done(report) => {
            ("done", report.attempted, report.succeeded, report.failed).into_bound_py_any(py)
        }
    }
}
