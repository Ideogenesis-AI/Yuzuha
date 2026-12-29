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

//! Error types for the Yuzuha library

use thiserror::Error;

/// Errors that can occur during Yuzuha operations
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum YuzuhaError {
    /// Invalid doubled spin quantum number (must be non-negative)
    #[error("Invalid doubled spin quantum number (2j): {0}")]
    InvalidSpin(i32),

    /// Triangle inequality violated for three doubled angular momenta
    #[error("Triangle inequality violated for doubled spins: J1={0}, J2={1}, J3={2}")]
    TriangleViolation(i32, i32, i32),

    /// Doubled magnetic quantum number out of valid range `[-J, +J]`
    #[error("Magnetic number M={m} out of range for spin J={j} (doubled)")]
    InvalidMagneticNumber {
        /// Doubled spin quantum number `2j`
        j: i32,
        /// Doubled magnetic quantum number `2m`
        m: i32,
    },

    /// Contraction specification is invalid
    #[error("Invalid contraction: {0}")]
    InvalidContraction(String),

    /// Edge ID not found in CG specification
    #[error("Edge ID not found: {0}")]
    EdgeNotFound(String),

    /// Incompatible edge spins for contraction (doubled values)
    #[error("Incompatible edge spins for contraction: J1={0}, J2={1}")]
    IncompatibleEdges(i32, i32),

    /// Invalid CG specification
    #[error("Invalid CG specification: {0}")]
    InvalidCGTSpec(String),

    /// Tensor shape mismatch
    #[error("Tensor shape mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected shape description
        expected: String,
        /// Actual shape description
        actual: String,
    },

    /// Edge axis out of bounds
    #[error("Edge axis {0} out of bounds (number of edges: {1})")]
    IndexOutOfBounds(usize, usize),

    /// Cache operation error
    #[error("Cache error: {0}")]
    CacheError(String),
}

/// Result type for Yuzuha operations
pub type Result<T> = std::result::Result<T, YuzuhaError>;
