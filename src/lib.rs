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

//! # Yuzuha: SU(2) X-symbols for Tensor Networks
//!
//! Yuzuha is a library for computing SU(2) X-symbols (also known as recoupling coefficients)
//! for arbitrary tensor network contractions using left-associative fusion trees.
//!
//! ## Features
//!
//! - **Clebsch-Gordan coefficients**: Real-valued Condon-Shortley convention with caching
//! - **Invariant metric**: Arrow reversal support for arbitrary edge directions
//! - **Outer multiplicity enumeration**: Systematic enumeration of internal spin configurations
//! - **X-symbols**: Full computation for arbitrary contraction patterns
//! - **R-symbols**: Tensor edge permutation transformations
//! - **Persistent caching**: SQLite caches for canonical bases, X-symbols and R-symbols
//!
//! ## Quick Start
//!
//! ```rust
//! use yuzuha::{Spin, Edge, CGSpec, Contraction, fetch_xsymbol};
//! # let _cache = yuzuha::TestCacheGuard::new();
//!
//! // Create two CG specifications with spin edges
//! let j_half = Spin::new(1).unwrap(); // j=1/2 (doubled: J=1)
//! let j1 = Spin::new(2).unwrap();     // j=1 (doubled: J=2)
//!
//! // Automatically enumerates all OM configurations
//! // Uses deterministic Condon-Shortley convention
//! // Requires at least 2 edges for canonical basis computation
//! let spec_a = CGSpec::from_edges(vec![
//!     Edge::incoming(j_half),
//!     Edge::incoming(j_half),
//!     Edge::incoming(j1),
//! ]).unwrap();
//!
//! let spec_b = CGSpec::from_edges(vec![
//!     Edge::incoming(j1),
//!     Edge::incoming(j_half),
//!     Edge::incoming(j_half),
//! ]).unwrap();
//!
//! // Contract edge 2 from spec_a (j=1) with edge 0 from spec_b (j=1)
//! // Similar to: numpy.tensordot(A, B, axes=([2], [0]))
//! let contraction = Contraction::new(&[2], &[0]);
//!
//! // Compute the X-symbol, or read it back from the cache on later calls
//! let x = fetch_xsymbol(&spec_a, &spec_b, &contraction).unwrap();
//!
//! println!("X-symbol dimensions: {:?}", x.dimensions());
//! ```
//!
//! [`compute_xsymbol`] and [`compute_rsymbol`] return the same values without touching
//! the symbol caches.
//!
//! ## Conventions
//!
//! - **Spin quantum numbers**: Stored as doubled integers (j=1/2 → J=1, j=1 → J=2)
//! - **Magnetic numbers**: Also doubled integers, M ∈ {-J, -J+2, ..., J}
//! - **Arrow directions**: Incoming (+1) and Outgoing (-1)
//! - **Fusion trees**: Left-associative by default
//! - **Sign convention**: QSpace sorted-sign for uniqueness
//!
//! ## Modules
//!
//! - [`core`]: Core data structures (Spin, Edge, CGSpec, CGTensor, etc.)
//! - [`primitives`]: CG coefficients, metric, triangle rules
//! - [`builders`]: OM enumeration, atomic builders (CG3, connectors),
//!                 canonical basis construction, X-symbol and R-symbol computation
//! - [`cache`]: Cache location, the three SQLite caches, statistics and test isolation
//! - [`database`]: Pre-population of the canonical basis cache at startup

pub mod builders;
pub mod cache;
pub mod core;
pub mod database;
pub mod error;
pub mod primitives;

// Python bindings (only when python feature is enabled)
#[cfg(feature = "python")]
pub mod bindings;

// Re-export commonly used types
pub use builders::{
    build_canonical_basis_data, build_cg3, compute_rsymbol, compute_xsymbol, enumerate_alpha,
    fetch_rsymbol, fetch_xsymbol, om_dimension, RSymbol, XSymbol,
};
pub use cache::{
    clear_all_caches, clear_symbol_caches, get_cache_stats, print_cache_stats, reset_caches,
    set_cache_path, TestCacheGuard,
};
pub use core::{CGSpec, CGTensor, Contraction, Direction, Edge, MagneticNumber, Spin};
pub use database::{startup_database, StartupConfig, StartupEvent, StartupReport};
pub use error::{Result, YuzuhaError};
