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

//! Builder functions for SU(2) tensor networks
//!
//! Provides atomic builders (CG3, connectors), OM enumeration, canonical basis
//! construction, and X-symbol and R-symbol computation, uncached and cached.

pub mod atomic;
#[expect(clippy::module_inception)]
pub mod builders;
pub mod dualize;
pub mod fetch;
pub mod om_basis;
pub mod rsymbol;
pub mod xsymbol;

// API exports
pub use atomic::{build_cg3, build_connector};
pub use builders::build_canonical_basis_data;
pub use fetch::{fetch_rsymbol, fetch_xsymbol};
pub use om_basis::{enumerate_alpha, om_dimension};
pub use rsymbol::{RSymbol, compute_rsymbol};
pub use xsymbol::{XSymbol, compute_xsymbol};

// Also available at its original location.
pub use crate::cache::TestCacheGuard;
