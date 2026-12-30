// Copyright (C) 2026 Changkai Zhang.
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

//! Persistent SQLite caches
//!
//! Yuzuha keeps three databases in one cache directory (see [`cache_dir`]):
//!
//! | Cache | File | Key | Value |
//! |-------|------|-----|-------|
//! | [`CgBasisCache`] | `cgbasis.db` | external spins | canonical basis array |
//! | [`XSymbolCache`] | `xsymbol.db` | `(spec_a, spec_b, contraction)` | `(X array, spec_c)` |
//! | [`RSymbolCache`] | `rsymbol.db` | `(spec, permutation)` | `(R array, spec_permuted)` |
//!
//! Arrays are stored in `.npy` format. The caches are thread-safe and are
//! filled transparently by [`build_canonical_basis_data`](crate::build_canonical_basis_data),
//! [`fetch_xsymbol`](crate::fetch_xsymbol) and [`fetch_rsymbol`](crate::fetch_rsymbol).

mod basis;
mod guard;
mod path;
mod stats;
mod store;
mod symbols;

pub use basis::{CgBasisCache, cgbasis_cache, query_canonical_basis, store_canonical_basis};
pub use guard::TestCacheGuard;
pub use path::{CACHE_PATH_ENV, DEFAULT_CACHE_DIR, cache_dir, set_cache_path};
pub use stats::{AllCacheStats, CacheStats, format_size};
pub use symbols::{RSymbolCache, XSymbolCache, rsymbol_cache, xsymbol_cache};

use crate::error::Result;

/// Close the connections of all three process-wide caches.
///
/// Stored data is untouched; the next operation on each cache reopens its
/// database at the then-current cache directory.
pub fn reset_caches() {
    cgbasis_cache().close();
    xsymbol_cache().close();
    rsymbol_cache().close();
}

/// Delete all entries from the canonical basis, X-symbol and R-symbol caches.
///
/// The database files and their schema are kept.
///
/// # Errors
/// Returns [`crate::error::YuzuhaError::CacheError`] if any cache database
/// cannot be opened or cleared.
pub fn clear_all_caches() -> Result<()> {
    cgbasis_cache().clear()?;
    clear_symbol_caches()
}

/// Delete all entries from the X-symbol and R-symbol caches only.
///
/// The canonical basis cache is left intact, so later symbol computations
/// still avoid rebuilding bases.
///
/// # Errors
/// Returns [`crate::error::YuzuhaError::CacheError`] if either symbol cache
/// database cannot be opened or cleared.
pub fn clear_symbol_caches() -> Result<()> {
    xsymbol_cache().clear()?;
    rsymbol_cache().clear()
}

/// Statistics for all three process-wide caches.
///
/// # Errors
/// Returns [`crate::error::YuzuhaError::CacheError`] if any cache database
/// cannot be opened or queried.
pub fn get_cache_stats() -> Result<AllCacheStats> {
    Ok(AllCacheStats {
        cgbasis: cgbasis_cache().stats()?,
        xsymbol: xsymbol_cache().stats()?,
        rsymbol: rsymbol_cache().stats()?,
    })
}

/// Print a human-readable summary of [`get_cache_stats`] to standard output.
///
/// # Errors
/// Returns [`crate::error::YuzuhaError::CacheError`] if [`get_cache_stats`]
/// fails.
pub fn print_cache_stats() -> Result<()> {
    println!("{}", get_cache_stats()?);
    Ok(())
}
