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

//! Cached X-symbol and R-symbol computation
//!
//! [`fetch_xsymbol`] and [`fetch_rsymbol`] return the same values as
//! [`compute_xsymbol`] and [`compute_rsymbol`], reading them from the
//! persistent caches when available and storing them otherwise.

use crate::builders::rsymbol::validate_permutation;
use crate::builders::{RSymbol, XSymbol, compute_rsymbol, compute_xsymbol};
use crate::cache::{rsymbol_cache, xsymbol_cache};
use crate::core::{CGSpec, Contraction};
use crate::error::Result;

/// Compute the X-symbol for contracting two CG tensors, with caching.
///
/// Returns the same value as [`compute_xsymbol`]. The first call for a given
/// `(spec_a, spec_b, contraction)` computes and stores the result in
/// `xsymbol.db`; later calls read it back. A cache that cannot be read or
/// written is bypassed, so cache failures never surface as errors.
///
/// # Errors
/// The errors of [`compute_xsymbol`], e.g. for an invalid contraction.
///
/// # Example
/// ```rust
/// # let _guard = yuzuha::TestCacheGuard::new();
/// use yuzuha::{fetch_xsymbol, CGSpec, Contraction, Edge, Spin};
///
/// let j_half = Spin::new(1).unwrap();
/// let j1 = Spin::new(2).unwrap();
/// let spec_a = CGSpec::from_edges(vec![
///     Edge::incoming(j_half), Edge::incoming(j_half), Edge::outgoing(j1),
/// ]).unwrap();
/// let spec_b = CGSpec::from_edges(vec![
///     Edge::incoming(j1), Edge::outgoing(j_half), Edge::outgoing(j_half),
/// ]).unwrap();
///
/// let x = fetch_xsymbol(&spec_a, &spec_b, &Contraction::new(&[2], &[0])).unwrap();
/// assert_eq!(x.dimensions(), (1, 1, 2));
/// ```
pub fn fetch_xsymbol(
    spec_a: &CGSpec,
    spec_b: &CGSpec,
    contraction: &Contraction,
) -> Result<XSymbol> {
    // Validate before touching the cache so invalid inputs fail fast and
    // cannot be satisfied by a stale entry from an older on-disk cache.
    contraction.validate(spec_a, spec_b)?;

    let cache = xsymbol_cache();
    if let Ok(Some(cached)) = cache.query(spec_a, spec_b, contraction) {
        return Ok(cached);
    }
    let xsymbol = compute_xsymbol(spec_a, spec_b, contraction)?;
    let _ = cache.store(contraction, &xsymbol);
    Ok(xsymbol)
}

/// Compute the R-symbol for permuting the edges of a CG tensor, with caching.
///
/// Returns the same value as [`compute_rsymbol`]. The first call for a given
/// `(spec, permutation)` computes and stores the result in `rsymbol.db`;
/// later calls read it back. A cache that cannot be read or written is
/// bypassed, so cache failures never surface as errors.
///
/// # Errors
/// The errors of [`compute_rsymbol`], e.g. for an invalid permutation.
///
/// # Example
/// ```rust
/// # let _guard = yuzuha::TestCacheGuard::new();
/// use yuzuha::{fetch_rsymbol, CGSpec, Edge, Spin};
///
/// let j_half = Spin::new(1).unwrap();
/// let spec = CGSpec::from_edges(vec![Edge::incoming(j_half); 4]).unwrap();
///
/// let r = fetch_rsymbol(&spec, &[1, 0, 2, 3]).unwrap();
/// assert_eq!(r.dimensions(), (2, 2));
/// ```
pub fn fetch_rsymbol(spec: &CGSpec, permutation: &[usize]) -> Result<RSymbol> {
    // Validate before touching the cache so invalid permutations fail fast and
    // match `compute_rsymbol` regardless of existing on-disk cache contents.
    validate_permutation(spec, permutation)?;

    let cache = rsymbol_cache();
    if let Ok(Some(cached)) = cache.query(spec, permutation) {
        return Ok(cached);
    }
    let rsymbol = compute_rsymbol(spec, permutation)?;
    let _ = cache.store(&rsymbol);
    Ok(rsymbol)
}
