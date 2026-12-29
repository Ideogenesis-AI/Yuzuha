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

//! X-symbol (`xsymbol.db`) and R-symbol (`rsymbol.db`) caches
//!
//! Keys are the edge spins and directions of the input specs plus the
//! contraction axes or permutation. Internal spins are not part of the key
//! because the computed symbols depend only on the edges.

use super::store::{
    DbHandle, cache_error, decode_spec, deserialize_array, encode_indices, encode_spec,
    impl_cache_management, serialize_array,
};
use crate::builders::{RSymbol, XSymbol};
use crate::core::{CGSpec, Contraction};
use crate::error::{Result, YuzuhaError};
use ndarray::{Ix2, Ix3};
use rusqlite::{OptionalExtension, params};
use std::path::PathBuf;

const X_TABLE: &str = "xsymbol_cache";
const X_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS xsymbol_cache (
    spec_a_spins BLOB NOT NULL,
    spec_a_dirs BLOB NOT NULL,
    spec_b_spins BLOB NOT NULL,
    spec_b_dirs BLOB NOT NULL,
    contraction_axes_a BLOB NOT NULL,
    contraction_axes_b BLOB NOT NULL,
    x_data BLOB NOT NULL,
    spec_c_spins BLOB NOT NULL,
    spec_c_dirs BLOB NOT NULL,
    PRIMARY KEY (spec_a_spins, spec_a_dirs, spec_b_spins, spec_b_dirs,
                 contraction_axes_a, contraction_axes_b)
)";

const R_TABLE: &str = "rsymbol_cache";
const R_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS rsymbol_cache (
    spec_spins BLOB NOT NULL,
    spec_dirs BLOB NOT NULL,
    permutation BLOB NOT NULL,
    r_data BLOB NOT NULL,
    spec_permuted_spins BLOB NOT NULL,
    spec_permuted_dirs BLOB NOT NULL,
    PRIMARY KEY (spec_spins, spec_dirs, permutation)
)";

/// Cache of X-symbols, keyed by `(spec_a, spec_b, contraction)`.
pub struct XSymbolCache {
    db: DbHandle,
}

/// Cache of R-symbols, keyed by `(spec, permutation)`.
pub struct RSymbolCache {
    db: DbHandle,
}

static XSYMBOL_CACHE: XSymbolCache = XSymbolCache {
    db: DbHandle::in_cache_dir("xsymbol.db", X_TABLE, X_SCHEMA),
};

static RSYMBOL_CACHE: RSymbolCache = RSymbolCache {
    db: DbHandle::in_cache_dir("rsymbol.db", R_TABLE, R_SCHEMA),
};

/// The process-wide X-symbol cache, stored in the cache directory.
pub fn xsymbol_cache() -> &'static XSymbolCache {
    &XSYMBOL_CACHE
}

/// The process-wide R-symbol cache, stored in the cache directory.
pub fn rsymbol_cache() -> &'static RSymbolCache {
    &RSYMBOL_CACHE
}

impl XSymbolCache {
    /// A cache backed by the database file at `path`, independent of the
    /// cache directory.
    pub fn open(path: impl Into<PathBuf>) -> Self {
        XSymbolCache {
            db: DbHandle::at(path.into(), X_TABLE, X_SCHEMA),
        }
    }

    /// Look up the X-symbol for contracting `spec_a` with `spec_b`.
    ///
    /// # Errors
    /// Returns [`YuzuhaError::CacheError`] if the key cannot be encoded, the
    /// database cannot be opened or queried, or the stored entry is malformed
    /// or has an unexpected shape.
    pub fn query(
        &self,
        spec_a: &CGSpec,
        spec_b: &CGSpec,
        contraction: &Contraction,
    ) -> Result<Option<XSymbol>> {
        let (a_spins, a_dirs) = encode_spec(spec_a);
        let (b_spins, b_dirs) = encode_spec(spec_b);
        let axes_a = encode_indices(&contraction.axes_a)?;
        let axes_b = encode_indices(&contraction.axes_b)?;

        let row: Option<(Vec<u8>, Vec<u8>, Vec<u8>)> = self.db.with_conn(|conn| {
            conn.prepare_cached(
                "SELECT x_data, spec_c_spins, spec_c_dirs
                 FROM xsymbol_cache
                 WHERE spec_a_spins = ? AND spec_a_dirs = ?
                   AND spec_b_spins = ? AND spec_b_dirs = ?
                   AND contraction_axes_a = ? AND contraction_axes_b = ?",
            )
            .map_err(cache_error("Failed to prepare query"))?
            .query_row(
                params![a_spins, a_dirs, b_spins, b_dirs, axes_a, axes_b],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()
            .map_err(cache_error("Query failed"))
        })?;

        let Some((data, c_spins, c_dirs)) = row else {
            return Ok(None);
        };
        let data = deserialize_array::<Ix3>(&data)?;
        let spec_c = decode_spec(&c_spins, &c_dirs)?;
        check_shape(
            data.shape(),
            &[
                spec_a.om_dimension(),
                spec_b.om_dimension(),
                spec_c.om_dimension(),
            ],
        )?;
        Ok(Some(XSymbol {
            data,
            spec_a: spec_a.clone(),
            spec_b: spec_b.clone(),
            spec_c,
        }))
    }

    /// Store `xsymbol`, computed with `contraction`, replacing any existing entry.
    ///
    /// # Errors
    /// Returns [`YuzuhaError::CacheError`] if the key or array cannot be
    /// encoded or the database cannot be opened or written.
    pub fn store(&self, contraction: &Contraction, xsymbol: &XSymbol) -> Result<()> {
        let (a_spins, a_dirs) = encode_spec(&xsymbol.spec_a);
        let (b_spins, b_dirs) = encode_spec(&xsymbol.spec_b);
        let (c_spins, c_dirs) = encode_spec(&xsymbol.spec_c);
        let axes_a = encode_indices(&contraction.axes_a)?;
        let axes_b = encode_indices(&contraction.axes_b)?;
        let data = serialize_array(&xsymbol.data)?;

        self.db.with_conn(|conn| {
            conn.execute(
                "INSERT OR REPLACE INTO xsymbol_cache
                 (spec_a_spins, spec_a_dirs, spec_b_spins, spec_b_dirs,
                  contraction_axes_a, contraction_axes_b, x_data, spec_c_spins, spec_c_dirs)
                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                params![
                    a_spins, a_dirs, b_spins, b_dirs, axes_a, axes_b, data, c_spins, c_dirs
                ],
            )
            .map_err(cache_error("Failed to insert data"))?;
            Ok(())
        })
    }
}

impl_cache_management!(XSymbolCache);

impl RSymbolCache {
    /// A cache backed by the database file at `path`, independent of the
    /// cache directory.
    pub fn open(path: impl Into<PathBuf>) -> Self {
        RSymbolCache {
            db: DbHandle::at(path.into(), R_TABLE, R_SCHEMA),
        }
    }

    /// Look up the R-symbol for permuting the edges of `spec`.
    ///
    /// # Errors
    /// Returns [`YuzuhaError::CacheError`] if the key cannot be encoded, the
    /// database cannot be opened or queried, or the stored entry is malformed
    /// or has an unexpected shape.
    pub fn query(&self, spec: &CGSpec, permutation: &[usize]) -> Result<Option<RSymbol>> {
        let (spins, dirs) = encode_spec(spec);
        let perm = encode_indices(permutation)?;

        let row: Option<(Vec<u8>, Vec<u8>, Vec<u8>)> = self.db.with_conn(|conn| {
            conn.prepare_cached(
                "SELECT r_data, spec_permuted_spins, spec_permuted_dirs
                 FROM rsymbol_cache
                 WHERE spec_spins = ? AND spec_dirs = ? AND permutation = ?",
            )
            .map_err(cache_error("Failed to prepare query"))?
            .query_row(params![spins, dirs, perm], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })
            .optional()
            .map_err(cache_error("Query failed"))
        })?;

        let Some((data, p_spins, p_dirs)) = row else {
            return Ok(None);
        };
        let data = deserialize_array::<Ix2>(&data)?;
        let spec_permuted = decode_spec(&p_spins, &p_dirs)?;
        check_shape(
            data.shape(),
            &[spec.om_dimension(), spec_permuted.om_dimension()],
        )?;
        Ok(Some(RSymbol {
            data,
            spec_original: spec.clone(),
            spec_permuted,
            permutation: permutation.to_vec(),
        }))
    }

    /// Store `rsymbol`, replacing any existing entry.
    ///
    /// # Errors
    /// Returns [`YuzuhaError::CacheError`] if the key or array cannot be
    /// encoded or the database cannot be opened or written.
    pub fn store(&self, rsymbol: &RSymbol) -> Result<()> {
        let (spins, dirs) = encode_spec(&rsymbol.spec_original);
        let (p_spins, p_dirs) = encode_spec(&rsymbol.spec_permuted);
        let perm = encode_indices(&rsymbol.permutation)?;
        let data = serialize_array(&rsymbol.data)?;

        self.db.with_conn(|conn| {
            conn.execute(
                "INSERT OR REPLACE INTO rsymbol_cache
                 (spec_spins, spec_dirs, permutation, r_data,
                  spec_permuted_spins, spec_permuted_dirs)
                 VALUES (?, ?, ?, ?, ?, ?)",
                params![spins, dirs, perm, data, p_spins, p_dirs],
            )
            .map_err(cache_error("Failed to insert data"))?;
            Ok(())
        })
    }
}

impl_cache_management!(RSymbolCache);

fn check_shape(found: &[usize], expected: &[usize]) -> Result<()> {
    if found == expected {
        Ok(())
    } else {
        Err(YuzuhaError::CacheError(format!(
            "Cached array has shape {found:?}, expected {expected:?}"
        )))
    }
}
