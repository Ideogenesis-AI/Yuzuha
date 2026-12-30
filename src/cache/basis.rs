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

//! Canonical basis cache (`cgbasis.db`)
//!
//! Basis arrays are stored in `.npy` format, keyed by the external spins.
//! Directions are not part of the key: the stored tensor uses the canonical
//! arrow pattern and other patterns are derived from it on retrieval.

use super::store::{
    DbHandle, cache_error, deserialize_array, encode_spins, impl_cache_management, serialize_array,
};
use crate::core::Spin;
use crate::error::Result;
use ndarray::{ArrayD, IxDyn};
use rusqlite::{OptionalExtension, params};
use std::path::PathBuf;

const TABLE: &str = "cgbasis";
const SCHEMA: &str = "CREATE TABLE IF NOT EXISTS cgbasis (
    spins BLOB PRIMARY KEY,
    data BLOB NOT NULL
)";

/// Cache of canonical basis arrays.
pub struct CgBasisCache {
    db: DbHandle,
}

static CGBASIS_CACHE: CgBasisCache = CgBasisCache {
    db: DbHandle::in_cache_dir("cgbasis.db", TABLE, SCHEMA),
};

/// The process-wide canonical basis cache, stored in the cache directory.
pub fn cgbasis_cache() -> &'static CgBasisCache {
    &CGBASIS_CACHE
}

impl CgBasisCache {
    /// A cache backed by the database file at `path`, independent of the
    /// cache directory.
    pub fn open(path: impl Into<PathBuf>) -> Self {
        CgBasisCache {
            db: DbHandle::at(path.into(), TABLE, SCHEMA),
        }
    }

    /// Look up the canonical basis for `spins`.
    ///
    /// # Errors
    /// Returns [`crate::error::YuzuhaError::CacheError`] if the database cannot
    /// be opened, queried, or if the stored array cannot be deserialized.
    pub fn query(&self, spins: &[Spin]) -> Result<Option<ArrayD<f64>>> {
        let key = encode_spins(spins);
        let bytes: Option<Vec<u8>> = self.db.with_conn(|conn| {
            conn.prepare_cached("SELECT data FROM cgbasis WHERE spins = ?")
                .map_err(cache_error("Failed to prepare query"))?
                .query_row(params![key], |row| row.get(0))
                .optional()
                .map_err(cache_error("Query failed"))
        })?;
        bytes.map(|b| deserialize_array::<IxDyn>(&b)).transpose()
    }

    /// Store the canonical basis for `spins`, replacing any existing entry.
    ///
    /// # Errors
    /// Returns [`crate::error::YuzuhaError::CacheError`] if the array cannot be
    /// serialized or the database cannot be opened or written.
    pub fn store(&self, spins: &[Spin], data: &ArrayD<f64>) -> Result<()> {
        let key = encode_spins(spins);
        let value = serialize_array(data)?;
        self.db.with_conn(|conn| {
            conn.execute(
                "INSERT OR REPLACE INTO cgbasis (spins, data) VALUES (?1, ?2)",
                params![key, value],
            )
            .map_err(cache_error("Failed to insert data"))?;
            Ok(())
        })
    }
}

impl_cache_management!(CgBasisCache);

/// Query the process-wide cache for the canonical basis of `spins`.
///
/// # Errors
/// Returns [`crate::error::YuzuhaError::CacheError`] if [`CgBasisCache::query`]
/// fails.
pub fn query_canonical_basis(spins: &[Spin]) -> Result<Option<ArrayD<f64>>> {
    cgbasis_cache().query(spins)
}

/// Store a canonical basis in the process-wide cache.
///
/// # Errors
/// Returns [`crate::error::YuzuhaError::CacheError`] if [`CgBasisCache::store`]
/// fails.
pub fn store_canonical_basis(spins: &[Spin], data: &ArrayD<f64>) -> Result<()> {
    cgbasis_cache().store(spins, data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::TestCacheGuard;
    use crate::error::YuzuhaError;
    use ndarray::arr2;

    fn unique_dir(prefix: &str) -> PathBuf {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        std::env::temp_dir().join(format!(
            "{prefix}_{}_{}",
            std::process::id(),
            COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ))
    }

    #[test]
    fn test_cache_store_and_query() {
        let _guard = TestCacheGuard::new();

        let j1 = Spin::new(2).unwrap();
        let spins = vec![j1, j1, j1];
        let array = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();

        store_canonical_basis(&spins, &array).unwrap();

        let retrieved = query_canonical_basis(&spins).unwrap().unwrap();
        assert_eq!(array, retrieved);
    }

    #[test]
    fn test_cache_miss() {
        let _guard = TestCacheGuard::new();

        let j1 = Spin::new(2).unwrap();
        assert!(query_canonical_basis(&[j1, j1, j1]).unwrap().is_none());
    }

    #[test]
    fn test_open_creates_missing_parent_directory() {
        let root = unique_dir("yuzuha_open_db");
        let db_path = root.join("nested").join("cgbasis.db");
        assert!(!db_path.parent().unwrap().exists());

        let cache = CgBasisCache::open(&db_path);
        assert_eq!(cache.size().unwrap(), 0);
        assert!(db_path.exists());

        cache.close();
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn test_open_reports_unusable_parent_directory() {
        // A regular file cannot act as a parent directory, so create_dir_all fails.
        let blocker = unique_dir("yuzuha_blocker");
        std::fs::write(&blocker, b"not a directory").unwrap();

        let err = CgBasisCache::open(blocker.join("cgbasis.db"))
            .size()
            .unwrap_err();
        match err {
            YuzuhaError::CacheError(msg) => {
                assert!(
                    msg.contains("Failed to create cache directory"),
                    "got: {msg}"
                )
            }
            other => panic!("expected CacheError, got {other:?}"),
        }

        let _ = std::fs::remove_file(&blocker);
    }

    #[test]
    fn test_query_reports_unreadable_row() {
        let _guard = TestCacheGuard::new();

        let j1 = Spin::new(2).unwrap();
        let spins = vec![j1, j1];
        let key = encode_spins(&spins);

        // SQLite is dynamically typed, so a non-blob slips past the schema and
        // only fails when the row is read back as bytes.
        cgbasis_cache()
            .db
            .with_conn(|conn| {
                conn.execute(
                    "INSERT OR REPLACE INTO cgbasis (spins, data) VALUES (?1, 42)",
                    params![key],
                )
                .unwrap();
                Ok(())
            })
            .unwrap();

        let err = query_canonical_basis(&spins).unwrap_err();
        match err {
            YuzuhaError::CacheError(msg) => assert!(msg.contains("Query failed"), "got: {msg}"),
            other => panic!("expected CacheError, got {other:?}"),
        }
    }

    #[test]
    fn test_connection_reopens_when_path_changes() {
        let first = TestCacheGuard::new();
        let j1 = Spin::new(2).unwrap();
        let spins = vec![j1, j1, j1];
        let array = arr2(&[[1.0, 2.0], [3.0, 4.0]]).into_dyn();
        store_canonical_basis(&spins, &array).unwrap();
        assert_eq!(cgbasis_cache().db_path(), first.dir().join("cgbasis.db"));

        // A nested guard repoints the thread-local path. The cached connection
        // must be discarded, so the entry written above is no longer visible.
        {
            let second = TestCacheGuard::new();
            assert_ne!(second.dir(), first.dir());
            assert_eq!(cgbasis_cache().db_path(), second.dir().join("cgbasis.db"));
            assert!(query_canonical_basis(&spins).unwrap().is_none());
        }

        // Dropping the inner guard restores the outer directory.
        assert_eq!(query_canonical_basis(&spins).unwrap().unwrap(), array);
    }
}
