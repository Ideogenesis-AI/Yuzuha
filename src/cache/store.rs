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

//! Shared SQLite plumbing for the cache databases
//!
//! Each database is wrapped in a [`DbHandle`] that owns one lazily opened
//! connection behind a mutex and reopens it whenever the resolved path
//! changes. The encoders here define the on-disk byte layout of keys and
//! values, which must stay stable for existing cache files to remain readable.

use super::path::cache_dir;
use super::stats::CacheStats;
use crate::core::{CGSpec, Direction, Edge, Spin};
use crate::error::{Result, YuzuhaError};
use ndarray::{Array, ArrayBase, Data, Dimension};
use ndarray_npy::{ReadNpyExt, WriteNpyExt};
use rusqlite::Connection;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

/// Where a database file lives.
enum Location {
    /// A file name inside the resolved cache directory, re-resolved on every use.
    CacheDir(&'static str),
    /// A fixed path chosen by the caller.
    Fixed(PathBuf),
}

/// One cache database: its location, table, and a lazily opened connection.
pub(crate) struct DbHandle {
    location: Location,
    table: &'static str,
    schema: &'static str,
    conn: Mutex<Option<(PathBuf, Connection)>>,
}

/// Wrap a SQLite error in [`YuzuhaError::CacheError`] with a short context label.
pub(crate) fn cache_error(context: &str) -> impl Fn(rusqlite::Error) -> YuzuhaError + '_ {
    move |e| YuzuhaError::CacheError(format!("{context}: {e}"))
}

impl DbHandle {
    /// A database named `file_name` in the cache directory.
    pub(crate) const fn in_cache_dir(
        file_name: &'static str,
        table: &'static str,
        schema: &'static str,
    ) -> Self {
        DbHandle {
            location: Location::CacheDir(file_name),
            table,
            schema,
            conn: Mutex::new(None),
        }
    }

    /// A database at a fixed path.
    pub(crate) fn at(path: PathBuf, table: &'static str, schema: &'static str) -> Self {
        DbHandle {
            location: Location::Fixed(path),
            table,
            schema,
            conn: Mutex::new(None),
        }
    }

    /// The path the next operation will use.
    pub(crate) fn db_path(&self) -> PathBuf {
        match &self.location {
            Location::CacheDir(file_name) => cache_dir().join(file_name),
            Location::Fixed(path) => path.clone(),
        }
    }

    /// Run `f` on the connection, opening it first if needed.
    ///
    /// The connection is reopened whenever the resolved path differs from the
    /// one it was opened on, which is what makes test isolation work.
    pub(crate) fn with_conn<T>(&self, f: impl FnOnce(&Connection) -> Result<T>) -> Result<T> {
        let mut guard = self.lock();
        let path = self.db_path();
        if guard
            .as_ref()
            .is_none_or(|(open_path, _)| *open_path != path)
        {
            *guard = None;
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    YuzuhaError::CacheError(format!("Failed to create cache directory: {e}"))
                })?;
            }
            let conn = Connection::open(&path).map_err(cache_error("Failed to open database"))?;
            conn.execute(self.schema, [])
                .map_err(cache_error("Failed to create table"))?;
            *guard = Some((path, conn));
        }
        let (_, conn) = guard.as_ref().expect("connection was just opened");
        f(conn)
    }

    /// Delete every entry, keeping the file and schema.
    pub(crate) fn clear(&self) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute(&format!("DELETE FROM {}", self.table), [])
                .map_err(cache_error("Failed to clear cache"))?;
            Ok(())
        })
    }

    /// Number of stored entries.
    pub(crate) fn size(&self) -> Result<usize> {
        self.with_conn(|conn| {
            conn.query_row(&format!("SELECT COUNT(*) FROM {}", self.table), [], |row| {
                row.get::<_, i64>(0)
            })
            .map(|n| n as usize)
            .map_err(cache_error("Failed to count entries"))
        })
    }

    /// Entry count, path and file size.
    pub(crate) fn stats(&self) -> Result<CacheStats> {
        let size = self.size()?;
        let db_path = self.db_path();
        // An unlinked file is still readable through the open connection,
        // but it no longer occupies a size on disk under this path.
        let db_size_bytes = std::fs::metadata(&db_path).map(|m| m.len()).unwrap_or(0);
        Ok(CacheStats {
            size,
            db_path,
            db_size_bytes,
        })
    }

    /// Close the connection; the next operation reopens it.
    pub(crate) fn close(&self) {
        *self.lock() = None;
    }

    fn lock(&self) -> MutexGuard<'_, Option<(PathBuf, Connection)>> {
        // A panic while holding the lock cannot leave the connection half
        // updated, so a poisoned lock is still safe to use.
        self.conn
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// Management methods shared by the cache types, which all wrap a `db: DbHandle`.
macro_rules! impl_cache_management {
    ($ty:ty) => {
        impl $ty {
            /// Path of the database file the next operation will use.
            pub fn db_path(&self) -> std::path::PathBuf {
                self.db.db_path()
            }

            /// Delete all cached entries, keeping the file and schema.
            ///
            /// # Errors
            /// Returns [`crate::error::YuzuhaError::CacheError`] if the database
            /// cannot be opened or cleared.
            pub fn clear(&self) -> $crate::error::Result<()> {
                self.db.clear()
            }

            /// Number of cached entries.
            ///
            /// # Errors
            /// Returns [`crate::error::YuzuhaError::CacheError`] if the database
            /// cannot be opened or queried.
            pub fn size(&self) -> $crate::error::Result<usize> {
                self.db.size()
            }

            /// Entry count, database path and file size.
            ///
            /// # Errors
            /// Returns [`crate::error::YuzuhaError::CacheError`] if the database
            /// cannot be opened or queried.
            pub fn stats(&self) -> $crate::error::Result<$crate::cache::CacheStats> {
                self.db.stats()
            }

            /// Close the database connection; the next operation reopens it.
            pub fn close(&self) {
                self.db.close()
            }
        }
    };
}

pub(crate) use impl_cache_management;

/// Serialize an array to `.npy` bytes.
pub(crate) fn serialize_array<S, D>(array: &ArrayBase<S, D>) -> Result<Vec<u8>>
where
    S: Data<Elem = f64>,
    D: Dimension,
{
    let mut buf = Vec::new();
    array
        .write_npy(&mut buf)
        .map_err(|e| YuzuhaError::CacheError(format!("Failed to serialize array: {e}")))?;
    Ok(buf)
}

/// Deserialize `.npy` bytes into an array of the requested dimensionality.
pub(crate) fn deserialize_array<D: Dimension>(bytes: &[u8]) -> Result<Array<f64, D>> {
    Array::<f64, D>::read_npy(Cursor::new(bytes))
        .map_err(|e| YuzuhaError::CacheError(format!("Failed to deserialize array: {e}")))
}

/// Doubled spins as consecutive little-endian `i32`.
pub(crate) fn encode_spins<'a>(spins: impl IntoIterator<Item = &'a Spin>) -> Vec<u8> {
    spins
        .into_iter()
        .flat_map(|s| s.twice().to_le_bytes())
        .collect()
}

/// Edge spins and edge direction signs (`+1`/`-1` as `i8`) of a spec.
pub(crate) fn encode_spec(spec: &CGSpec) -> (Vec<u8>, Vec<u8>) {
    let spins = encode_spins(spec.edges.iter().map(|e| &e.j));
    let dirs = spec
        .edges
        .iter()
        .map(|e| e.dir.sign() as i8 as u8)
        .collect();
    (spins, dirs)
}

/// Indices as consecutive little-endian `u32`.
pub(crate) fn encode_indices(indices: &[usize]) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(4 * indices.len());
    for &i in indices {
        let i = u32::try_from(i).map_err(|_| {
            YuzuhaError::CacheError(format!("Index {i} does not fit the cache key"))
        })?;
        bytes.extend_from_slice(&i.to_le_bytes());
    }
    Ok(bytes)
}

/// Rebuild a spec from the bytes written by [`encode_spec`].
pub(crate) fn decode_spec(spins: &[u8], dirs: &[u8]) -> Result<CGSpec> {
    if spins.len() != 4 * dirs.len() {
        return Err(YuzuhaError::CacheError(format!(
            "Malformed spec key: {} spin bytes for {} directions",
            spins.len(),
            dirs.len()
        )));
    }
    let edges = spins
        .chunks_exact(4)
        .zip(dirs)
        .map(|(spin, &dir)| {
            let twice = i32::from_le_bytes(spin.try_into().expect("chunk of four bytes"));
            Ok(Edge::new(
                Spin::new(twice)?,
                Direction::from_sign(dir as i8 as i32)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    CGSpec::from_edges(edges)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Ix2, arr2};

    fn spec(doubled: &[i32]) -> CGSpec {
        let n = doubled.len();
        CGSpec::from_edges(
            doubled
                .iter()
                .enumerate()
                .map(|(i, &d)| {
                    let j = Spin::new(d).unwrap();
                    if i + 1 < n {
                        Edge::incoming(j)
                    } else {
                        Edge::outgoing(j)
                    }
                })
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn test_array_round_trip() {
        let array = arr2(&[[1.0, 2.0], [3.0, 4.0]]);
        let bytes = serialize_array(&array).unwrap();
        let recovered: Array<f64, Ix2> = deserialize_array(&bytes).unwrap();
        assert_eq!(array, recovered);
    }

    #[test]
    fn test_deserialize_array_rejects_malformed_bytes() {
        let err = deserialize_array::<Ix2>(b"this is not a .npy payload").unwrap_err();
        match err {
            YuzuhaError::CacheError(msg) => {
                assert!(msg.contains("Failed to deserialize array"), "got: {msg}")
            }
            other => panic!("expected CacheError, got {other:?}"),
        }
    }

    #[test]
    fn test_spec_encoding_matches_the_python_layout() {
        // struct.pack('3i', 1, 1, 2) and struct.pack('3b', 1, 1, -1)
        let (spins, dirs) = encode_spec(&spec(&[1, 1, 2]));
        assert_eq!(spins, [1, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0]);
        assert_eq!(dirs, [1, 1, 0xff]);
        // struct.pack('2I', 2, 0)
        assert_eq!(encode_indices(&[2, 0]).unwrap(), [2, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn test_spec_round_trip() {
        let original = spec(&[1, 2, 1, 2]);
        let (spins, dirs) = encode_spec(&original);
        assert_eq!(decode_spec(&spins, &dirs).unwrap(), original);
    }

    #[test]
    fn test_decode_spec_rejects_mismatched_lengths() {
        assert!(matches!(
            decode_spec(&[1, 0, 0, 0], &[1, 1]),
            Err(YuzuhaError::CacheError(_))
        ));
    }
}
