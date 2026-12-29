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

//! Shared fixtures for the integration test suite.
//!
//! Helpers live here when more than one `tests/rust/*.rs` module needs them.
//! Module-specific scaffolding stays in the module that uses it.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

use yuzuha::core::{CGSpec, Edge, Spin};

/// Serializes the tests that redirect the cache through `YUZUHA_CACHE_PATH`.
static CACHE_ENV_LOCK: Mutex<()> = Mutex::new(());

/// Point the cache at a private temporary directory for every thread.
///
/// `TestCacheGuard` is the right tool for a single-threaded test, but its
/// override is thread-local, so a test that spawns workers and expects them to
/// share one database has to set the environment variable instead. That
/// variable is process-global, and Cargo runs the integration tests as threads
/// of one process: while it is set, any test that resolves a cache path
/// without a `TestCacheGuard` is silently redirected too. Holding this guard
/// serializes such tests against each other, and restores both the previous
/// value and the temporary directory on drop.
pub struct CacheEnvGuard {
    _lock: MutexGuard<'static, ()>,
    previous: Option<String>,
    dir: PathBuf,
}

impl CacheEnvGuard {
    /// Acquire the lock and redirect the cache into a fresh directory.
    pub fn new(prefix: &str) -> Self {
        // A test that panicked while holding the lock poisons it, but it also
        // restored the variable on unwind, so the state is still usable.
        let lock = CACHE_ENV_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        // A plain timestamp is not unique enough on a microsecond clock, so a
        // counter distinguishes directories created in the same instant.
        static COUNTER: AtomicU64 = AtomicU64::new(0);

        let dir = std::env::temp_dir().join(format!(
            "{prefix}_{}_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("Failed to create temp dir");

        let previous = std::env::var("YUZUHA_CACHE_PATH").ok();
        // SAFETY: `CACHE_ENV_LOCK` serializes all `CacheEnvGuard` callers against
        // one another; this test-only helper assumes other parallel tests do not
        // concurrently mutate or race on process-wide environment variables.
        unsafe {
            std::env::set_var("YUZUHA_CACHE_PATH", &dir);
        }

        CacheEnvGuard {
            _lock: lock,
            previous,
            dir,
        }
    }

    /// Directory the cache is redirected to.
    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

impl Drop for CacheEnvGuard {
    fn drop(&mut self) {
        // SAFETY: `self._lock` still holds `CACHE_ENV_LOCK` while restoring
        // `YUZUHA_CACHE_PATH`, serializing all `CacheEnvGuard` mutations (under
        // the same test-harness assumption as `CacheEnvGuard::new`).
        unsafe {
            match &self.previous {
                Some(value) => std::env::set_var("YUZUHA_CACHE_PATH", value),
                None => std::env::remove_var("YUZUHA_CACHE_PATH"),
            }
        }
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Build a spin from its doubled value, panicking on invalid input.
///
/// `j(1)` is j=1/2, `j(2)` is j=1, and so on.
pub fn j(doubled: i32) -> Spin {
    Spin::new(doubled).expect("valid doubled spin")
}

/// Build a `CGSpec` from doubled spin values, with the last edge outgoing.
pub fn create_spec(doubled_values: Vec<i32>) -> CGSpec {
    let last = doubled_values.len() - 1;
    let edges: Vec<Edge> = doubled_values
        .iter()
        .enumerate()
        .map(|(i, &doubled)| {
            let spin = j(doubled);
            if i == last {
                Edge::outgoing(spin)
            } else {
                Edge::incoming(spin)
            }
        })
        .collect();
    CGSpec::from_edges(edges).expect("edge spins must couple to j=0")
}
