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

//! Isolated temporary caches for tests

use super::path::replace_thread_cache_dir;
use super::reset_caches;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};

/// RAII guard redirecting the calling thread's caches to a temporary directory.
///
/// While the guard is alive, all three databases of the current thread live in
/// a fresh directory that no other guard shares, so a test neither reads nor
/// pollutes real cache data. Dropping the guard restores the previous
/// directory (guards nest) and deletes the temporary one.
///
/// The redirection is thread-local: threads spawned by the test resolve the
/// cache directory as usual. The guard is therefore not `Send`.
///
/// # Example
/// ```no_run
/// use yuzuha::cache::TestCacheGuard;
///
/// #[test]
/// fn my_test() {
///     let _guard = TestCacheGuard::new();
///     // ... code that uses the caches ...
///     // The temporary cache is removed when _guard is dropped
/// }
/// ```
pub struct TestCacheGuard {
    temp_dir: PathBuf,
    previous: Option<PathBuf>,
    _not_send: PhantomData<*const ()>,
}

/// Token that names a temporary directory no other guard can be using.
///
/// The process id and the clock separate concurrent runs, but not guards within
/// one run: the wall clock advances in microsecond steps on some platforms, so
/// two guards created in the same instant would otherwise share a directory
/// and the first to drop would delete the database the other is still writing.
/// The counter makes the name unique within the process.
fn unique_suffix() -> String {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    format!(
        "{}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    )
}

impl TestCacheGuard {
    /// Redirect the current thread's caches to a new temporary directory.
    ///
    /// # Panics
    /// If the temporary directory cannot be created.
    pub fn new() -> Self {
        let temp_dir = std::env::temp_dir().join(format!("yuzuha_test_cache_{}", unique_suffix()));
        std::fs::create_dir_all(&temp_dir).expect("Failed to create temp dir");

        let previous = replace_thread_cache_dir(Some(temp_dir.clone()));
        reset_caches();

        TestCacheGuard {
            temp_dir,
            previous,
            _not_send: PhantomData,
        }
    }

    /// The temporary directory holding this guard's databases.
    pub fn dir(&self) -> &Path {
        &self.temp_dir
    }
}

impl Default for TestCacheGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for TestCacheGuard {
    fn drop(&mut self) {
        replace_thread_cache_dir(self.previous.take());
        reset_caches();
        let _ = std::fs::remove_dir_all(&self.temp_dir);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::cache_dir;

    #[test]
    fn test_guard_redirects_and_cleans_up() {
        let dir = {
            let guard = TestCacheGuard::new();
            assert_eq!(cache_dir(), guard.dir());
            assert!(guard.dir().exists());
            guard.dir().to_path_buf()
        };
        assert!(!dir.exists());
        assert_ne!(cache_dir(), dir);
    }
}
