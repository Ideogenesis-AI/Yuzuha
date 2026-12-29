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

//! Cache directory resolution
//!
//! All cache databases live in one directory, resolved in this order:
//!
//! 1. Thread-local override, set by [`TestCacheGuard`](super::TestCacheGuard)
//! 2. Process-wide override, set by [`set_cache_path`]
//! 3. The `YUZUHA_CACHE_PATH` environment variable
//! 4. `.yuzuha/` in the current working directory

use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::RwLock;

/// Environment variable naming the cache directory.
pub const CACHE_PATH_ENV: &str = "YUZUHA_CACHE_PATH";

/// Cache directory used when no override is in effect.
pub const DEFAULT_CACHE_DIR: &str = ".yuzuha";

static GLOBAL_CACHE_DIR: RwLock<Option<PathBuf>> = RwLock::new(None);

// Thread-local storage lets parallel tests each use their own directory.
thread_local! {
    static THREAD_CACHE_DIR: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
}

/// The directory holding all cache databases for the calling thread.
pub fn cache_dir() -> PathBuf {
    resolve_cache_dir(
        THREAD_CACHE_DIR.with(|p| p.borrow().clone()),
        GLOBAL_CACHE_DIR
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone(),
        std::env::var(CACHE_PATH_ENV).ok(),
    )
}

/// Set the cache directory for the whole process.
///
/// This outranks `YUZUHA_CACHE_PATH` but not the thread-local override of a
/// [`TestCacheGuard`](super::TestCacheGuard), so inside a guard the call has no
/// visible effect until the guard is dropped. Passing `None` removes the
/// override; an environment variable set outside the process is untouched.
///
/// Open connections follow the new directory on their next use.
pub fn set_cache_path(path: Option<PathBuf>) {
    *GLOBAL_CACHE_DIR
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = path;
}

/// Apply the precedence rules to the candidate directories.
///
/// Kept separate from [`cache_dir`] so the precedence can be tested without
/// mutating process-global state, which would race with other tests.
pub(crate) fn resolve_cache_dir(
    thread_override: Option<PathBuf>,
    global_override: Option<PathBuf>,
    env_dir: Option<String>,
) -> PathBuf {
    thread_override
        .or(global_override)
        .or_else(|| env_dir.map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from(DEFAULT_CACHE_DIR))
}

/// Replace the calling thread's override, returning the previous one.
pub(crate) fn replace_thread_cache_dir(dir: Option<PathBuf>) -> Option<PathBuf> {
    THREAD_CACHE_DIR.with(|p| std::mem::replace(&mut *p.borrow_mut(), dir))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_cache_dir_precedence() {
        let thread = PathBuf::from("/tmp/thread-local");
        let global = PathBuf::from("/tmp/global");
        let env = "/tmp/from-env".to_string();

        assert_eq!(
            resolve_cache_dir(
                Some(thread.clone()),
                Some(global.clone()),
                Some(env.clone())
            ),
            thread
        );
        assert_eq!(
            resolve_cache_dir(None, Some(global.clone()), Some(env.clone())),
            global
        );
        assert_eq!(
            resolve_cache_dir(None, None, Some(env)),
            PathBuf::from("/tmp/from-env")
        );
        assert_eq!(
            resolve_cache_dir(None, None, None),
            PathBuf::from(".yuzuha")
        );
    }

    #[test]
    fn test_thread_override_is_restored() {
        let dir = PathBuf::from("/tmp/yuzuha-thread-override");
        let previous = replace_thread_cache_dir(Some(dir.clone()));
        assert_eq!(cache_dir(), dir);
        replace_thread_cache_dir(previous.clone());
        assert_eq!(THREAD_CACHE_DIR.with(|p| p.borrow().clone()), previous);
    }
}
