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

//! Tests for the X-symbol and R-symbol caches and the cache management API
//!
//! `fetch_*` must be observably identical to `compute_*` apart from speed, and
//! the management functions must reach all three databases.

use std::sync::Arc;
use std::thread;

use ndarray::Array;
use yuzuha::cache::{
    XSymbolCache, cache_dir, cgbasis_cache, clear_all_caches, clear_symbol_caches, get_cache_stats,
    rsymbol_cache, set_cache_path, xsymbol_cache,
};
use yuzuha::{
    CGSpec, Contraction, Edge, RSymbol, TestCacheGuard, XSymbol, build_canonical_basis_data,
    compute_rsymbol, compute_xsymbol, fetch_rsymbol, fetch_xsymbol,
};

use crate::common::{CacheEnvGuard, create_spec, j};

fn xsymbol_inputs() -> (CGSpec, CGSpec, Contraction) {
    let spec_a = create_spec(vec![1, 1, 2]);
    let spec_b = CGSpec::from_edges(vec![
        Edge::incoming(j(2)),
        Edge::outgoing(j(1)),
        Edge::outgoing(j(1)),
    ])
    .unwrap();
    (spec_a, spec_b, Contraction::new(&[2], &[0]))
}

fn rsymbol_inputs() -> (CGSpec, Vec<usize>) {
    (
        CGSpec::from_edges(vec![Edge::incoming(j(1)); 4]).unwrap(),
        vec![1, 0, 2, 3],
    )
}

fn assert_same_xsymbol(found: &XSymbol, expected: &XSymbol) {
    assert_eq!(
        found.data, expected.data,
        "cached data must be bitwise equal"
    );
    assert_eq!(found.spec_a, expected.spec_a);
    assert_eq!(found.spec_b, expected.spec_b);
    assert_eq!(found.spec_c, expected.spec_c);
}

fn assert_same_rsymbol(found: &RSymbol, expected: &RSymbol) {
    assert_eq!(
        found.data, expected.data,
        "cached data must be bitwise equal"
    );
    assert_eq!(found.spec_original, expected.spec_original);
    assert_eq!(found.spec_permuted, expected.spec_permuted);
    assert_eq!(found.permutation, expected.permutation);
}

#[test]
fn test_fetch_xsymbol_miss_then_hit() {
    let _guard = TestCacheGuard::new();
    let (a, b, c) = xsymbol_inputs();
    let fresh = compute_xsymbol(&a, &b, &c).unwrap();

    assert_eq!(xsymbol_cache().size().unwrap(), 0);
    let miss = fetch_xsymbol(&a, &b, &c).unwrap();
    assert_eq!(xsymbol_cache().size().unwrap(), 1);
    let hit = fetch_xsymbol(&a, &b, &c).unwrap();
    assert_eq!(xsymbol_cache().size().unwrap(), 1);

    assert_same_xsymbol(&miss, &fresh);
    assert_same_xsymbol(&hit, &fresh);
}

#[test]
fn test_fetch_rsymbol_miss_then_hit() {
    let _guard = TestCacheGuard::new();
    let (spec, perm) = rsymbol_inputs();
    let fresh = compute_rsymbol(&spec, &perm).unwrap();

    let miss = fetch_rsymbol(&spec, &perm).unwrap();
    let hit = fetch_rsymbol(&spec, &perm).unwrap();
    assert_eq!(rsymbol_cache().size().unwrap(), 1);

    assert_same_rsymbol(&miss, &fresh);
    assert_same_rsymbol(&hit, &fresh);
}

#[test]
fn test_hits_return_the_stored_entry() {
    // Entries no computation would produce prove the value comes from the cache.
    let _guard = TestCacheGuard::new();
    let (a, b, c) = xsymbol_inputs();
    let mut x = compute_xsymbol(&a, &b, &c).unwrap();
    x.data.fill(42.0);
    xsymbol_cache().store(&c, &x).unwrap();
    assert_eq!(fetch_xsymbol(&a, &b, &c).unwrap().data, x.data);

    let (spec, perm) = rsymbol_inputs();
    let mut r = compute_rsymbol(&spec, &perm).unwrap();
    r.data.fill(42.0);
    rsymbol_cache().store(&r).unwrap();
    assert_eq!(fetch_rsymbol(&spec, &perm).unwrap().data, r.data);
}

#[test]
fn test_compute_never_touches_the_symbol_caches() {
    let _guard = TestCacheGuard::new();
    let (a, b, c) = xsymbol_inputs();
    let (spec, perm) = rsymbol_inputs();
    compute_xsymbol(&a, &b, &c).unwrap();
    compute_rsymbol(&spec, &perm).unwrap();
    assert_eq!(xsymbol_cache().size().unwrap(), 0);
    assert_eq!(rsymbol_cache().size().unwrap(), 0);
}

#[test]
fn test_distinct_keys() {
    let _guard = TestCacheGuard::new();
    let (a, b, c) = xsymbol_inputs();

    // Directions are part of the key.
    let a_flipped = a.with_inverted_axes(&[0]).unwrap();
    fetch_xsymbol(&a, &b, &c).unwrap();
    fetch_xsymbol(&a_flipped, &b, &c).unwrap();
    assert_eq!(xsymbol_cache().size().unwrap(), 2);

    // So are the contraction axes. Both axes 2 and 3 of a4 are outgoing j=1,
    // matching incoming j=1 at axis 0 of b4.
    let a4 = CGSpec::from_edges(vec![
        Edge::incoming(j(1)),
        Edge::incoming(j(1)),
        Edge::outgoing(j(2)),
        Edge::outgoing(j(2)),
    ])
    .unwrap();
    let b4 = CGSpec::from_edges(vec![
        Edge::incoming(j(2)),
        Edge::incoming(j(2)),
        Edge::outgoing(j(1)),
        Edge::outgoing(j(1)),
    ])
    .unwrap();
    fetch_xsymbol(&a4, &b4, &Contraction::new(&[2], &[0])).unwrap();
    fetch_xsymbol(&a4, &b4, &Contraction::new(&[3], &[0])).unwrap();
    assert_eq!(xsymbol_cache().size().unwrap(), 4);

    // And the permutation.
    let (spec, _) = rsymbol_inputs();
    fetch_rsymbol(&spec, &[1, 0, 2, 3]).unwrap();
    fetch_rsymbol(&spec, &[2, 1, 0, 3]).unwrap();
    assert_eq!(rsymbol_cache().size().unwrap(), 2);
}

#[test]
fn test_invalid_input_still_errors() {
    let _guard = TestCacheGuard::new();
    let (a, b, _) = xsymbol_inputs();
    assert!(fetch_xsymbol(&a, &b, &Contraction::new(&[0], &[0])).is_err());
    let (spec, _) = rsymbol_inputs();
    assert!(fetch_rsymbol(&spec, &[0, 0, 1, 2]).is_err());
    assert_eq!(xsymbol_cache().size().unwrap(), 0);
    assert_eq!(rsymbol_cache().size().unwrap(), 0);
}

#[test]
fn test_clear_all_versus_clear_symbol_caches() {
    let _guard = TestCacheGuard::new();
    let (a, b, c) = xsymbol_inputs();
    let (spec, perm) = rsymbol_inputs();
    fetch_xsymbol(&a, &b, &c).unwrap();
    fetch_rsymbol(&spec, &perm).unwrap();
    let bases = cgbasis_cache().size().unwrap();
    assert!(bases > 0);

    clear_symbol_caches().unwrap();
    assert_eq!(xsymbol_cache().size().unwrap(), 0);
    assert_eq!(rsymbol_cache().size().unwrap(), 0);
    assert_eq!(cgbasis_cache().size().unwrap(), bases);

    clear_all_caches().unwrap();
    assert_eq!(cgbasis_cache().size().unwrap(), 0);
}

#[test]
fn test_stats_cover_all_three_caches() {
    let guard = TestCacheGuard::new();
    let (a, b, c) = xsymbol_inputs();
    fetch_xsymbol(&a, &b, &c).unwrap();

    let stats = get_cache_stats().unwrap();
    assert_eq!(stats.cgbasis.db_path, guard.dir().join("cgbasis.db"));
    assert_eq!(stats.xsymbol.db_path, guard.dir().join("xsymbol.db"));
    assert_eq!(stats.rsymbol.db_path, guard.dir().join("rsymbol.db"));
    assert_eq!(stats.cgbasis.size, cgbasis_cache().size().unwrap());
    assert_eq!(stats.xsymbol.size, 1);
    assert_eq!(stats.rsymbol.size, 0);
    assert!(stats.xsymbol.db_size_bytes > 0);

    let summary = stats.to_string();
    for title in ["CG basis cache:", "X-symbol cache:", "R-symbol cache:"] {
        assert!(summary.contains(title), "missing {title} in {summary}");
    }
}

#[test]
fn test_guard_isolates_all_three_databases() {
    let (a, b, c) = xsymbol_inputs();
    let dir = {
        let guard = TestCacheGuard::new();
        fetch_xsymbol(&a, &b, &c).unwrap();
        fetch_rsymbol(&rsymbol_inputs().0, &rsymbol_inputs().1).unwrap();
        for name in ["cgbasis.db", "xsymbol.db", "rsymbol.db"] {
            assert!(
                guard.dir().join(name).exists(),
                "{name} must live in the guard's directory"
            );
        }
        guard.dir().to_path_buf()
    };
    assert!(!dir.exists());

    let _fresh = TestCacheGuard::new();
    assert_eq!(cgbasis_cache().size().unwrap(), 0);
    assert_eq!(xsymbol_cache().size().unwrap(), 0);
}

#[test]
fn test_set_cache_path_outranks_the_environment() {
    struct ResetCachePath;
    impl Drop for ResetCachePath {
        fn drop(&mut self) {
            set_cache_path(None);
        }
    }

    // The override is process-wide, so hold the environment lock to keep
    // other tests that rely on YUZUHA_CACHE_PATH from observing it.
    let env = CacheEnvGuard::new("yuzuha_set_cache_path_test");
    assert_eq!(cache_dir(), env.dir());

    let override_dir = env.dir().join("override");
    let _reset = ResetCachePath;
    set_cache_path(Some(override_dir.clone()));
    assert_eq!(cache_dir(), override_dir);
    assert_eq!(xsymbol_cache().db_path(), override_dir.join("xsymbol.db"));

    {
        let guard = TestCacheGuard::new();
        assert_eq!(cache_dir(), guard.dir(), "the thread-local override wins");
    }

    drop(_reset);
    assert_eq!(cache_dir(), env.dir());
}

#[test]
fn test_corrupted_database_falls_back_to_computation() {
    let guard = TestCacheGuard::new();
    for name in ["cgbasis.db", "xsymbol.db", "rsymbol.db"] {
        std::fs::write(
            guard.dir().join(name),
            b"this is not an SQLite database".repeat(64),
        )
        .unwrap();
    }
    yuzuha::reset_caches();

    let (a, b, c) = xsymbol_inputs();
    assert!(xsymbol_cache().query(&a, &b, &c).is_err());
    assert_same_xsymbol(
        &fetch_xsymbol(&a, &b, &c).unwrap(),
        &compute_xsymbol(&a, &b, &c).unwrap(),
    );

    let (spec, perm) = rsymbol_inputs();
    assert_same_rsymbol(
        &fetch_rsymbol(&spec, &perm).unwrap(),
        &compute_rsymbol(&spec, &perm).unwrap(),
    );
}

#[test]
fn test_mismatched_cached_shape_is_rejected_and_replaced() {
    let _guard = TestCacheGuard::new();
    let (a, b, c) = xsymbol_inputs();
    let fresh = compute_xsymbol(&a, &b, &c).unwrap();

    let mut wrong = fresh.clone();
    wrong.data = Array::zeros((7, 7, 7));
    xsymbol_cache().store(&c, &wrong).unwrap();

    assert!(xsymbol_cache().query(&a, &b, &c).is_err());
    assert_same_xsymbol(&fetch_xsymbol(&a, &b, &c).unwrap(), &fresh);
    assert_same_xsymbol(&xsymbol_cache().query(&a, &b, &c).unwrap().unwrap(), &fresh);
}

#[test]
fn test_cache_at_an_explicit_path() {
    let guard = TestCacheGuard::new();
    let path = guard.dir().join("nested").join("custom.db");
    let cache = XSymbolCache::open(&path);
    let (a, b, c) = xsymbol_inputs();

    cache
        .store(&c, &compute_xsymbol(&a, &b, &c).unwrap())
        .unwrap();
    assert!(path.exists());
    assert_eq!(cache.size().unwrap(), 1);
    assert_eq!(
        xsymbol_cache().size().unwrap(),
        0,
        "the global cache is a different file"
    );
    cache.close();
}

#[test]
fn test_concurrent_fetches_share_one_database() {
    // Every thread must reach the same database, so the cache is redirected
    // through the environment rather than the thread-local test guard.
    let _cache = CacheEnvGuard::new("yuzuha_concurrent_fetch_test");
    let inputs = Arc::new(xsymbol_inputs());
    let rinputs = Arc::new(rsymbol_inputs());
    let expected_x = compute_xsymbol(&inputs.0, &inputs.1, &inputs.2).unwrap();
    let expected_r = compute_rsymbol(&rinputs.0, &rinputs.1).unwrap();

    let handles: Vec<_> = (0..8)
        .map(|_| {
            let inputs = Arc::clone(&inputs);
            let rinputs = Arc::clone(&rinputs);
            thread::spawn(move || {
                let x = fetch_xsymbol(&inputs.0, &inputs.1, &inputs.2).unwrap();
                let r = fetch_rsymbol(&rinputs.0, &rinputs.1).unwrap();
                (x, r)
            })
        })
        .collect();

    for handle in handles {
        let (x, r) = handle.join().expect("thread panicked");
        assert_same_xsymbol(&x, &expected_x);
        assert_same_rsymbol(&r, &expected_r);
    }
    assert_eq!(xsymbol_cache().size().unwrap(), 1);
    assert_eq!(rsymbol_cache().size().unwrap(), 1);
    assert!(build_canonical_basis_data(&inputs.0).is_ok());
}
