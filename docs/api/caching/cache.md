# Cache Management

Caching in Yuzuha is transparent — nothing on this page is needed to get correct results.
These utilities exist for the cases where the cache's location or contents matter to you:
pointing it at a writable directory in a deployment, inspecting how much has accumulated,
and isolating it so that a test run neither reads nor pollutes real data.

## Description

Yuzuha maintains three persistent SQLite databases, each keyed on the inputs of the
function whose results it holds:

| Database | File | Content |
|----------|------|---------|
| CG basis cache | `.yuzuha/cgbasis.db` | `external spins → canonical basis array` |
| X-symbol cache | `.yuzuha/xsymbol.db` | `(spec_a, spec_b, contraction) → (x_array, spec_c)` |
| R-symbol cache | `.yuzuha/rsymbol.db` | `(spec, permutation) → (r_array, spec_permuted)` |

All three are created on first use and are thread-safe. All three are managed by the Rust
crate, so the Python functions below and their Rust counterparts in `yuzuha::cache` act on
the same files, and the cache-clearing utilities reach every database.

The canonical basis cache is consulted by `canonical_basis` and by everything built on it.
The symbol caches are consulted only by `fetch_xsymbol` and `fetch_rsymbol`;
`compute_xsymbol` and `compute_rsymbol` never read or write them.

### Cache Path

All three databases live in one directory, resolved in this priority order:

1. **Thread-local override**, set by `TestCacheContext` — highest priority
2. **Process-wide override**, set by `set_cache_path`
3. **Environment variable** `YUZUHA_CACHE_PATH`
4. **Default**: `.yuzuha/` in the current working directory

`set_cache_path` takes effect for the whole process without touching the environment, and
`set_cache_path(None)` removes the override again. Inside a `TestCacheContext` block it
has no visible effect:

```python
import tempfile
import yuzuha

with tempfile.TemporaryDirectory() as cache_dir:
    # Replace cache_dir with your preferred cache directory
    yuzuha.set_cache_path(cache_dir)
    # Restore default path resolution (YUZUHA_CACHE_PATH or .yuzuha/)
    yuzuha.set_cache_path(None)
```

Or configure the location via the environment variable:

```bash
export YUZUHA_CACHE_PATH=/path/to/cache
```

The directory is resolved again on every cache access, so a change to either override or
to the environment variable applies from the next operation onwards, even for caches that
are already open.

The same functions exist in Rust, re-exported at the crate root:

```rust
use std::path::PathBuf;

yuzuha::set_cache_path(Some(PathBuf::from("/path/to/cache")));
assert_eq!(yuzuha::cache::cache_dir(), PathBuf::from("/path/to/cache"));
yuzuha::set_cache_path(None);
```

## API Reference

### `set_cache_path`

::: yuzuha.set_cache_path
    options:
      show_source: false
      heading_level: 4

### `reset_caches`

::: yuzuha.reset_caches
    options:
      show_source: false
      heading_level: 4

### `clear_all_caches`

::: yuzuha.clear_all_caches
    options:
      show_source: false
      heading_level: 4

### `clear_symbol_caches`

::: yuzuha.clear_symbol_caches
    options:
      show_source: false
      heading_level: 4

### `get_cache_stats`

::: yuzuha.get_cache_stats
    options:
      show_source: false
      heading_level: 4

### `print_cache_stats`

::: yuzuha.print_cache_stats
    options:
      show_source: false
      heading_level: 4

### `TestCacheContext`

::: yuzuha.TestCacheContext
    options:
      show_source: false
      heading_level: 4

## Usage Examples

### Inspecting Cache State

`print_cache_stats` is the quick human-readable view; `get_cache_stats` returns the same
information as a dict of `size`, `db_path`, and `db_size_bytes` per cache, for logging or
assertions:

```python
import yuzuha

# Print a human-readable summary
yuzuha.print_cache_stats()
# CG basis cache:
#   Entries: 96
#   Database: .yuzuha/cgbasis.db
#   Size: 2.4 MB
#
# X-symbol cache:
#   Entries: 42
#   Database: .yuzuha/xsymbol.db
#   Size: 1.2 MB
#
# R-symbol cache:
#   Entries: 18
#   Database: .yuzuha/rsymbol.db
#   Size: 0.5 MB

# Or get the raw dict
stats = yuzuha.get_cache_stats()
print(stats['cgbasis']['size'])        # number of cached canonical bases
print(stats['xsymbol']['size'])        # number of cached X-symbols
print(stats['rsymbol']['db_path'])     # path to R-symbol database
```

In Rust, `get_cache_stats()` returns an `AllCacheStats` with one `CacheStats` per
database, and its `Display` output is the summary above:

```rust
let stats = yuzuha::get_cache_stats()?;
println!("{} cached X-symbols", stats.xsymbol.size);
println!("{stats}");
```

### Clearing Caches

```python
import yuzuha

# Clear every cache (keeps database files, removes entries)
yuzuha.clear_all_caches()

# Clear only the X- and R-symbol caches, keeping the canonical bases
yuzuha.clear_symbol_caches()
```

### Isolated Cache for Testing

```python
import yuzuha
from yuzuha import TestCacheContext

jhalf = yuzuha.Spin(1)   # j = 1/2
j1    = yuzuha.Spin(2)   # j = 1

spec_a = yuzuha.CGSpec.from_edges([
    yuzuha.Edge.incoming(jhalf),
    yuzuha.Edge.incoming(jhalf),
    yuzuha.Edge.outgoing(j1),
])
spec_b = yuzuha.CGSpec.from_edges([
    yuzuha.Edge.incoming(j1),
    yuzuha.Edge.outgoing(jhalf),
    yuzuha.Edge.outgoing(jhalf),
])
contraction = yuzuha.Contraction([2], [0])

with TestCacheContext():
    # All cache operations use an isolated temporary directory
    x, spec_c = yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)
# Temporary cache is cleaned up automatically on exit
```

The Rust equivalent is `TestCacheGuard`, which isolates the current thread until it is
dropped:

```rust
use yuzuha::{fetch_xsymbol, TestCacheGuard};

let _guard = TestCacheGuard::new();
let x = fetch_xsymbol(&spec_a, &spec_b, &contraction)?;
// Temporary cache is removed when _guard goes out of scope
```

Because the override is thread-local, threads spawned inside the guard's scope use the
regular cache directory. To share an isolated cache with worker threads, point
`set_cache_path` or `YUZUHA_CACHE_PATH` at a temporary directory instead.

## See Also

- [Database](database.md): Pre-populate the canonical basis cache
- [X-Symbol](../symbols/xsymbol.md): `fetch_xsymbol` uses the X-symbol cache
- [R-Symbol](../symbols/rsymbol.md): `fetch_rsymbol` uses the R-symbol cache
- [Yuzuha Protocol — Data Caching](../../protocol/caching.md): Formal
  specification of the caching interface

## Notes

`reset_caches()` and `clear_all_caches()` do different things. The first closes the open
database connections so that the next cache access opens a fresh one, leaving the stored
data untouched. The second deletes the entries from all three databases while preserving
the files and their schema; `clear_symbol_caches()` does the same for `xsymbol.db` and
`rsymbol.db` only.

A cache that cannot be opened, read or written never makes a computation fail:
`fetch_xsymbol`, `fetch_rsymbol` and `canonical_basis` fall back to computing the result,
and skip storing it. Only the management functions on this page report cache errors,
raising `RuntimeError` in Python and returning `YuzuhaError` in Rust.
