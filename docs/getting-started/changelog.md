# Changelog

## 0.3.1 — December 30, 2026

### What's New

#### Contraction Validation

`Contraction::validate` previously checked only that paired edges carried the same spin.
It now also requires the two axis lists to have the same length, every axis to lie in
range, each axis to appear at most once, and each contracted pair to carry opposite
arrow directions. `compute_xsymbol` and `fetch_xsymbol` enforce these rules in both
languages, matching the pairing conditions the protocol already specified:

```python
# Opposite arrows and matching spins: accepted
yuzuha.compute_xsymbol(spec_a, spec_b, yuzuha.Contraction([2], [0]))
```

A pair of edges with the same direction, or a repeated axis, now raises `ValueError`.
Valid contractions return the same values as in v0.3.0.

#### Exception Types for Invalid Axes

An out-of-range edge axis now raises `IndexError` from `compute_xsymbol`,
`fetch_xsymbol`, `compute_rsymbol`, `fetch_rsymbol`, and `CGSpec.with_inverted_axes`.
Previously those calls raised `RuntimeError` for an inverted or contracted axis, and
`ValueError` for a permutation axis. A mismatched pair of spins now raises `ValueError`;
v0.3.0 raised `RuntimeError` for that case. `fetch_xsymbol` and `fetch_rsymbol` validate
their inputs before reading the cache, so a stored entry cannot satisfy a call that
the matching `compute_*` function would reject. Caches written by v0.3.0 remain
readable; any stored entry for a now-rejected contraction is left unread.

#### GIL During Database Pre-computation

`startup_database` now releases the GIL while it fills the canonical basis cache, so
Python threads can proceed during the sweep. The progress callback still runs under the
GIL.

#### PEP 561 Type Information

The Python package now ships a `py.typed` marker, so type checkers use the bundled
`yuzuha.pyi` stubs.

#### Contributor Tooling and Packaging

The crate is formatted with rustfmt and checked with Clippy; the Python sources are
formatted with Ruff and checked with Mypy. Development, lint and documentation
dependencies live in PEP 735 dependency groups, installable with
`pip install -e . --group dev --group lint`. `AGENTS.md` records the contributor
conventions. The redundant `homepage` field has been removed from `Cargo.toml`.

#### Documentation

The metric inverse, the Condon-Shortley highest-weight magnetic number, and the
X-symbol bond-inversion phase rules have been corrected. The protocol pages state their
requirements in place, every Python example outside this changelog now runs as written,
and the API pages record `IndexError` for out-of-range axes.

### Statistics

- **51 commits** since v0.3.0
- **679 tests** (440 Python + 239 Rust), compared with 673 (431 Python + 242 Rust)
- **Line coverage** 98.0% Rust crate, 100% Python package

### API Changes

Observable behavior changes for invalid inputs. Valid calls keep their signatures and
return values.

| Symbol | Kind | Change |
|--------|------|--------|
| `compute_xsymbol`, `fetch_xsymbol` | function | reject same-direction pairs and duplicate axes; out-of-range axes raise `IndexError`; mismatched spins raise `ValueError` |
| `compute_rsymbol`, `fetch_rsymbol` | function | an out-of-range permutation axis raises `IndexError` |
| `CGSpec.with_inverted_axes` | method | an out-of-range axis raises `IndexError` |
| `yuzuha::core::Contraction::validate` | method | checks length, bounds, duplicate axes, matching spins, and opposite directions |
| `yuzuha.py.typed` | marker | added |

The `dev` and `docs` extras have moved to dependency groups, so
`pip install yuzuha[docs]` no longer installs the documentation tools.

---

## 0.3.0 — December 10, 2026

### What's New

#### Caching in the Rust Crate

The X-symbol and R-symbol caches were implemented in Python, so a Rust user had a cached
canonical basis but recomputed every symbol. All three databases are now managed by a new
`yuzuha::cache` module, the crate exposes the full cache management API, and the Python
package delegates to it and shares its files. The symbol databases keep the schema and
byte layout the Python implementation wrote, so caches from v0.2.1 remain readable.

#### `fetch_*` and `compute_*`

`fetch_xsymbol` and `fetch_rsymbol` take the same arguments and return the same values as
`compute_xsymbol` and `compute_rsymbol`, but store the result on the first call and read it
back on later ones. `compute_*` now never touch the symbol caches, in Python as in Rust:

```python
x_array, spec_c = yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)
```

Python code that relied on `compute_*` caching implicitly still returns the same values,
but should switch to `fetch_*` to keep the speed-up.

#### Cache Failures No Longer Fail Computations

A cache that cannot be opened, read or written is treated as a miss, and the result is
computed and returned without being stored. Previously such failures surfaced as
exceptions from the symbol functions, and from `build_canonical_basis_data` in Rust. Only
the cache management functions and cache classes still report them.

#### Cache Management Across All Three Databases

`clear_all_caches()` now also empties the canonical basis cache, while the new
`clear_symbol_caches()` keeps the previous behaviour. `get_cache_stats()` and
`print_cache_stats()` include the canonical basis cache. `set_cache_path()` sets a
process-wide override that outranks `YUZUHA_CACHE_PATH` instead of writing the variable,
and the cache directory is resolved again on every access. `TestCacheContext` and
`TestCacheGuard` isolate all three databases, and `TestCacheGuard` no longer requires the
`test-utils` feature.

#### `startup_database` in Rust

The pre-computation of common canonical bases now runs in the crate, configured by a
`StartupConfig` and reporting progress through a callback. The Python function keeps its
signature and log output, and now visits configurations in a deterministic order.

#### Concurrency

The symbol functions and `canonical_basis` release the GIL while they compute, so Python
threads calling them run in parallel.

#### Windows Test Portability

The cache-stats test that deletes a database while its connection is open now skips itself
on Windows, which refuses to unlink a file with a live handle, so the suite no longer needs
to be filtered on the Windows runners.

#### Package Metadata

The license is declared as `GPL-3.0-or-later` in `Cargo.toml` and `pyproject.toml`,
matching the grant in the source headers. `Cargo.toml` gains homepage, repository and
documentation links, and the PyPI documentation link points to the documentation site.

### Statistics

- **12 commits** since v0.2.1
- **673 tests** (431 Python + 242 Rust), up from 630 (415 Python + 215 Rust)
- **Line coverage** 98.0% Rust crate, 100% Python package

### API Changes

Breaking changes in both the Python package and the Rust crate.

| Symbol | Kind | Change |
|--------|------|--------|
| `yuzuha.compute_xsymbol`, `yuzuha.compute_rsymbol` | function | no longer cached |
| `yuzuha.clear_all_caches` | function | also clears the canonical basis cache |
| `yuzuha.get_cache_stats` | function | returns a `'cgbasis'` entry |
| `yuzuha.set_cache_path` | function | sets a process-wide override instead of `YUZUHA_CACHE_PATH` |
| `yuzuha.cache.XSymbolCache`, `yuzuha.cache.RSymbolCache` | class | extension types; `db_path` read-only, private attributes removed, errors raised as `RuntimeError` |
| `yuzuha.cache.serialize_*`, `deserialize_array`, `reconstruct_cgspec` | function | removed |
| `yuzuha.TestCacheContext.old_path` | attribute | removed |
| `yuzuha::builders::cache` | module | removed; replaced by `yuzuha::cache` |
| `yuzuha::TestCacheGuard::db_path` | method | replaced by `dir` |
| `fetch_xsymbol`, `fetch_rsymbol` | function | added, in Rust and Python |
| `clear_symbol_caches` | function | added, in Rust and Python |
| `yuzuha.cache.CgBasisCache`, `get_cgbasis_cache` | class, function | added |
| `yuzuha::cache`, `yuzuha::database` | module | added |

The `test-utils` feature is kept but no longer has any effect.

---

## 0.2.1 — November 16, 2026

### What's New

#### Test Suite Coverage

The suites have grown from 493 tests to 630. New inline tests cover the core spin, edge,
spec and tensor types, taking `src/core.rs` from 61.8% to complete line coverage, and the
previously untested error branches of the cache, the fusion-tree builder and the symbol
accessors are now exercised. New Python tests cover the error conversions at the binding
boundary, cache path resolution, and cache lifecycle. Line coverage now stands at 98.9%
for the Rust crate and 100% for the Python package; the standard and the commands that
measure it are recorded in the contributing guide.

#### Test Placement

Where a Rust test belongs is now a stated rule: an inline `mod tests` holds unit tests of
a single function and anything touching a private item, while `tests/rust/` holds the
mathematical properties exercised through the public API alone. The conjugation,
orthonormality, metric and Clebsch-Gordan identities have moved into the integration suite
accordingly, and the fixtures those modules share are collected in `tests/rust/common.rs`.

#### Test Isolation

Test cache directories were named from the clock alone, which advances in microsecond
steps and so occasionally handed two tests the same directory, letting the first to finish
delete the database the second was still writing. Guard names now carry a counter as well
as a timestamp, the tests that redirect the cache through the process-global environment
variable are serialized, and the suite no longer writes to the shared `.yuzuha` cache.

#### Configurable Spin Ranges for `startup_database`

`startup_database()` now accepts the spin grids it sweeps, as doubled integers:

```python
yuzuha.startup_database(special_spins=[1], general_spins=[1, 2])
```

Both parameters are optional and omitting them reproduces the previous default sweep
exactly. Narrowing them helps when an application needs only a few spin values, or in
tests where the full sweep would dominate the runtime.

#### Minimum Supported Rust Version

`Cargo.toml` now declares `rust-version = "1.85"`. The requirement itself is unchanged —
the crate uses the 2024 edition, which has required 1.85 all along — but `cargo` now
reports a clear error on an older toolchain instead of failing part-way through a build.

#### Documentation

Every page in the API, protocol and getting-started sections has been reworked to an even
prose density, opening with a short statement of what the thing is for, carrying the same
section structure as its neighbours, and stating each identity once instead of restating
it across the page.

The pass also corrected what the documentation claimed about the Python API. Pages had
named `Direction.Incoming` and `Direction.Outgoing` constants, the attributes `Edge.spin`
and `Edge.direction`, the members `CGSpec.shape` and `CGSpec.alphas` and an accessor
`spec.edge_at`, none of which exist; `compute_conjugate` was described as returning a
basis tensor with its arrows reversed, where it returns a phase and the dualised spec; the
canonical basis normalization was stated incorrectly; and the basis cache was documented
as keyed on edges and internal spins, where it is keyed on the external spins alone. Every
Python example in the documentation now executes. The protocol pages no longer cite pages
outside the protocol section, so each reads as a specification on its own.

### Statistics

- **38 commits** since v0.2.0
- **630 tests** (415 Python + 215 Rust), up from 493 (373 Python + 120 Rust)
- **Line coverage** 98.9% Rust crate, 100% Python package

### API Changes

No breaking changes.

| Symbol | Kind | Change |
|--------|------|--------|
| `yuzuha.startup_database` | function | gained optional `special_spins` and `general_spins` parameters, defaulting to the previous sweep |

The `coverage` package has been added to the `dev` optional-dependency group.

---

## 0.2.0 — November 6, 2026

### What's New

#### Python 3.13, 3.14, and 3.15 Support Declared

Classifiers for Python 3.13, 3.14, and 3.15 have been added to `pyproject.toml`.
`requires-python` remains `>=3.11`; because the extension module is built against
the stable ABI (abi3, Python ≥ 3.11), the existing wheels already run on these
interpreters and the classifiers simply make that support discoverable on PyPI.

#### Authorship and Maintainership

The author email has moved to `c.zhang@ideogenesis.ai`, and a new `maintainers`
field names Ideogenesis AI (`developer@ideogenesis.ai`).

#### Static Python Version Badge

The README Python version badge was previously rendered from PyPI metadata via
`img.shields.io/pypi/pyversions/yuzuha`, so it enumerated every declared classifier
individually — five versions once 3.13 through 3.15 were added. It is now a static
badge reading **Python ≥ 3.11**, which conveys the same support range compactly.

#### Documentation Hero Image

The full-viewport hero image on the documentation landing page has been replaced
with a new image that is also 0.16 MB smaller.

### Statistics

- **5 commits** since v0.1.6
- **493 tests** (373 Python + 120 Rust), unchanged from v0.1.6

### API Changes

None. No symbol was added, removed, renamed, or retyped in either the Rust crate
or the Python package. Code written against v0.1.6 runs unchanged against v0.2.0.

---

## 0.1.6 — July 15, 2026

### What's New

#### Development Status: Beta → Stable

The PyPI classifier has been updated from `Development Status :: 4 - Beta` to
`Development Status :: 5 - Production/Stable`, signalling that the public API is
considered stable for general use.

#### Dynamic Version Retrieval

`yuzuha.__version__` is no longer a hardcoded string literal. It is now resolved
at import time via `importlib.metadata.version("yuzuha")`, so it always matches
the installed package metadata with no manual edit step on release.

#### Documentation Build Dependencies

A new `docs` optional-dependency group (`mkdocs-material`, `mkdocstrings[python]`)
has been added to `pyproject.toml`, installable via `pip install yuzuha[docs]`.

#### Documentation Site Security Hardening

The unmaintained, previously-compromised `polyfill.io` script has been removed
from `extra_javascript` in `mkdocs.yml`.

#### Packaging Fix

A stray trailing backslash on the PDF LFS filter line in `.gitattributes` has been
removed.

### Statistics

- **4 commits** since v0.1.5

### API Changes

No breaking changes.

| Symbol | Kind | Change |
|--------|------|--------|
| `yuzuha.__version__` | attribute | now resolved via `importlib.metadata` instead of a hardcoded string |

---

## 0.1.5 — April 7, 2026

### What's New

#### Equality, Hashing, and Ordering for All Core Types

All five core PyO3 types now implement proper Python equality and hashing, making
them usable as dictionary keys and set members without any wrapper. `Spin` additionally
supports `<` ordering, so lists of spins can be passed to `sorted()` directly. All
five classes are also declared `frozen` in PyO3, so attribute assignment raises
`AttributeError` rather than silently doing nothing.

| Type | New dunder methods |
|------|--------------------|
| `Spin` | `__eq__`, `__hash__`, `__lt__` |
| `Direction` | — (frozen; equality already worked via identity) |
| `Edge` | `__eq__`, `__hash__` |
| `CGSpec` | `__eq__`, `__hash__` |
| `Contraction` | `__eq__`, `__hash__` |

#### `canonical_basis` Minimum-Edges Validator Corrected

The Rust guard previously raised `ValueError` for CGSpecs with fewer than **3**
external edges; it now correctly raises for fewer than **2**. The underlying
computation already supported \(n \geq 2\) edges since v0.1.1 — only the
input-validation check was wrong.

#### Return-Type Improvement for `compute_xsymbol` / `compute_rsymbol`

The second element of the return tuple (the output `CGSpec`) was previously typed
as `object` in the Python type stubs. It is now typed as `CGSpec`, enabling proper
IDE auto-completion and static type-checking on the result.

#### Cache `stats()` Deadlock Fix

`XSymbolCache.stats()` and `RSymbolCache.stats()` previously called `self.size()`
while already holding the cache lock, causing a potential deadlock. A new internal
`_size_unlocked()` helper is used instead.

#### Improved Error Messages

- `CGSpec.from_edges()` error now reads *"an odd number of half-integer spins"*
  rather than *"odd number of fermions (j=1/2)"*.
- `DimensionMismatch` now displays the full expected and actual shape tuples instead
  of bare integer counts.

#### Expanded Test Suite

24 net Python tests added (25 new, 1 removed):

| Suite | v0.1.4 | v0.1.5 | Change |
|---|---|---|---|
| `test_basic` | 44 | 62 | +18 |
| `test_symbol_cache` | 30 | 37 | +7 |
| `test_canonical_basis` | 57 | 56 | −1 |
| *(other Python suites unchanged)* | 218 | 218 | — |
| **Python total** | **349** | **373** | **+24** |
| Rust (all suites unchanged) | 120 | 120 | — |
| **Grand total** | **469** | **493** | **+24** |

### Statistics

- **493 tests** (373 Python + 120 Rust)
- **39 commits** since v0.1.4

### API Changes

No breaking changes. All additions are strictly additive.

| Symbol | Kind | Change |
|--------|------|--------|
| `Spin.__eq__` / `__hash__` / `__lt__` | dunder | added |
| `Edge.__eq__` / `__hash__` | dunder | added |
| `CGSpec.__eq__` / `__hash__` | dunder | added |
| `Contraction.__eq__` / `__hash__` | dunder | added |
| `compute_xsymbol` return type | type stub | `object` → `CGSpec` |
| `compute_rsymbol` return type | type stub | `object` → `CGSpec` |

---

## 0.1.4 — March 28, 2026

### What's New

#### Full MkDocs Documentation Site

A comprehensive documentation site is now published, covering the Getting Started
guide, full API Reference, and the formal Yuzuha Protocol specification. The site
is built with [MkDocs Material](https://squidfunk.github.io/mkdocs-material/) and
includes MathJax for rendered equations, syntax-highlighted code blocks with copy
buttons, a custom landing page with a full-viewport hero image, and a three-option
light/dark/system colour palette.

The Protocol section includes a dedicated SU(2) Conventions sub-site covering fusion
conventions, canonical basis construction (with the Racah formula), and arrow
conventions — including derivations of the FS phase from bond inversion and the origin
of the conjugate phase.

#### Python Type Stubs (`yuzuha.pyi`)

A complete `.pyi` stub file for the Rust-compiled extension module has been added at
`python/yuzuha/yuzuha.pyi`, enabling full IDE auto-completion, inline parameter hints,
and static type-checking for all Rust-exposed types and functions.

#### Terminology: "Leg" → "Edge"

All occurrences of *leg* have been renamed to *edge* throughout the codebase for
consistency with standard tensor network literature. Two Rust error variants were
renamed accordingly:

| Old name | New name |
|---|---|
| `LegNotFound` | `EdgeNotFound` |
| `IncompatibleLegs` | `IncompatibleEdges` |

### Statistics

- **349 Python tests** (unchanged)
- **29 commits** since v0.1.3
- 1 new file: `python/yuzuha/yuzuha.pyi`

### API Changes

No new public API methods. Error variant renames are non-breaking — they are not
exposed through the Python bindings.

---

## 0.1.3 — March 26, 2026

### What's New

#### CGSpec Axis Inversion (`CGSpec.with_inverted_axes`)

A new method `with_inverted_axes(axes)` on `CGSpec` returns a copy of the spec with
the edge directions at the specified axis indices flipped (`Incoming ↔ Outgoing`). The
OM configurations (alphas) are reused unchanged because they depend only on spin values,
not edge directions.

- `CGSpec.with_inverted_axes(axes)` — returns a new `CGSpec` with the given edges
  direction-flipped; raises `ValueError` if any axis index is out of bounds
- Available in both the Rust API and the Python bindings

#### Bond Inversion Scheme in X-Symbol Tests

The X-symbol test suite has been substantially reorganised around a systematic bond
inversion scheme. Each test case now constructs a contracted tensor network, flips one
or more contracted edge pairs, and verifies that the resulting X-symbol agrees with the
original up to the expected Frobenius-Schur phase factor \((-1)^{2j}\) accumulated over
the flipped pairs.

#### Expanded Test Suite

26 net tests added (17 Python + 9 Rust):

| Suite | v0.1.2 | v0.1.3 | Change |
|---|---|---|---|
| `test_invert_axes` | — | 17 | +17 |
| `test_xsymbol` | 87 | 87 | 0 (refactored) |
| *(other Python suites unchanged)* | 245 | 245 | — |
| **Python total** | **332** | **349** | **+17** |
| `test_cgspec` (Rust) | 27 | 36 | +9 |
| *(other Rust suites unchanged)* | 84 | 84 | — |
| **Rust total** | **111** | **120** | **+9** |
| **Grand total** | **443** | **469** | **+26** |

### Statistics

- **469 tests** (349 Python + 120 Rust)
- **6 commits** since v0.1.2
- 1 new test file: `test_invert_axes.py`

### API Changes

One new method added to `CGSpec`; no breaking changes.

| Symbol | Kind | Change |
|---|---|---|
| `CGSpec.with_inverted_axes` | method | added — returns a new CGSpec with selected edge directions flipped |

---

## 0.1.2 — March 14, 2026

### What's New

#### CGSpec Dualization (`dualize` module)

A new `dualize` module implements conjugation of CGSpecs. The canonical conjugate
convention flips all edge directions relative to the original spec (first \(n-1\) edges
become Outgoing, last edge becomes Incoming), with an accumulated FS phase correction
for any edge deviating from that pattern.

- `compute_conjugate(spec)` — returns `(phase, conj_spec)`: the conjugated CGSpec with
  all edge directions flipped, and the cumulated FS phase factor (`+1.0` or `−1.0`)
- `fs_phase_for_spin(j)` — returns \((-1)^{2j}\) for a single spin

Both functions are exposed in the Python bindings and added to `__all__`.

#### FS Phase Removed from X-Symbol Computation

The integrated FS phase bookkeeping has been removed from `compute_xsymbol`. X-symbols
now return bare recoupling coefficients, consistent with the mathematical definition.
Users requiring FS phase correction should apply `compute_conjugate` or
`fs_phase_for_spin` explicitly.

The `fs_phase` module has been removed; its functionality is superseded by `dualize`.

#### Expanded Test Suite

59 net Python tests added (99 new, 40 removed); Rust suite unchanged:

| Suite | v0.1.1 | v0.1.2 | Change |
|---|---|---|---|
| `test_conjugate` | — | 60 | +60 |
| `test_xr_consistency` | — | 39 | +39 |
| `test_canonical_basis` | 97 | 57 | −40 |
| *(other Python suites unchanged)* | 176 | 176 | — |
| **Python total** | **273** | **332** | **+59** |
| Rust (all suites unchanged) | 111 | 111 | — |
| **Grand total** | **384** | **443** | **+59** |

### Statistics

- **443 tests** (332 Python + 111 Rust)
- **12 commits** since v0.1.1
- 1 new source file: `src/builders/dualize.rs`
- 1 removed source file: `src/builders/fs_phase.rs`
- 2 new test files: `test_conjugate.py`, `test_xr_consistency.py`

### API Changes

| Symbol | Kind | Change |
|---|---|---|
| `compute_conjugate` | function | added — conjugate CGSpec with FS phase |
| `fs_phase_for_spin` | function | added — standalone per-spin FS phase |
| `compute_fs_phase` | function | removed — superseded by `compute_conjugate` |

---

## 0.1.1 — February 26, 2026

### What's New

#### Frobenius-Schur Phase Bookkeeping

A new `fs_phase` module implements the FS phase factor \((-1)^{2j}\) that arises when
contracting a pair of edges in opposite canonical directions. The phase is accumulated
over all contracted pairs and integrated directly into `compute_xsymbol`:

- **First-region pairs** (both axes `< n−1`): phase applies when directions are
  `(Incoming, Outgoing)`
- **Last-edge pairs** (both axes `== n−1`): phase applies when directions are
  `(Outgoing, Incoming)`

`compute_fs_phase(spec_a, spec_b, contraction)` is also exposed as a standalone Python
function for inspection and testing.

#### Direction Class in Python

The `Direction` enum (`Incoming` / `Outgoing`) is now exported from the Python package,
making edge direction explicit in Python-level code.

#### Canonical Basis Generalised to n ≥ 2 Edges

The canonical basis builder and OM tensor construction have been refactored to correctly
handle all configurations with two or more external edges.

#### Expanded Test Suite

165 new tests added across Python and Rust. New test categories include:

- `Direction` class construction and behaviour
- X-symbol 2-edge and 3-edge consistency and inversion checks
- R-symbol two-edge configuration tests
- Canonical basis two-edge identity and cross-Gram orthogonality
- Canonical basis stress tests for large edge counts

### Statistics

- **384 tests** (273 Python + 111 Rust)
- **23 commits** since v0.1.0
- 1 new source file: `src/builders/fs_phase.rs`

### API Changes

| Symbol | Kind | Notes |
|---|---|---|
| `Direction` | type | `Incoming` / `Outgoing` enum, now exported to Python |
| `compute_fs_phase` | function | standalone FS phase computation |

---

## 0.1.0 — February 16, 2026

Initial stable release.

### Core Features

- **X-symbols** (`compute_xsymbol`): tensor contraction coefficients \(X^\gamma_{\alpha\beta}\)
  coupling two CG tensors into an output CG tensor, with full outer multiplicity support
- **R-symbols** (`compute_rsymbol`): tensor permutation coefficients encoding the effect
  of transposing edges in a CG tensor
- **Clebsch-Gordan coefficients** with Condon-Shortley phase convention
- Left-associative fusion-tree canonical basis for arbitrary edge configurations
- Full outer multiplicity (OM) enumeration via `CGSpec`
- Persistent SQLite caching for canonical basis data
- In-memory caching for X-symbol and R-symbol results with full lifecycle control
- PyO3-based Python bindings with ABI3 compatibility (Python ≥ 3.11)
- NumPy integration — all symbol tensors returned as `numpy.ndarray`

### Statistics

- **219 tests** (119 Python + 100 Rust)
- **62 commits** across 2 feature branches
- GPL-3.0 licence

### Initial API Surface

**Core types:** `Spin`, `Edge`, `CGSpec`, `Contraction`

**Computation:** `canonical_basis`, `compute_xsymbol`, `compute_rsymbol`

**Database & Cache:** `startup_database`, `set_cache_path`, `reset_caches`,
`clear_all_caches`, `get_cache_stats`, `print_cache_stats`, `TestCacheContext`
