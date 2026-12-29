# Contributing

We welcome contributions from the community! Whether you are fixing bugs, adding features,
improving algorithms, or enhancing documentation, your help is appreciated.

## How to Contribute

### Reporting Issues

If you find a bug or have a feature request, please
[open an issue](https://github.com/Ideogenesis-AI/Yuzuha/issues) on GitHub. Recoupling
coefficients are easy to disagree about for convention reasons, so a report is far more
useful with the following, which separates a convention mismatch from a genuine bug:

- Your Python and NumPy versions
- A minimal reproducible example, including how the `CGSpec` was constructed
- The expected and actual output, and where the expectation comes from if it is a
  published table or another library

### Submitting Pull Requests

The usual GitHub flow applies:

1. Fork the repository on GitHub
2. Create a branch from `develop` for your change
3. Make your changes, adding tests where appropriate
4. Run the test suite and ensure it passes
5. Open a pull request with a clear description of your changes

Changes that alter computed values deserve particular care, because cached results from
an earlier version remain on disk and will be returned in preference to the new
computation. If a change is intended to alter outputs, say so in the pull request
description so that the cache-invalidation question gets addressed.

### Development Setup

Building from source requires Rust 1.85 or higher; the
[installation guide](installation.md) covers the toolchain setup. Note that `maturin
develop` compiles the extension into the active environment, so the build step has to
be repeated after every change to the Rust sources — editable installs only cover
the Python layer.

```bash
git clone https://github.com/Ideogenesis-AI/Yuzuha.git
cd Yuzuha

# Install dev and lint dependency groups (pip >= 25.1; with uv: uv sync --group dev --group lint)
pip install -e . --group dev --group lint

# Build the Rust extension
maturin develop --release

# Run tests
pytest
```

### Running Tests

Yuzuha has two test suites:

```bash
# Python tests (pytest)
pytest

# Rust tests (cargo)
cargo test
```

The Python suite covers the full API including integration tests. The Rust suite covers
internal algorithms like CG coefficient computation and CGSpec logic, as well as the
caches, which are implemented in Rust.

### Where to Place a Rust Test

Rust tests live in two places, and which one you pick is determined by what the test
asserts, not by what it happens to call.

**Inline `#[cfg(test)] mod tests`, at the bottom of the source file**, holds unit tests of
a single function: constructors, accessors, `Display` and operator impls, and error
branches. Anything that touches a private item *must* go here, because `tests/rust/` can
only reach the public API. `resolve_cache_dir` in `src/cache/path.rs`, `encode_spec` and
`decode_spec` in `src/cache/store.rs`, and `build_permuted_spec` in
`src/builders/rsymbol.rs`, are only testable from inline modules.

**`tests/rust/`** holds tests of mathematical properties that span several functions:
orthonormality of the canonical basis, unitarity of R-symbols, F-symbol and X-symbol
consistency between equivalent contraction paths, Clebsch-Gordan values checked against
published tables, and concurrency behaviour. These tests exercise the crate the way a
downstream user would, through `yuzuha::` imports only.

Shared fixtures for the integration suite belong in `tests/rust/common.rs`. New
integration files must be registered in `tests/rust.rs`, which is the single entry point
Cargo compiles. Tests must never write to the default `.yuzuha/` cache: Rust tests that
reach a cache hold a `TestCacheGuard`, while the Python suite is redirected by
`tests/python/conftest.py` (with `TestCacheContext` available when a test needs a fresh
cache of its own).

### Test Coverage

The project holds *production line coverage* above 95% for the Rust library, the Python
bindings, and the Python package independently. Production coverage excludes lines inside
inline `#[cfg(test)]` modules, so a file cannot raise its score by testing its own test
code.

```bash
# One-off tooling setup; Coverage.py comes with the dev dependency group
cargo install cargo-llvm-cov
rustup component add llvm-tools-preview

# Rust library
cargo llvm-cov --summary-only

# Python package
coverage run --source yuzuha -m pytest && coverage report -m
```

Install `llvm-tools-preview` without relying on a system LLVM: the coverage format is
versioned with the compiler, and an `llvm-cov` from Xcode or Homebrew will refuse to read
profiles produced by `rustc`.

Two caveats when reading those numbers. `cargo llvm-cov` counts inline test modules, which
are themselves almost fully covered, so its figure is optimistic relative to the metric
above; use `--lcov` output and discard the lines at or after each file's first
`#[cfg(test)]` to reproduce the production figure. And `src/bindings.rs` is absent from
the report entirely, because it only compiles under the `python` feature — measuring it
means building an extension with `RUSTFLAGS="-C instrument-coverage"`, running pytest
against that build with `LLVM_PROFILE_FILE` set, and reporting the resulting profiles with
`llvm-cov`. Remember to reinstall a clean release build afterwards, since an instrumented
extension is slow and writes profile data on every run.

When adding code, check the uncovered lines instead of the percentage. A few lines are
genuinely unreachable and are expected to stay uncovered: the `?` arms on the infallible
`build_cg3` in `src/builders/builders.rs`, and the `InvalidMagneticNumber`,
`TriangleViolation`, and `EdgeNotFound`/`DimensionMismatch` conversion arms in
`src/bindings.rs`, which nothing in the crate ever constructs on a path reachable from
Python.

## Code Style

Run the formatters, linters, and documentation checks before opening a pull request:

- **Rust**: `cargo fmt --all`, `cargo clippy --all-targets --all-features -- -D warnings`,
  and `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps`
- **Python**: `ruff format .`, `ruff check .`, and `mypy` (configured in `pyproject.toml`,
  installable via the `lint` dependency group)
- **Docs**: `mkdocs serve` to preview the documentation site locally (installable via the
  `docs` dependency group)

## Areas for Contribution

Contributions are welcome anywhere, but these are the areas where help would make the
most difference right now:

- **Performance**: Algorithmic improvements to CG basis construction or outer-multiplicity
  (OM) enumeration
- **Testing**: Additional edge cases or stress tests
- **Documentation**: Corrections, clarifications, or additional examples
- **Feature requests**: New utility functions, additional cache backends, etc.

## Contact

Yuzuha is created and maintained by [Changkai Zhang](https://chx-zh.cc) as part of the
Ideogenesis-AI effort. If you have questions about contributing or are interested in
collaboration, please open an issue or contact the maintainer directly.
