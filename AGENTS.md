# AGENTS.md

Guidance for AI coding agents working on Yuzuha. The full contributor guide is [docs/getting-started/contributing.md](docs/getting-started/contributing.md); read it before changing the Rust crate or adding tests.

## Project overview

Yuzuha is a library for computing SU(2) recoupling coefficients (X-symbols and R-symbols) for tensor networks. It serves as the recoupling engine of the Nicole tensor library.

- The **crate** (`src/`) is written in Rust and holds the only implementation of every computation and cache.
- The **bindings** (`src/bindings.rs`) expose the crate to Python through PyO3, under the `python` feature.
- The **Python package** (`python/yuzuha/`) is a thin wrapper over the compiled extension `yuzuha.yuzuha`.

Yuzuha is also the reference implementation, for SU(2), of the Yuzuha Protocol specified in `docs/protocol/`.

| Path | Holds |
| --- | --- |
| `src/core.rs` | The core types: `Spin`, `Direction`, `Edge`, `CGSpec`, `CGTensor`, `Contraction` |
| `src/primitives/` | Clebsch-Gordan coefficients, the invariant metric, and triangle rules |
| `src/builders/` | Canonical bases, X-symbols, R-symbols, and conjugation |
| `src/cache/`, `src/database.rs` | The SQLite caches and their pre-population |
| `python/yuzuha/` | The Python package, the type stubs `yuzuha.pyi`, and the `py.typed` marker |
| `tests/` | The Python and Rust test suites |
| `docs/` | The MkDocs site, including the protocol specification |

## Ground rules

- Implement all computation and caching in the crate. Keep the Python package free of logic that Rust users would miss.
- When the Python API changes, update `src/bindings.rs`, `python/yuzuha/yuzuha.pyi`, and the exports in `python/yuzuha/__init__.py` together.
- Keep the split between the two families of entry points: `compute_*` never touches the X-symbol and R-symbol caches, while `fetch_*` goes through them. Both must return bitwise-equal values.
- Treat the sign, phase, normalization, and fusion-tree conventions in `docs/protocol/conventions/` as fixed. Never adjust a sign or phase only to make a test pass.
- Caches written by earlier versions stay on disk and take precedence over fresh computation. Do not change computed values, cache keys, or the storage format unless explicitly asked, and state the consequence for existing caches when you do.
- Never weaken or skip an existing test to make a change pass.
- Do not install packages or change project dependencies unless explicitly asked.

## Commands

Run these from an environment with the `dev` and `lint` dependency groups installed. The contributor guide covers the setup and the coverage measurements.

```bash
maturin develop --release             # rebuild the extension after editing Rust
pytest                                # Python suite, against the built extension
ruff format --check .                 # Python formatter
ruff check .                          # Python linter
mypy                                  # Python type checker
cargo test                            # Rust unit, integration, and doc tests
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
mkdocs serve                          # local documentation site
```

`ruff format --check`, `ruff check`, `mypy`, `cargo fmt --all -- --check`, and `cargo clippy` must all pass. If they report problems in code unrelated to your change, fix those in separate commits.

## Terminology

Use these terms consistently in code, comments, and documentation:

- **edge**: an `Edge` object or the concept it represents, a spin with a direction, attached to a CG tensor.
- **axis**: an `int` referring to the position of an edge within a spec or tensor.
- **index**: a label running over the values of a dimension, such as the OM index or a magnetic index. Do not use it for an edge.
- **OM**: outer multiplicity. Spell it out at first use in a documentation page.
- **spec**: a `CGSpec` object, comprising the edges and internal spins of a CG tensor.
- Never use "leg" or "legs" for any of the above.
- Use **non-Abelian** sparingly. **generic** is an acceptable alternative where it fits (e.g. "generic symmetry group").

Spins and magnetic numbers are stored as doubled integers, so `Spin(1)` is j = 1/2 and `Spin(2)` is j = 1. State which form is meant wherever a bare number could be read either way.

## Code style

Write idiomatic Rust and Python, and match the conventions of surrounding files where the rules below do not specify otherwise.

### Both languages

- Inline a small helper that has a single caller.
- Avoid `result` as a variable name or as part of one.
- Comment generously. Explain the reasoning behind decisions, algorithmic choices, edge cases, and non-obvious constraints. Brief comments on what the code does are welcome where it is dense or mathematical.
- In prose, comments, and docstrings, use American English and one space between sentences.
- Use single backticks for inline code in Markdown and Rust doc comments, and double backticks in Python docstrings (including Python docstrings in `src/bindings.rs` and `python/yuzuha/yuzuha.pyi`). Do not use `::` as punctuation or markup; Rust paths and mkdocstrings directives are exempt.

### Rust

- Start each file with the GPL license header, followed by the `//!` module documentation.
- Place module-level `const`, `static`, and shared type aliases at the top of a file (or beside their sole user when narrowly scoped). Otherwise place public items first, followed by private helpers, both at module level and within an `impl` block.
- Document every public item, with `# Errors` and `# Panics` sections where they apply.
- Return a `YuzuhaError` for every failure that a caller, the file system, or a cache can trigger. Never use `unwrap` or `panic!` in library code. `expect` is allowed only for a true invariant, with a message stating why it holds.
- A symbol cache that cannot be opened, read, or written counts as a miss in `fetch_*`. It must not fail the computation.
- Release the GIL in the bindings while symbols and bases are computed.
- Avoid `unsafe`. Where the PyO3 layer needs it, allow it locally with a `// SAFETY:` comment.

### Python

- Order each file as: GPL license header, module docstring, then standard library, third-party, and local relative imports.
- Place private helpers before the public functions that use them.
- Name functions and variables in `snake_case`, classes in `PascalCase`, and private helpers with a leading underscore.
- Keep lines within 100 characters.
- Annotate all public function signatures. Use PEP 585 built-in generics (`list`, `tuple`, `dict`, `collections.abc`) and PEP 604 unions (`X | Y`, `X | None`).
- Write docstrings in NumPy style, never Sphinx/RST style (no `:param x:`, `:returns:`, `:func:`, or `:attr:`). A single line is enough for simple functions and private helpers. Non-trivial public functions use underlined sections, with `name : type` parameter entries:

```python
def foo(x: int, y: str) -> bool:
    """One-line summary.

    Parameters
    ----------
    x : int
        Description of x.
    y : str
        Description of y.

    Returns
    -------
    bool
        Description of return value.

    Raises
    ------
    ValueError
        When something is wrong.
    """
```

## Tests

Place a test by what it asserts:

| Location | Holds |
| --- | --- |
| Inline `#[cfg(test)]` modules in `src/` | Unit tests of a single function, error branches, and private items |
| `tests/rust/` | Mathematical properties and cache behavior, through the public Rust API |
| `tests/python/` | The Python API, including the bindings and their error conversions |

- Register a new file under `tests/rust/` in `tests/rust.rs`, and put shared fixtures in `tests/rust/common.rs`.
- Never let a test touch the default `.yuzuha/` cache. Rust tests that reach a cache hold a `TestCacheGuard`. The Python suite is redirected by `tests/python/conftest.py`; use `TestCacheContext` where a test needs a cache of its own.
- Check mathematical identities (orthonormality, unitarity, consistency between contraction paths) or published values, in addition to shapes.
- Line coverage must stay above 95% for the crate, the bindings, and the Python package independently. Lines inside inline test modules do not count.

## Documentation pages

Update the documentation for every user-facing change. Pages under `docs/api/` follow this structure:

1. An H1 with the symbol or topic name only, such as `# X-Symbol`.
2. A lede of two or three sentences: what the call returns, the mechanism, and when to reach for it.
3. The mkdocstrings block, where the page documents a single symbol:

```yaml
::: yuzuha.<symbol>
    options:
      show_source: false
      heading_level: 2
```

4. The sections `## Description`, `## See Also`, and `## Notes`, in this order. Topics such as `### Usage` and `### Caching` are subsections of `## Description`.

Further conventions:

- Aim for 250 to 450 words of connected prose. Exceed this only for genuine reference material.
- Cover the mechanism, input constraints, and nearest alternative in `## Description`. Write `## Notes` in complete sentences.
- State each identity or convention once, on the page that owns it, and link to it from elsewhere.
- Keep the specification pages under `docs/protocol/` self-contained, so that a second implementer could work from them alone. State requirements in place, without deferring to the API reference or the SU(2) convention pages.
- Link to other pages of the site by relative Markdown path, never by absolute URL.
- Use fenced `python` blocks for runnable examples, and fences without a language tag for ASCII diagrams and terminal output. Every `python` example must execute as written.

## Commits and pull requests

- Branch from `develop`.
- Give each commit exactly one topic: a self-contained change that one subject line can describe without "and". Keep features, fixes, refactors, and cleanups in separate commits.
- When the changes to one file span several topics, split them into several commits, one per topic.
- Write an imperative subject line in sentence case with no trailing period, then a blank line and a prose paragraph explaining what was done and why.
- Keep each pull request focused, make sure all tests pass, and update the changelog where applicable.
