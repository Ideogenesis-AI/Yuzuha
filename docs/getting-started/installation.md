# Installation

Yuzuha is a Python library with a Rust core, distributed as a binary wheel on PyPI.
This guide covers installation options for both end users and contributors.

## Installing from PyPI

The recommended way to install Yuzuha is via pip:

```bash
pip install yuzuha
```

This installs the pre-compiled Rust extension and the Python package. The only runtime
dependency is NumPy 2.0 or higher.

### Requirements

- **Python**: 3.11 or higher
- **NumPy**: 2.0 or higher

The NumPy floor is not arbitrary: the extension is built against the NumPy 2.x
ABI-stable interface, so a 1.x installation will fail at import.

## Installing from Source

If you need the latest development version or want to contribute to Yuzuha, build from
source using [Maturin](https://www.maturin.rs/).

### Prerequisites

The crate uses the 2024 edition, so the compiler must be Rust 1.85 or higher. Install Rust and Maturin:

```bash
# Install Rust via rustup
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Install Maturin
pip install maturin
```

### Building and Installing

```bash
# Clone the repository
git clone https://github.com/Ideogenesis-AI/Yuzuha.git
cd Yuzuha

# Build and install in development mode (editable install)
maturin develop --release

# Or install with test dependencies (pip >= 25.1; with uv: uv sync --group dev)
pip install -e . --group dev
maturin develop --release
```

The `--release` flag enables Rust optimizations; omit it for faster compile times during
development (at the cost of runtime performance).

### Running Tests

The Python suite runs against whatever build is currently installed in the environment,
so run `maturin develop` first if you have touched the Rust sources:

```bash
pytest
```

The crate also has a Rust-side suite, run with `cargo test`; see
[Contributing](contributing.md) for that and for the coverage tooling.

## Verifying Installation

Verify that Yuzuha is installed and functioning correctly:

```python
import yuzuha

# Create a spin-1/2 representation
j = yuzuha.Spin(1)          # Spin(n) represents j = n/2, so Spin(1) = j=1/2
print(j.value())            # 0.5

# Build a 3rd-order CG specification
spec = yuzuha.CGSpec.from_edges([
    yuzuha.Edge.incoming(j),
    yuzuha.Edge.incoming(j),
    yuzuha.Edge.outgoing(yuzuha.Spin(2)),  # j=1
])
print(spec.num_external())  # 3
print(spec.om_dimension())  # 1

# Compute the canonical basis
import numpy as np
basis = yuzuha.canonical_basis(spec)
print(basis.shape)          # (2, 2, 3, 1)
```

## Cache Directory

Yuzuha automatically creates a `.yuzuha/` directory in the current working directory to
store the SQLite databases for X-symbol, R-symbol, and canonical-basis caches. You can
override this location:

```bash
# Via environment variable
export YUZUHA_CACHE_PATH=/path/to/cache
```

Or set the cache path programmatically in Python:

```python
import tempfile
import yuzuha

with tempfile.TemporaryDirectory() as cache_dir:
    # Replace cache_dir with your preferred cache directory
    yuzuha.set_cache_path(cache_dir)
    yuzuha.set_cache_path(None)  # restore default resolution
```

See [Cache Management](../api/caching/cache.md) for details.

## Troubleshooting

### Python Version

Ensure you are using Python 3.11 or higher:

```bash
python --version
```

### NumPy Version

Yuzuha requires NumPy 2.0 or higher for the ABI-stable extension interface:

```bash
pip install --upgrade numpy
```

### Rust Build Errors

Source builds need Rust 1.85 or higher, the first release that supports edition 2024.
Check the compiler, and install a current stable release if it is behind:

```bash
rustc --version
rustup update stable
```

## Next Steps

Once installed, continue with:

- **[Core Concepts](core-concepts.md)**: Understand spins, edges, CG specifications, and
  the outer-multiplicity (OM) index
- **[API Reference](../api/index.md)**: Detailed documentation for all types and functions
