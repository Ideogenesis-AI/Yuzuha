# Copyright (C) 2026 Changkai Zhang.
#
# This file is part of Yuzuha library.
#
# Yuzuha is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published
# by the Free Software Foundation, either version 3 of the License,
# or (at your option) any later version.
#
# Yuzuha is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Yuzuha. If not, see <https://www.gnu.org/licenses/>.

"""
Cache management for the canonical basis, X-symbol and R-symbol caches.

The three SQLite databases (``cgbasis.db``, ``xsymbol.db``, ``rsymbol.db``)
are implemented in the Rust extension, which shares one cache directory
across all of them. This module is the Python face of that implementation.
"""

import os
from pathlib import Path
from typing import Any, Self

from . import yuzuha as _ext
from .yuzuha import (
    CgBasisCache,
    RSymbolCache,
    XSymbolCache,
    _TestCacheGuard,
)

__all__ = [
    "CgBasisCache",
    "XSymbolCache",
    "RSymbolCache",
    "TestCacheContext",
    "get_cache_dir",
    "set_cache_path",
    "reset_caches",
    "clear_all_caches",
    "clear_symbol_caches",
    "get_cache_stats",
    "print_cache_stats",
    "get_cgbasis_cache",
    "get_xsymbol_cache",
    "get_rsymbol_cache",
]

# Process-wide caches; each follows the cache directory on every operation.
_cgbasis_cache = CgBasisCache()
_xsymbol_cache = XSymbolCache()
_rsymbol_cache = RSymbolCache()


def get_cache_dir() -> Path:
    """
    Get the cache directory path for the calling thread.

    Priority:
    1. Thread-local override, set by ``TestCacheContext``
    2. Process-wide override, set by ``set_cache_path``
    3. ``YUZUHA_CACHE_PATH`` environment variable
    4. Default: ``.yuzuha/`` in current directory

    Returns
    -------
    Path
        Cache directory path
    """
    return _ext.get_cache_dir()


def set_cache_path(path: str | os.PathLike[str] | None) -> None:
    """
    Set the cache directory path programmatically.

    The path applies to the whole process and outranks the
    ``YUZUHA_CACHE_PATH`` environment variable. If the calling thread is inside
    a ``TestCacheContext`` block, the context's thread-local path takes
    precedence and this call has no visible effect for the duration of that
    context. Open database connections follow the new directory on their
    next use.

    Parameters
    ----------
    path : str, os.PathLike or None
        Cache directory path. If None, removes the override and falls back
        to ``YUZUHA_CACHE_PATH``, or to the default ``.yuzuha/`` directory if
        the variable is unset.
    """
    _ext.set_cache_path(None if path is None else os.fspath(path))


def reset_caches() -> None:
    """
    Close the connections of all three caches.

    Stored data is untouched; the next operation on each cache reopens its
    database at the then-current cache directory.
    """
    _ext.reset_caches()


def clear_all_caches() -> None:
    """
    Clear all caches (canonical basis, X-symbol and R-symbol).

    This removes all cached entries from the three databases but keeps
    the database files and schema intact.

    Examples
    --------
    >>> import yuzuha
    >>> yuzuha.clear_all_caches()
    """
    _ext.clear_all_caches()


def clear_symbol_caches() -> None:
    """
    Clear the X-symbol and R-symbol caches only.

    The canonical basis cache is left intact, so later symbol computations
    still avoid rebuilding bases. The database files and schema are kept.

    Examples
    --------
    >>> import yuzuha
    >>> yuzuha.clear_symbol_caches()
    """
    _ext.clear_symbol_caches()


def get_cache_stats() -> dict[str, dict[str, Any]]:
    """
    Get statistics for all caches.

    Returns
    -------
    dict[str, dict[str, Any]]
        Dictionary with keys ``'cgbasis'``, ``'xsymbol'`` and ``'rsymbol'``, each
        containing cache statistics (``size``, ``db_path``, ``db_size_bytes``).

    Examples
    --------
    >>> import yuzuha
    >>> stats = yuzuha.get_cache_stats()
    >>> print(f"X-symbol cache has {stats['xsymbol']['size']} entries")
    >>> print(f"R-symbol cache has {stats['rsymbol']['size']} entries")
    """
    return _ext.get_cache_stats()


def print_cache_stats() -> None:
    """
    Print a formatted summary of cache statistics.

    This is a convenience function for quickly inspecting cache status.

    Examples
    --------
    >>> import yuzuha
    >>> yuzuha.print_cache_stats()
    CG basis cache:
      Entries: 120
      Database: .yuzuha/cgbasis.db
      Size: 3.4 MB

    X-symbol cache:
      Entries: 42
      Database: .yuzuha/xsymbol.db
      Size: 1.2 MB

    R-symbol cache:
      Entries: 18
      Database: .yuzuha/rsymbol.db
      Size: 0.5 MB
    """
    print(_ext.format_cache_stats())


def get_cgbasis_cache() -> CgBasisCache:
    """
    Get the process-wide canonical basis cache.

    Returns
    -------
    CgBasisCache
        Cache backed by ``cgbasis.db`` in the current cache directory.
    """
    return _cgbasis_cache


def get_xsymbol_cache() -> XSymbolCache:
    """
    Get the process-wide X-symbol cache.

    Returns
    -------
    XSymbolCache
        Cache backed by ``xsymbol.db`` in the current cache directory.
    """
    return _xsymbol_cache


def get_rsymbol_cache() -> RSymbolCache:
    """
    Get the process-wide R-symbol cache.

    Returns
    -------
    RSymbolCache
        Cache backed by ``rsymbol.db`` in the current cache directory.
    """
    return _rsymbol_cache


class TestCacheContext:
    """
    Context manager for isolated cache testing.

    Redirects all three caches of the calling thread to a fresh temporary
    directory, exposed as ``temp_dir``, and deletes it on exit. Contexts
    nest: leaving one restores the directory that was active on entry.

    Examples
    --------
    >>> with TestCacheContext():
    ...     # All cache operations use temporary directory
    ...     x_array, spec_c = fetch_xsymbol(spec_a, spec_b, contraction)
    """

    def __init__(self) -> None:
        self.temp_dir: Path | None = None
        self._guard: _TestCacheGuard | None = None

    def __enter__(self) -> Self:
        self._guard = _TestCacheGuard()
        self.temp_dir = self._guard.dir
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        if self._guard is not None:
            self._guard.close()
            self._guard = None
