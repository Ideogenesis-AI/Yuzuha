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
Tests for X-symbol and R-symbol caching.

Tests the caching mechanism to ensure results are correctly stored
and retrieved, and that cache keys are properly differentiated.
"""

import io
import sqlite3
import struct

import numpy as np
import yuzuha


class TestXSymbolCaching:
    """Tests for X-symbol caching."""

    def test_cache_miss_then_hit(self):
        """Test cache miss followed by cache hit for X-symbols."""
        with yuzuha.TestCacheContext():
            j_half = yuzuha.Spin(1)
            j1 = yuzuha.Spin(2)

            spec_a = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.outgoing(j1),
                ]
            )

            spec_b = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.outgoing(j_half),
                    yuzuha.Edge.outgoing(j_half),
                ]
            )

            contraction = yuzuha.Contraction([2], [0])

            # First call - cache miss
            x1, spec_c1 = yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)

            # Second call - cache hit
            x2, spec_c2 = yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)

            # Results should be identical
            assert np.allclose(x1, x2)
            assert spec_c1.om_dimension() == spec_c2.om_dimension()
            assert spec_c1.num_external() == spec_c2.num_external()

    def test_cached_values_correct(self):
        """Test that cached values match freshly computed values."""
        with yuzuha.TestCacheContext():
            j_half = yuzuha.Spin(1)
            j1 = yuzuha.Spin(2)

            spec_a = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.outgoing(j1),
                ]
            )

            spec_b = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.outgoing(j_half),
                    yuzuha.Edge.outgoing(j_half),
                ]
            )

            contraction = yuzuha.Contraction([2], [0])

            # The first call stores the result, the second reads it back
            yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)
            x_cached, spec_c_cached = yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)

            x_fresh, spec_c_fresh = yuzuha.compute_xsymbol(spec_a, spec_b, contraction)

            # The cache must be bitwise transparent
            assert np.array_equal(x_cached, x_fresh)
            assert spec_c_cached == spec_c_fresh

    def test_different_contractions_different_keys(self):
        """Test that different contractions produce different cache entries."""
        with yuzuha.TestCacheContext():
            j_half = yuzuha.Spin(1)
            j1 = yuzuha.Spin(2)

            spec_a = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.outgoing(j1),
                    yuzuha.Edge.outgoing(j1),
                ]
            )

            spec_b = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.outgoing(j_half),
                    yuzuha.Edge.outgoing(j_half),
                ]
            )

            # Different contractions
            contraction1 = yuzuha.Contraction([2], [0])
            contraction2 = yuzuha.Contraction([3], [0])

            x1, _ = yuzuha.fetch_xsymbol(spec_a, spec_b, contraction1)
            x2, _ = yuzuha.fetch_xsymbol(spec_a, spec_b, contraction2)

            # Results should be different and stored as separate entries
            assert not np.allclose(x1, x2)
            from yuzuha.cache import get_xsymbol_cache

            assert get_xsymbol_cache().size() == 2

    def test_different_spins_different_keys(self):
        """Test that different edge spins produce different cache entries."""
        with yuzuha.TestCacheContext():
            j_half = yuzuha.Spin(1)
            j1 = yuzuha.Spin(2)

            # Configuration 1
            spec_a1 = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.outgoing(j1),
                ]
            )

            spec_b1 = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.outgoing(j_half),
                    yuzuha.Edge.outgoing(j_half),
                ]
            )

            # Configuration 2 (different spins but still valid)
            spec_a2 = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.outgoing(j1),
                ]
            )

            spec_b2 = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.outgoing(j_half),
                    yuzuha.Edge.outgoing(j_half),
                ]
            )

            contraction = yuzuha.Contraction([2], [0])

            yuzuha.fetch_xsymbol(spec_a1, spec_b1, contraction)
            yuzuha.fetch_xsymbol(spec_a2, spec_b2, contraction)

            # Verify both are cached separately
            from yuzuha.cache import get_xsymbol_cache

            cache = get_xsymbol_cache()
            assert cache.size() == 2  # Two distinct cache entries

    def test_different_directions_different_keys(self):
        """Test that different edge directions produce different cache entries."""
        with yuzuha.TestCacheContext():
            j_half = yuzuha.Spin(1)
            j1 = yuzuha.Spin(2)

            # Configuration 1
            spec_a1 = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.outgoing(j1),
                ]
            )

            # Configuration 2 (different directions)
            spec_a2 = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.outgoing(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.outgoing(j1),
                ]
            )

            spec_b = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.outgoing(j_half),
                    yuzuha.Edge.outgoing(j_half),
                ]
            )

            contraction = yuzuha.Contraction([2], [0])

            yuzuha.fetch_xsymbol(spec_a1, spec_b, contraction)
            yuzuha.fetch_xsymbol(spec_a2, spec_b, contraction)

            # Results may be different (different topologies)
            # At minimum, they should be separately cached
            from yuzuha.cache import get_xsymbol_cache

            cache = get_xsymbol_cache()
            assert cache.size() == 2

    def test_cache_isolation_between_contexts(self):
        """Test that different TestCacheContext instances are isolated."""
        j_half = yuzuha.Spin(1)
        j1 = yuzuha.Spin(2)

        spec_a = yuzuha.CGSpec.from_edges(
            [
                yuzuha.Edge.incoming(j_half),
                yuzuha.Edge.incoming(j_half),
                yuzuha.Edge.outgoing(j1),
            ]
        )

        spec_b = yuzuha.CGSpec.from_edges(
            [
                yuzuha.Edge.incoming(j1),
                yuzuha.Edge.outgoing(j_half),
                yuzuha.Edge.outgoing(j_half),
            ]
        )

        contraction = yuzuha.Contraction([2], [0])

        # First context
        with yuzuha.TestCacheContext():
            yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)
            from yuzuha.cache import get_xsymbol_cache

            cache1 = get_xsymbol_cache()
            size1 = cache1.size()
            assert size1 == 1

        # Second context (should be empty)
        with yuzuha.TestCacheContext():
            from yuzuha.cache import get_xsymbol_cache

            cache2 = get_xsymbol_cache()
            size2 = cache2.size()
            assert size2 == 0

    def test_cache_avoids_recomputation(self):
        """A hit must return the stored entry rather than recompute it."""
        with yuzuha.TestCacheContext():
            j_half = yuzuha.Spin(1)
            j1 = yuzuha.Spin(2)

            spec_a = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.outgoing(j1),
                ]
            )

            spec_b = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.outgoing(j_half),
                    yuzuha.Edge.outgoing(j_half),
                ]
            )

            contraction = yuzuha.Contraction([2], [0])

            x1, spec_c = yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)  # miss

            # Overwrite the entry with a value no computation would produce;
            # a hit has to return it verbatim.
            from yuzuha.cache import get_xsymbol_cache

            sentinel = np.full_like(x1, 42.0)
            get_xsymbol_cache().store(spec_a, spec_b, contraction, sentinel, spec_c)

            x2, _ = yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)  # hit
            assert np.array_equal(x2, sentinel)


class TestRSymbolCaching:
    """Tests for R-symbol caching."""

    def test_cache_miss_then_hit(self):
        """Test cache miss followed by cache hit for R-symbols."""
        with yuzuha.TestCacheContext():
            j_half = yuzuha.Spin(1)
            spec = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                ]
            )

            permutation = [1, 0, 2, 3]

            # First call - cache miss
            r1, spec_perm1 = yuzuha.fetch_rsymbol(spec, permutation)

            # Second call - cache hit
            r2, spec_perm2 = yuzuha.fetch_rsymbol(spec, permutation)

            # Results should be identical
            assert np.allclose(r1, r2)
            assert spec_perm1.om_dimension() == spec_perm2.om_dimension()

    def test_cached_values_correct(self):
        """Test that cached values match freshly computed values."""
        with yuzuha.TestCacheContext():
            j_half = yuzuha.Spin(1)
            spec = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                ]
            )

            permutation = [1, 0, 2, 3]

            # The first call stores the result, the second reads it back
            yuzuha.fetch_rsymbol(spec, permutation)
            r_cached, spec_perm_cached = yuzuha.fetch_rsymbol(spec, permutation)

            r_fresh, spec_perm_fresh = yuzuha.compute_rsymbol(spec, permutation)

            # The cache must be bitwise transparent
            assert np.array_equal(r_cached, r_fresh)
            assert spec_perm_cached == spec_perm_fresh

    def test_different_permutations_different_keys(self):
        """Test that different permutations produce different cache entries."""
        with yuzuha.TestCacheContext():
            j_half = yuzuha.Spin(1)
            spec = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                ]
            )

            # Different permutations
            permutation1 = [1, 0, 2, 3]  # Swap first two
            permutation2 = [2, 1, 0, 3]  # Different permutation

            yuzuha.fetch_rsymbol(spec, permutation1)
            yuzuha.fetch_rsymbol(spec, permutation2)

            # Verify both are cached separately
            from yuzuha.cache import get_rsymbol_cache

            cache = get_rsymbol_cache()
            assert cache.size() == 2  # Two distinct cache entries

    def test_different_specs_different_keys(self):
        """Test that different specs produce different cache entries."""
        with yuzuha.TestCacheContext():
            j_half = yuzuha.Spin(1)
            j1 = yuzuha.Spin(2)

            # Configuration 1 (4 spin-1/2)
            spec1 = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                ]
            )

            # Configuration 2 (3 spin-1)
            spec2 = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.incoming(j1),
                ]
            )

            permutation1 = [1, 0, 2, 3]
            permutation2 = [1, 0, 2]

            r1, _ = yuzuha.fetch_rsymbol(spec1, permutation1)
            r2, _ = yuzuha.fetch_rsymbol(spec2, permutation2)

            # Results should be different and stored as separate entries
            assert r1.shape != r2.shape
            from yuzuha.cache import get_rsymbol_cache

            assert get_rsymbol_cache().size() == 2

    def test_identity_permutation(self):
        """Test that identity permutation is cached correctly."""
        with yuzuha.TestCacheContext():
            j_half = yuzuha.Spin(1)
            spec = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                ]
            )

            permutation = [0, 1, 2, 3]

            # First call
            r1, _ = yuzuha.fetch_rsymbol(spec, permutation)

            # Second call (should hit cache)
            r2, _ = yuzuha.fetch_rsymbol(spec, permutation)

            # Should be identity matrix
            assert np.allclose(r1, np.eye(r1.shape[0]))
            assert np.allclose(r1, r2)

    def test_cache_isolation_between_contexts(self):
        """Test that different TestCacheContext instances are isolated."""
        j_half = yuzuha.Spin(1)
        spec = yuzuha.CGSpec.from_edges(
            [
                yuzuha.Edge.incoming(j_half),
                yuzuha.Edge.incoming(j_half),
                yuzuha.Edge.incoming(j_half),
                yuzuha.Edge.incoming(j_half),
            ]
        )

        permutation = [1, 0, 2, 3]

        # First context
        with yuzuha.TestCacheContext():
            yuzuha.fetch_rsymbol(spec, permutation)
            from yuzuha.cache import get_rsymbol_cache

            cache1 = get_rsymbol_cache()
            size1 = cache1.size()
            assert size1 == 1

        # Second context (should be empty)
        with yuzuha.TestCacheContext():
            from yuzuha.cache import get_rsymbol_cache

            cache2 = get_rsymbol_cache()
            size2 = cache2.size()
            assert size2 == 0

    def test_cache_avoids_recomputation(self):
        """A hit must return the stored entry rather than recompute it."""
        with yuzuha.TestCacheContext():
            j1 = yuzuha.Spin(2)
            spec = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.incoming(j1),
                ]
            )

            permutation = [1, 2, 0]

            r1, spec_permuted = yuzuha.fetch_rsymbol(spec, permutation)  # miss

            # Overwrite the entry with a value no computation would produce;
            # a hit has to return it verbatim.
            from yuzuha.cache import get_rsymbol_cache

            sentinel = np.full_like(r1, 42.0)
            get_rsymbol_cache().store(spec, permutation, sentinel, spec_permuted)

            r2, _ = yuzuha.fetch_rsymbol(spec, permutation)  # hit
            assert np.array_equal(r2, sentinel)


class TestCacheUtilities:
    """Tests for cache utility functions."""

    def test_cache_clear_xsymbol(self):
        """Test clearing X-symbol cache."""
        with yuzuha.TestCacheContext():
            j_half = yuzuha.Spin(1)
            j1 = yuzuha.Spin(2)

            spec_a = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.outgoing(j1),
                ]
            )

            spec_b = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.outgoing(j_half),
                    yuzuha.Edge.outgoing(j_half),
                ]
            )

            contraction = yuzuha.Contraction([2], [0])

            # Compute to populate cache
            yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)

            from yuzuha.cache import get_xsymbol_cache

            cache = get_xsymbol_cache()
            assert cache.size() == 1

            # Clear cache
            cache.clear()
            assert cache.size() == 0

    def test_cache_clear_rsymbol(self):
        """Test clearing R-symbol cache."""
        with yuzuha.TestCacheContext():
            j_half = yuzuha.Spin(1)
            spec = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                ]
            )

            permutation = [1, 0, 2, 3]

            # Compute to populate cache
            yuzuha.fetch_rsymbol(spec, permutation)

            from yuzuha.cache import get_rsymbol_cache

            cache = get_rsymbol_cache()
            assert cache.size() == 1

            # Clear cache
            cache.clear()
            assert cache.size() == 0

    def test_cache_size_tracking(self):
        """Test that cache size is tracked correctly."""
        with yuzuha.TestCacheContext():
            j_half = yuzuha.Spin(1)
            j1 = yuzuha.Spin(2)

            from yuzuha.cache import get_xsymbol_cache

            cache = get_xsymbol_cache()
            assert cache.size() == 0

            # Add one entry
            spec_a = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.outgoing(j1),
                ]
            )

            spec_b = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.outgoing(j_half),
                    yuzuha.Edge.outgoing(j_half),
                ]
            )

            contraction = yuzuha.Contraction([2], [0])
            yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)
            assert cache.size() == 1

            # Add another entry (different contraction)
            contraction2 = yuzuha.Contraction([2], [0])
            spec_b2 = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.outgoing(j1),
                    yuzuha.Edge.outgoing(j1),
                ]
            )
            yuzuha.fetch_xsymbol(spec_a, spec_b2, contraction2)
            assert cache.size() == 2

    def test_set_cache_path(self):
        """Test programmatic cache path setting."""
        # Use TestCacheContext which properly handles both Python and Rust caches
        with yuzuha.TestCacheContext() as ctx:
            j_half = yuzuha.Spin(1)
            j1 = yuzuha.Spin(2)

            spec_a = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.outgoing(j1),
                ]
            )

            spec_b = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.outgoing(j_half),
                    yuzuha.Edge.outgoing(j_half),
                ]
            )

            contraction = yuzuha.Contraction([2], [0])

            # Compute (should use test context path)
            yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)

            # Check that database was created in test context location
            temp_dir = ctx.temp_dir
            assert temp_dir is not None
            assert (temp_dir / "xsymbol.db").exists()


class TestCacheStats:
    """Tests for cache stats() and get_cache_stats() / print_cache_stats().

    These exercise the stats() path, which must not deadlock by counting
    entries while already holding the cache's lock.
    """

    def test_xsymbol_stats_does_not_deadlock(self):
        """stats() on XSymbolCache must return without deadlocking."""
        with yuzuha.TestCacheContext():
            from yuzuha.cache import get_xsymbol_cache

            cache = get_xsymbol_cache()
            result = cache.stats()
            assert isinstance(result, dict)
            assert "size" in result
            assert "db_path" in result
            assert "db_size_bytes" in result

    def test_rsymbol_stats_does_not_deadlock(self):
        """stats() on RSymbolCache must return without deadlocking."""
        with yuzuha.TestCacheContext():
            from yuzuha.cache import get_rsymbol_cache

            cache = get_rsymbol_cache()
            result = cache.stats()
            assert isinstance(result, dict)
            assert "size" in result
            assert "db_path" in result
            assert "db_size_bytes" in result

    def test_get_cache_stats_does_not_deadlock(self):
        """get_cache_stats() must return without deadlocking."""
        with yuzuha.TestCacheContext():
            stats = yuzuha.get_cache_stats()
            assert "xsymbol" in stats
            assert "rsymbol" in stats
            assert stats["xsymbol"]["size"] == 0
            assert stats["rsymbol"]["size"] == 0

    def test_print_cache_stats_does_not_deadlock(self, capsys):
        """print_cache_stats() must complete without deadlocking."""
        with yuzuha.TestCacheContext():
            yuzuha.print_cache_stats()
            captured = capsys.readouterr()
            assert "X-symbol cache" in captured.out
            assert "R-symbol cache" in captured.out

    def test_stats_size_reflects_entries(self):
        """stats()['size'] must match the number of cached entries."""
        with yuzuha.TestCacheContext():
            j_half = yuzuha.Spin(1)
            j1 = yuzuha.Spin(2)

            spec_a = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.incoming(j_half),
                    yuzuha.Edge.outgoing(j1),
                ]
            )
            spec_b = yuzuha.CGSpec.from_edges(
                [
                    yuzuha.Edge.incoming(j1),
                    yuzuha.Edge.outgoing(j_half),
                    yuzuha.Edge.outgoing(j_half),
                ]
            )
            contraction = yuzuha.Contraction([2], [0])

            from yuzuha.cache import get_xsymbol_cache

            cache = get_xsymbol_cache()

            assert cache.stats()["size"] == 0
            yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)
            assert cache.stats()["size"] == 1


def _xsymbol_inputs():
    j_half, j1 = yuzuha.Spin(1), yuzuha.Spin(2)
    spec_a = yuzuha.CGSpec.from_edges(
        [
            yuzuha.Edge.incoming(j_half),
            yuzuha.Edge.incoming(j_half),
            yuzuha.Edge.outgoing(j1),
        ]
    )
    spec_b = yuzuha.CGSpec.from_edges(
        [
            yuzuha.Edge.incoming(j1),
            yuzuha.Edge.outgoing(j_half),
            yuzuha.Edge.outgoing(j_half),
        ]
    )
    return spec_a, spec_b, yuzuha.Contraction([2], [0])


def _rsymbol_inputs():
    spec = yuzuha.CGSpec.from_edges([yuzuha.Edge.incoming(yuzuha.Spin(1))] * 4)
    return spec, [1, 0, 2, 3]


class TestUncachedCompute:
    """compute_* never touches the symbol caches."""

    def test_compute_writes_no_symbol_entries(self):
        from yuzuha.cache import get_rsymbol_cache, get_xsymbol_cache

        with yuzuha.TestCacheContext():
            yuzuha.compute_xsymbol(*_xsymbol_inputs())
            yuzuha.compute_rsymbol(*_rsymbol_inputs())
            assert get_xsymbol_cache().size() == 0
            assert get_rsymbol_cache().size() == 0

    def test_compute_ignores_cached_entries(self):
        from yuzuha.cache import get_xsymbol_cache

        with yuzuha.TestCacheContext():
            spec_a, spec_b, contraction = _xsymbol_inputs()
            x, spec_c = yuzuha.compute_xsymbol(spec_a, spec_b, contraction)
            sentinel = np.full_like(x, 42.0)
            get_xsymbol_cache().store(spec_a, spec_b, contraction, sentinel, spec_c)

            again, _ = yuzuha.compute_xsymbol(spec_a, spec_b, contraction)
            assert np.array_equal(again, x)


class TestContextIsolatesAllCaches:
    """TestCacheContext redirects the Rust-managed canonical basis cache too."""

    def test_cgbasis_lives_in_the_temporary_directory(self):
        from yuzuha.cache import get_cgbasis_cache

        with yuzuha.TestCacheContext() as ctx:
            assert ctx.temp_dir is not None
            yuzuha.fetch_xsymbol(*_xsymbol_inputs())
            assert get_cgbasis_cache().db_path == ctx.temp_dir / "cgbasis.db"
            assert get_cgbasis_cache().size() > 0
            assert {p.name for p in ctx.temp_dir.iterdir()} >= {
                "cgbasis.db",
                "xsymbol.db",
            }

        with yuzuha.TestCacheContext():
            assert get_cgbasis_cache().size() == 0

    def test_clear_symbol_caches_keeps_the_bases(self):
        from yuzuha.cache import get_cgbasis_cache, get_xsymbol_cache

        with yuzuha.TestCacheContext():
            yuzuha.fetch_xsymbol(*_xsymbol_inputs())
            bases = get_cgbasis_cache().size()

            yuzuha.clear_symbol_caches()
            assert get_xsymbol_cache().size() == 0
            assert get_cgbasis_cache().size() == bases

            yuzuha.clear_all_caches()
            assert get_cgbasis_cache().size() == 0


class TestOnDiskCompatibility:
    """The Rust caches read and write the layout of the former Python caches."""

    @staticmethod
    def _pack_spec(spec):
        spins, dirs = spec.get_spins(), spec.get_directions()
        return struct.pack(f"{len(spins)}i", *spins), struct.pack(f"{len(dirs)}b", *dirs)

    @staticmethod
    def _npy(array):
        buf = io.BytesIO()
        np.save(buf, array, allow_pickle=False)
        return buf.getvalue()

    def test_reads_an_xsymbol_entry_written_by_sqlite3(self):
        with yuzuha.TestCacheContext() as ctx:
            assert ctx.temp_dir is not None
            spec_a, spec_b, contraction = _xsymbol_inputs()
            x, spec_c = yuzuha.compute_xsymbol(spec_a, spec_b, contraction)
            sentinel = np.full_like(x, 42.0)

            conn = sqlite3.connect(ctx.temp_dir / "xsymbol.db")
            conn.execute(XSYMBOL_SCHEMA)
            conn.execute(
                "INSERT INTO xsymbol_cache VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    *self._pack_spec(spec_a),
                    *self._pack_spec(spec_b),
                    struct.pack("1I", *contraction.axes_a),
                    struct.pack("1I", *contraction.axes_b),
                    self._npy(sentinel),
                    *self._pack_spec(spec_c),
                ),
            )
            conn.commit()
            conn.close()

            cached, cached_spec_c = yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)
            assert np.array_equal(cached, sentinel)
            assert cached_spec_c == spec_c

    def test_reads_an_rsymbol_entry_written_by_sqlite3(self):
        with yuzuha.TestCacheContext() as ctx:
            assert ctx.temp_dir is not None
            spec, permutation = _rsymbol_inputs()
            r, spec_permuted = yuzuha.compute_rsymbol(spec, permutation)
            sentinel = np.full_like(r, 42.0)

            conn = sqlite3.connect(ctx.temp_dir / "rsymbol.db")
            conn.execute(RSYMBOL_SCHEMA)
            conn.execute(
                "INSERT INTO rsymbol_cache VALUES (?, ?, ?, ?, ?, ?)",
                (
                    *self._pack_spec(spec),
                    struct.pack(f"{len(permutation)}I", *permutation),
                    self._npy(sentinel),
                    *self._pack_spec(spec_permuted),
                ),
            )
            conn.commit()
            conn.close()

            cached, cached_spec = yuzuha.fetch_rsymbol(spec, permutation)
            assert np.array_equal(cached, sentinel)
            assert cached_spec == spec_permuted

    def test_entries_written_by_rust_decode_with_struct_and_numpy(self):
        with yuzuha.TestCacheContext() as ctx:
            assert ctx.temp_dir is not None
            spec_a, spec_b, contraction = _xsymbol_inputs()
            x, spec_c = yuzuha.fetch_xsymbol(spec_a, spec_b, contraction)

            conn = sqlite3.connect(ctx.temp_dir / "xsymbol.db")
            row = conn.execute(
                "SELECT spec_a_spins, spec_a_dirs, contraction_axes_a, x_data, spec_c_dirs "
                "FROM xsymbol_cache"
            ).fetchone()
            conn.close()

            a_spins, a_dirs, axes_a, x_data, c_dirs = row
            assert (a_spins, a_dirs) == self._pack_spec(spec_a)
            assert axes_a == struct.pack("1I", 2)
            assert c_dirs == self._pack_spec(spec_c)[1]
            assert np.array_equal(np.load(io.BytesIO(x_data), allow_pickle=False), x)


XSYMBOL_SCHEMA = """
    CREATE TABLE IF NOT EXISTS xsymbol_cache (
        spec_a_spins BLOB NOT NULL,
        spec_a_dirs BLOB NOT NULL,
        spec_b_spins BLOB NOT NULL,
        spec_b_dirs BLOB NOT NULL,
        contraction_axes_a BLOB NOT NULL,
        contraction_axes_b BLOB NOT NULL,
        x_data BLOB NOT NULL,
        spec_c_spins BLOB NOT NULL,
        spec_c_dirs BLOB NOT NULL,
        PRIMARY KEY (spec_a_spins, spec_a_dirs, spec_b_spins, spec_b_dirs,
                     contraction_axes_a, contraction_axes_b)
    )
"""

RSYMBOL_SCHEMA = """
    CREATE TABLE IF NOT EXISTS rsymbol_cache (
        spec_spins BLOB NOT NULL,
        spec_dirs BLOB NOT NULL,
        permutation BLOB NOT NULL,
        r_data BLOB NOT NULL,
        spec_permuted_spins BLOB NOT NULL,
        spec_permuted_dirs BLOB NOT NULL,
        PRIMARY KEY (spec_spins, spec_dirs, permutation)
    )
"""
