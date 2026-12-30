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
Tests demonstrating cache isolation features.

These tests show how to use the isolated_cache fixture to ensure tests
run against a temporary cache directory in place of the default .yuzuha/
location.
"""

import os

import numpy as np
import yuzuha
from yuzuha.cache import get_rsymbol_cache


def test_cache_path_is_isolated(isolated_cache):
    """Verify that tests use an isolated cache path."""
    cache_path = os.environ.get("YUZUHA_CACHE_PATH")

    # Cache path should be set to a temporary location
    assert cache_path is not None
    assert "yuzuha_test_cache" in cache_path
    assert ".yuzuha" not in cache_path

    # The isolated_cache fixture returns the directory, and YUZUHA_CACHE_PATH
    # should point to the same directory (all caches append their filenames)
    assert str(isolated_cache) == cache_path


def test_cache_is_shared_across_calls(isolated_cache):
    """Verify that cache is persistent within the same test session."""
    # First computation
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
    with yuzuha.TestCacheContext():
        cache = get_rsymbol_cache()
        assert cache.size() == 0

        r_array_1, _ = yuzuha.fetch_rsymbol(spec, permutation)
        assert cache.size() == 1

        # Second call with same parameters hits the R-symbol cache
        r_array_2, _ = yuzuha.fetch_rsymbol(spec, permutation)
        r_fresh, _ = yuzuha.compute_rsymbol(spec, permutation)

        assert np.array_equal(r_array_1, r_array_2)
        assert np.array_equal(r_array_2, r_fresh)


def test_different_computations_work(isolated_cache):
    """Verify that different spin configurations work correctly."""
    # Test with different spin values
    j1 = yuzuha.Spin(2)
    spec = yuzuha.CGSpec.from_edges(
        [
            yuzuha.Edge.incoming(j1),
            yuzuha.Edge.incoming(j1),
            yuzuha.Edge.incoming(j1),
        ]
    )

    permutation = [0, 1, 2]
    r_array, _ = yuzuha.compute_rsymbol(spec, permutation)

    assert r_array.shape == (1, 1)
    assert np.allclose(r_array, np.eye(1))
