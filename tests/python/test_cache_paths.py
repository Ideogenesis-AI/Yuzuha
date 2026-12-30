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
Cache location and lifecycle management.

``get_cache_dir`` consults four sources in priority order: the thread-local
override installed by ``TestCacheContext``, the process-wide override set by
``set_cache_path``, the ``YUZUHA_CACHE_PATH`` environment variable, and finally
``.yuzuha/`` in the working directory. The global caches must notice when that
answer changes and reconnect.

The session-wide ``isolated_cache`` fixture in ``conftest.py`` sets
``YUZUHA_CACHE_PATH``, so tests that need a different priority level clear it
explicitly with ``monkeypatch``.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import yuzuha
from yuzuha import CGSpec, Contraction, Edge, Spin
from yuzuha.cache import (
    CgBasisCache,
    RSymbolCache,
    TestCacheContext as cache_context,  # Aliased: pytest collects Test* as a test class.
    XSymbolCache,
    clear_all_caches,
    get_cache_dir,
    get_cache_stats,
    get_cgbasis_cache,
    get_rsymbol_cache,
    get_xsymbol_cache,
    print_cache_stats,
    reset_caches,
    set_cache_path,
)


@pytest.fixture
def no_env_cache_path(monkeypatch):
    """Remove the session fixture's YUZUHA_CACHE_PATH for one test."""
    monkeypatch.delenv("YUZUHA_CACHE_PATH", raising=False)
    yield
    reset_caches()


def _spec(*doubled):
    edges = [Edge.incoming(Spin(d)) for d in doubled[:-1]]
    edges.append(Edge.outgoing(Spin(doubled[-1])))
    return CGSpec.from_edges(edges)


class TestGetCacheDir:
    def test_environment_variable(self, monkeypatch, tmp_path):
        monkeypatch.setenv("YUZUHA_CACHE_PATH", str(tmp_path))
        assert get_cache_dir() == tmp_path

    def test_default_is_dot_yuzuha(self, no_env_cache_path):
        # With no override of any kind, the cache is relative to the cwd.
        assert get_cache_dir() == Path(".yuzuha")

    def test_thread_local_override_wins(self, monkeypatch, tmp_path):
        monkeypatch.setenv("YUZUHA_CACHE_PATH", str(tmp_path))
        with cache_context() as ctx:
            assert get_cache_dir() == ctx.temp_dir
            assert get_cache_dir() != tmp_path
        # Leaving the context restores the environment variable's answer.
        assert get_cache_dir() == tmp_path


class TestSetCachePath:
    @pytest.fixture(autouse=True)
    def clear_override(self):
        """The override is process-wide, so no test may leave it behind."""
        yield
        set_cache_path(None)

    def test_sets_and_clears_the_override(self, no_env_cache_path, tmp_path):
        set_cache_path(str(tmp_path))
        assert get_cache_dir() == tmp_path

        set_cache_path(None)
        assert get_cache_dir() == Path(".yuzuha")

    def test_accepts_path_objects(self, tmp_path):
        set_cache_path(tmp_path)
        assert get_cache_dir() == tmp_path

    def test_clearing_an_unset_path_is_a_no_op(self, no_env_cache_path):
        set_cache_path(None)
        set_cache_path(None)
        assert get_cache_dir() == Path(".yuzuha")

    def test_outranks_the_environment_variable(self, monkeypatch, tmp_path):
        monkeypatch.setenv("YUZUHA_CACHE_PATH", str(tmp_path / "env"))
        set_cache_path(tmp_path / "override")
        assert get_cache_dir() == tmp_path / "override"

    def test_clearing_leaves_the_environment_variable_alone(self, monkeypatch, tmp_path):
        monkeypatch.setenv("YUZUHA_CACHE_PATH", str(tmp_path))
        set_cache_path(tmp_path / "override")
        set_cache_path(None)
        assert get_cache_dir() == tmp_path

    def test_thread_local_context_takes_precedence(self, monkeypatch, tmp_path):
        # Documented behavior: inside a TestCacheContext, set_cache_path has
        # no visible effect because the thread-local path outranks it.
        with cache_context() as ctx:
            set_cache_path(str(tmp_path))
            assert get_cache_dir() == ctx.temp_dir
        assert get_cache_dir() == tmp_path


class TestSingletonsFollowThePath:
    def test_caches_reconnect_when_the_directory_changes(self, monkeypatch, tmp_path):
        first = tmp_path / "first"
        second = tmp_path / "second"

        monkeypatch.setenv("YUZUHA_CACHE_PATH", str(first))
        x_cache, r_cache = get_xsymbol_cache(), get_rsymbol_cache()
        assert x_cache.db_path == first / "xsymbol.db"
        assert r_cache.db_path == first / "rsymbol.db"
        yuzuha.fetch_xsymbol(_spec(1, 1, 2), _spec(2, 1, 1), Contraction([2], [0]))
        assert x_cache.size() == 1

        # The same objects follow the new directory, which holds no entries.
        monkeypatch.setenv("YUZUHA_CACHE_PATH", str(second))
        assert get_xsymbol_cache() is x_cache
        assert x_cache.db_path == second / "xsymbol.db"
        assert r_cache.db_path == second / "rsymbol.db"
        assert x_cache.size() == 0

        reset_caches()

    def test_repeated_calls_reuse_one_instance(self):
        assert get_xsymbol_cache() is get_xsymbol_cache()
        assert get_rsymbol_cache() is get_rsymbol_cache()

    def test_reset_is_idempotent(self):
        reset_caches()
        reset_caches()
        # The next access must rebuild a usable cache.
        assert get_xsymbol_cache().size() >= 0


class TestClearAllCaches:
    def test_empties_all_three_databases(self):
        with cache_context():
            spec_a, spec_b = _spec(1, 1, 2), _spec(2, 1, 1)
            yuzuha.fetch_xsymbol(spec_a, spec_b, Contraction([2], [0]))

            four = _spec(1, 1, 1, 1)
            yuzuha.fetch_rsymbol(four, [1, 0, 2, 3])

            caches = (get_cgbasis_cache(), get_xsymbol_cache(), get_rsymbol_cache())
            assert all(cache.size() > 0 for cache in caches)

            clear_all_caches()

            assert all(cache.size() == 0 for cache in caches)


class TestStatsReporting:
    def test_stats_cover_all_caches(self):
        with cache_context():
            stats = get_cache_stats()
            assert set(stats) == {"cgbasis", "xsymbol", "rsymbol"}
            for entry in stats.values():
                assert entry["size"] >= 0
                assert entry["db_size_bytes"] >= 0
                assert "db_path" in entry

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason="Windows refuses to unlink a file with an open handle, and the "
        "cache recreates a missing file before measuring it",
    )
    def test_db_size_is_zero_when_the_file_is_gone(self):
        # The open connection keeps working on the unlinked inode, so stats
        # must report a zero size in this scenario.
        with cache_context():
            for cache in (
                get_cgbasis_cache(),
                get_xsymbol_cache(),
                get_rsymbol_cache(),
            ):
                assert cache.size() == 0
                cache.db_path.unlink()
                assert cache.stats()["db_size_bytes"] == 0
        reset_caches()

    def test_print_cache_stats_prints_the_rust_summary(self, capsys):
        # Unit scaling and layout are covered by the Rust tests of the
        # summary; Python must print exactly that text.
        with cache_context():
            print_cache_stats()
            expected = yuzuha.yuzuha.format_cache_stats()
        assert capsys.readouterr().out == expected + "\n"

    def test_print_cache_stats_formats_all_sections(self, capsys):
        with cache_context():
            print_cache_stats()
        out = capsys.readouterr().out
        assert "CG basis cache:" in out
        assert "X-symbol cache:" in out
        assert "R-symbol cache:" in out
        assert "Entries:" in out
        assert "Database:" in out
        assert "Size:" in out


class TestCacheRoundTrip:
    def test_store_then_query_returns_the_same_arrays(self):
        with cache_context():
            cache = get_xsymbol_cache()
            spec_a, spec_b = _spec(1, 1, 2), _spec(2, 1, 1)
            contraction = Contraction([2], [0])

            assert cache.query(spec_a, spec_b, contraction) is None

            x_data, spec_c = yuzuha.compute_xsymbol(spec_a, spec_b, contraction)
            cache.store(spec_a, spec_b, contraction, x_data, spec_c)
            hit = cache.query(spec_a, spec_b, contraction)
            assert hit is not None
            cached_data, cached_spec = hit
            assert np.array_equal(cached_data, x_data)
            assert cached_spec == spec_c

    def test_rsymbol_store_then_query(self):
        with cache_context():
            cache = get_rsymbol_cache()
            four = _spec(1, 1, 1, 1)
            permutation = [1, 0, 2, 3]

            assert cache.query(four, permutation) is None

            r_data, spec_perm = yuzuha.compute_rsymbol(four, permutation)
            cache.store(four, permutation, r_data, spec_perm)
            hit = cache.query(four, permutation)
            assert hit is not None
            cached_data, cached_spec = hit
            assert np.array_equal(cached_data, r_data)
            assert cached_spec == spec_perm

    def test_cgbasis_store_then_query(self):
        with cache_context():
            cache = get_cgbasis_cache()
            spins = [Spin(2), Spin(2), Spin(2)]
            assert cache.query(spins) is None

            data = np.arange(6.0).reshape(2, 3)
            cache.store(spins, data)
            assert np.array_equal(cache.query(spins), data)

    def test_cache_at_an_explicit_path(self, tmp_path):
        for cache_cls, filename in (
            (XSymbolCache, "custom_x.db"),
            (RSymbolCache, "custom_r.db"),
            (CgBasisCache, "custom_cg.db"),
        ):
            path = tmp_path / filename
            cache = cache_cls(path)
            assert cache.db_path == path
            assert cache.size() == 0
            assert path.exists()
            cache.close()

    def test_closing_twice_is_safe(self):
        with cache_context():
            cache = get_xsymbol_cache()
            cache.close()
            cache.close()
            # A closed cache reopens on next use.
            assert cache.size() >= 0
