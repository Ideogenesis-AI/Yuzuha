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
Translation of Rust errors into Python exceptions.

Every ``YuzuhaError`` variant the Rust core can produce is mapped to a Python
exception by ``impl From<YuzuhaError> for PyErr`` in ``src/bindings.rs``. These
tests pin that mapping: invalid input becomes ``ValueError``, out-of-range axes
become ``IndexError``, and failures of the surrounding machinery become
``RuntimeError``.

Two variants are deliberately absent. ``InvalidMagneticNumber`` can only come from
``MagneticNumber::new``, and ``TriangleViolation`` is never constructed at all;
neither type is part of the Python surface, so no call can reach those arms.
"""

import sqlite3

import pytest
import yuzuha
from yuzuha import CGSpec, Contraction, Direction, Edge, Spin, canonical_basis


def _spec(*doubled, last_outgoing=True):
    """Build a CGSpec from doubled spin values, last edge outgoing."""
    edges = [Edge.incoming(Spin(d)) for d in doubled[:-1]]
    tail = Spin(doubled[-1])
    edges.append(Edge.outgoing(tail) if last_outgoing else Edge.incoming(tail))
    return CGSpec.from_edges(edges)


class TestInvalidInput:
    """Bad arguments surface as ValueError."""

    def test_negative_spin(self):
        with pytest.raises(ValueError, match="Invalid spin value"):
            Spin(-1)

    def test_direction_from_bad_sign(self):
        # InvalidCGTSpec carries the explanatory message through unchanged.
        for sign in (0, 2, -5):
            with pytest.raises(ValueError, match="Invalid direction sign"):
                Direction.from_sign(sign)

    def test_direction_from_valid_sign(self):
        assert Direction.from_sign(1) == Direction.incoming()
        assert Direction.from_sign(-1) == Direction.outgoing()

    def test_spins_that_cannot_couple_to_zero(self):
        # An odd number of half-integer spins has no valid fusion tree.
        with pytest.raises(ValueError, match="Invalid CGSpec"):
            _spec(1, 2, 2)

    def test_canonical_basis_needs_two_edges(self):
        single = CGSpec.from_edges([Edge.incoming(Spin(0))])
        with pytest.raises(ValueError, match="Cannot build canonical basis"):
            canonical_basis(single)

    def test_contraction_mismatched_lengths(self):
        with pytest.raises(ValueError, match="same length"):
            Contraction([0, 1], [0])

    def test_contraction_spin_mismatch(self):
        spec_a = _spec(1, 1, 2)
        spec_b = _spec(2, 1, 1)
        bad = Contraction([0], [0])
        with pytest.raises(ValueError, match="Incompatible edge spins"):
            yuzuha.compute_xsymbol(spec_a, spec_b, bad)
        with pytest.raises(ValueError, match="Incompatible edge spins"):
            yuzuha.fetch_xsymbol(spec_a, spec_b, bad)

    def test_contraction_same_direction(self):
        spec_a = _spec(1, 1, 2)
        spec_b = _spec(2, 1, 1)
        # Edge 0 of spec_a and edge 1 of spec_b are both incoming j=1/2.
        bad = Contraction([0], [1])
        with pytest.raises(ValueError, match="same direction"):
            yuzuha.compute_xsymbol(spec_a, spec_b, bad)
        with pytest.raises(ValueError, match="same direction"):
            yuzuha.fetch_xsymbol(spec_a, spec_b, bad)

    def test_contraction_duplicate_axes(self):
        spec_a = _spec(1, 1, 2)
        spec_b = _spec(2, 1, 1)
        for bad in (Contraction([2, 2], [0, 0]), Contraction([0, 1], [2, 2])):
            with pytest.raises(ValueError, match="Duplicate axis"):
                yuzuha.compute_xsymbol(spec_a, spec_b, bad)
            with pytest.raises(ValueError, match="Duplicate axis"):
                yuzuha.fetch_xsymbol(spec_a, spec_b, bad)


class TestInvalidAxes:
    """Out-of-range axes raise IndexError; invalid permutations raise ValueError."""

    def test_inverted_axis_out_of_bounds(self):
        s = _spec(1, 1, 2)
        with pytest.raises(IndexError, match="out of bounds"):
            s.with_inverted_axes([3])

    def test_contraction_axis_out_of_bounds(self):
        s = _spec(1, 1, 2)
        bad = Contraction([9], [0])
        with pytest.raises(IndexError, match="out of bounds"):
            yuzuha.compute_xsymbol(s, s, bad)
        with pytest.raises(IndexError, match="out of bounds"):
            yuzuha.fetch_xsymbol(s, s, bad)

    def test_permutation_is_validated(self):
        s = _spec(1, 1, 1, 1)
        # Wrong length and repeated axes raise ValueError.
        for bad in ([0, 1, 2], [0, 0, 1, 2]):
            with pytest.raises(ValueError, match="Permutation"):
                yuzuha.compute_rsymbol(s, bad)
        # Out-of-range axes raise IndexError.
        with pytest.raises(IndexError, match="out of bounds"):
            yuzuha.compute_rsymbol(s, [0, 1, 2, 9])
        with pytest.raises(IndexError, match="out of bounds"):
            yuzuha.fetch_rsymbol(s, [0, 1, 2, 9])


class TestCacheErrors:
    """Cache failures become RuntimeError when a cache is used directly."""

    def test_unwritable_cache_directory(self, monkeypatch, tmp_path):
        # A regular file cannot hold the cache directory, so the Rust side
        # fails in create_dir_all and raises CacheError.
        blocker = tmp_path / "not-a-directory"
        blocker.write_text("")
        monkeypatch.setenv("YUZUHA_CACHE_PATH", str(blocker / "cache"))

        with pytest.raises(RuntimeError, match="Cache error"):
            yuzuha.cache.get_cgbasis_cache().size()

    def test_cache_recovers_after_failure(self, monkeypatch, tmp_path):
        # The failed connection above must not be memoized: pointing the cache
        # somewhere writable has to work again in the same process.
        monkeypatch.setenv("YUZUHA_CACHE_PATH", str(tmp_path / "good"))
        basis = canonical_basis(_spec(1, 1, 2))
        assert basis.shape[-1] >= 1
        assert yuzuha.cache.get_cgbasis_cache().size() == 1


class TestStringRepresentations:
    """__repr__ and __str__ on the binding types."""

    def test_spin(self):
        assert str(Spin(1)) == "1/2"
        assert str(Spin(2)) == "1"
        assert repr(Spin(3)) == "Spin(3/2)"

    def test_direction(self):
        assert str(Direction.incoming()) == "Direction.incoming"
        assert str(Direction.outgoing()) == "Direction.outgoing"
        assert repr(Direction.incoming()) == "Direction.incoming"
        assert repr(Direction.outgoing()) == "Direction.outgoing"

    def test_edge(self):
        text = repr(Edge.incoming(Spin(2)))
        assert "Edge" in text
        assert "1" in text

    def test_cgspec(self):
        text = repr(_spec(1, 1, 2))
        assert "num_external=3" in text

    def test_contraction(self):
        assert "Contraction" in repr(Contraction([2], [0]))


class TestCacheFallback:
    """A broken cache never changes whether or what a computation returns."""

    def test_unwritable_cache_directory(self, monkeypatch, tmp_path):
        blocker = tmp_path / "not-a-directory"
        blocker.write_text("")
        monkeypatch.setenv("YUZUHA_CACHE_PATH", str(blocker / "cache"))

        a, b, c = _spec(1, 1, 2), _spec(2, 1, 1), Contraction([2], [0])
        basis = canonical_basis(_spec(1, 1, 2))
        x, spec_c = yuzuha.fetch_xsymbol(a, b, c)
        r, _ = yuzuha.fetch_rsymbol(_spec(1, 1, 1, 1), [1, 0, 2, 3])

        monkeypatch.delenv("YUZUHA_CACHE_PATH")
        with yuzuha.TestCacheContext():
            assert (canonical_basis(_spec(1, 1, 2)) == basis).all()
            expected, expected_spec = yuzuha.compute_xsymbol(a, b, c)
            assert (x == expected).all()
            assert spec_c == expected_spec
            assert (yuzuha.compute_rsymbol(_spec(1, 1, 1, 1), [1, 0, 2, 3])[0] == r).all()

    @pytest.mark.parametrize("db_name", ["cgbasis.db", "xsymbol.db", "rsymbol.db"])
    def test_corrupted_database_file(self, db_name):
        with yuzuha.TestCacheContext() as ctx:
            (ctx.temp_dir / db_name).write_bytes(b"this is not an SQLite database" * 64)
            yuzuha.reset_caches()

            a, b, c = _spec(1, 1, 2), _spec(2, 1, 1), Contraction([2], [0])
            x, _ = yuzuha.fetch_xsymbol(a, b, c)
            assert (x == yuzuha.compute_xsymbol(a, b, c)[0]).all()

            s4 = _spec(1, 1, 1, 1)
            r, _ = yuzuha.fetch_rsymbol(s4, [1, 0, 2, 3])
            assert (r == yuzuha.compute_rsymbol(s4, [1, 0, 2, 3])[0]).all()

    def test_corrupted_entry_is_recomputed(self):
        with yuzuha.TestCacheContext() as ctx:
            assert ctx.temp_dir is not None
            a, b, c = _spec(1, 1, 2), _spec(2, 1, 1), Contraction([2], [0])
            x, _ = yuzuha.fetch_xsymbol(a, b, c)

            conn = sqlite3.connect(ctx.temp_dir / "xsymbol.db")
            conn.execute("UPDATE xsymbol_cache SET x_data = x'00'")
            conn.commit()
            conn.close()

            with pytest.raises(RuntimeError, match="Cache error"):
                yuzuha.cache.get_xsymbol_cache().query(a, b, c)
            again, _ = yuzuha.fetch_xsymbol(a, b, c)
            assert (again == x).all()
            # The recomputed value replaces the corrupted entry.
            assert yuzuha.cache.get_xsymbol_cache().query(a, b, c) is not None
