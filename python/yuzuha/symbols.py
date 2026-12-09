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
X-symbol and R-symbol computation.

``compute_xsymbol`` and ``compute_rsymbol`` compute afresh on every call;
``fetch_xsymbol`` and ``fetch_rsymbol`` return the same values through the
persistent X-symbol and R-symbol caches. All four are implemented in Rust.
"""

from .yuzuha import compute_rsymbol, compute_xsymbol, fetch_rsymbol, fetch_xsymbol

__all__ = ["compute_xsymbol", "compute_rsymbol", "fetch_xsymbol", "fetch_rsymbol"]
