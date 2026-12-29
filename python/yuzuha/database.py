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
Database utilities for CG basis caching.

This module provides functions to pre-build and cache commonly used
CG bases to improve runtime performance. The sweep itself runs in Rust;
this module reports its progress through the ``logging`` module.
"""

import logging
from collections.abc import Sequence

from .yuzuha import Spin, _startup_database

__all__ = [
    "DEFAULT_GENERAL_SPINS",
    "DEFAULT_SPECIAL_SPINS",
    "startup_database",
]

# Spin(n) represents j = n/2, so Spin(1) is j=1/2 and Spin(6) is j=3.
DEFAULT_SPECIAL_SPINS = (1, 2)
DEFAULT_GENERAL_SPINS = (1, 2, 3, 4, 5, 6)

_ORDINALS = {3: "3rd", 4: "4th"}


def _describe(spins) -> str:
    """Format spins as ``j1=0.5, j2=1.0, ...``."""
    return ", ".join(f"j{k}={j.twice() / 2}" for k, j in enumerate(spins, 1))


def startup_database(
    logger: logging.Logger | None = None,
    log_level: int = logging.INFO,
    special_spins: Sequence[int] | None = None,
    general_spins: Sequence[int] | None = None,
) -> None:
    """
    Pre-compute and cache CG bases for commonly used spin configurations.

    This function computes and caches:
    1. 3rd order bases: one spin is 1/2 or 1, other two spins up to spin-3
    2. 4th order bases: two spins are 1/2, other two spins up to spin-3

    The database is automatically populated when bases are computed for the
    first time. Subsequent calls will use the cached values.

    Parameters
    ----------
    logger : logging.Logger, optional
        Logger instance to use. If None, creates a default stream logger.
    log_level : int, optional
        Logging level to use for the default logger. Default is logging.INFO.
    special_spins : sequence of int, optional
        Doubled spin values for the distinguished edge of the 3rd order
        configurations. Defaults to ``(1, 2)``, i.e. j=1/2 and j=1.
    general_spins : sequence of int, optional
        Doubled spin values for the remaining edges. Defaults to
        ``(1, 2, 3, 4, 5, 6)``, i.e. j=1/2 through j=3.

    Examples
    --------
    >>> import yuzuha
    >>> yuzuha.startup_database()

    >>> # With custom logger
    >>> import logging
    >>> logger = logging.getLogger('my_app')
    >>> yuzuha.startup_database(logger=logger)

    >>> # Narrow the sweep to j=1/2 and j=1 only
    >>> yuzuha.startup_database(special_spins=[1], general_spins=[1, 2])
    """
    # Setup logger
    if logger is None:
        logger = logging.getLogger("yuzuha.database")
        logger.setLevel(log_level)

        # Check if handlers already exist to avoid duplicates
        if not logger.handlers:
            handler = logging.StreamHandler()
            handler.setLevel(log_level)
            formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
            handler.setFormatter(formatter)
            logger.addHandler(handler)

    logger.info("Starting CG basis database pre-computation")

    # Resolve the spin ranges
    if special_spins is None:
        special_spins = DEFAULT_SPECIAL_SPINS
    if general_spins is None:
        general_spins = DEFAULT_GENERAL_SPINS
    special_range = ", ".join(str(Spin(n)) for n in special_spins)
    general_range = ", ".join(str(Spin(n)) for n in general_spins)

    def on_event(event):
        kind = event[0]
        if kind == "phase":
            _, order, total = event
            if order == 3:
                logger.info("Computing 3rd order bases...")
                logger.info(
                    f"  Configuration: one spin ∈ {{{special_range}}}, "
                    f"two spins ∈ {{{general_range}}}"
                )
            else:
                logger.info("\nComputing 4th order bases...")
                logger.info(f"  Configuration: two spins = 1/2, two spins ∈ {{{general_range}}}")
            logger.info(f"  Total {_ORDINALS[order]} order configurations: {total}")
        elif kind == "progress":
            _, _order, idx, total, spins, shape = event
            if idx % 10 == 0 or idx == total:
                logger.info(
                    f"  Progress: {idx}/{total} ({_describe(spins)}) - shape: {tuple(shape)}"
                )
        elif kind == "skipped":
            # No valid fusion-tree coupling exists (e.g. incompatible spin
            # values or an odd number of half-integer spins). Expected.
            _, _order, spins, message = event
            logger.debug(f"  Skipped invalid configuration ({_describe(spins)}): {message}")
        elif kind == "failed":
            _, _order, spins, message = event
            logger.error(f"  Failed for configuration ({_describe(spins)}): {message}")
        elif kind == "done":
            _, attempted, succeeded, failed = event
            logger.info("\n" + "=" * 70)
            logger.info("CG basis database pre-computation complete!")
            logger.info(f"  Total configurations attempted: {attempted}")
            logger.info(f"  Successfully computed: {succeeded}")
            logger.info(f"  Failed: {failed}")
            logger.info("=" * 70)

    _startup_database(list(special_spins), list(general_spins), on_event)
