// Copyright (C) 2026 Changkai Zhang.
//
// This file is part of Yuzuha library.
//
// Yuzuha is free software: you can redistribute it and/or modify it
// under the terms of the GNU General Public License as published
// by the Free Software Foundation, either version 3 of the License,
// or (at your option) any later version.
//
// Yuzuha is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Yuzuha. If not, see <https://www.gnu.org/licenses/>.

//! Pre-computation of commonly used canonical bases
//!
//! [`startup_database`] fills the canonical basis cache for the spin
//! configurations a tensor network calculation is most likely to need, so the
//! cost is paid once up front instead of as cache misses mid-run.

use crate::builders::build_canonical_basis_data;
use crate::core::{CGSpec, Direction, Edge, Spin};
use crate::error::{Result, YuzuhaError};
use std::collections::BTreeSet;

/// Doubled spins of the distinguished 3rd-order edge by default: j=1/2 and j=1.
pub const DEFAULT_SPECIAL_SPINS: [i32; 2] = [1, 2];

/// Doubled spins of the remaining edges by default: j=1/2 through j=3.
pub const DEFAULT_GENERAL_SPINS: [i32; 6] = [1, 2, 3, 4, 5, 6];

/// Spin grids swept by [`startup_database`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartupConfig {
    /// Spins of the distinguished edge of the 3rd-order configurations
    pub special_spins: Vec<Spin>,
    /// Spins of all other edges
    pub general_spins: Vec<Spin>,
}

impl StartupConfig {
    /// Build a configuration from doubled spin values (`1` is j=1/2).
    ///
    /// # Errors
    /// [`YuzuhaError::InvalidSpin`] if any value is negative.
    pub fn from_doubled(special: &[i32], general: &[i32]) -> Result<Self> {
        let spins = |values: &[i32]| values.iter().map(|&v| Spin::new(v)).collect::<Result<_>>();
        Ok(StartupConfig {
            special_spins: spins(special)?,
            general_spins: spins(general)?,
        })
    }
}

impl Default for StartupConfig {
    fn default() -> Self {
        StartupConfig::from_doubled(&DEFAULT_SPECIAL_SPINS, &DEFAULT_GENERAL_SPINS)
            .expect("default spins are non-negative")
    }
}

/// Counts reported when the sweep finishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StartupReport {
    /// Configurations attempted, excluding those that cannot couple to j=0
    pub attempted: usize,
    /// Configurations whose basis was built or found in the cache
    pub succeeded: usize,
    /// Configurations that failed unexpectedly
    pub failed: usize,
}

/// Progress of [`startup_database`], delivered to its callback.
///
/// `order` is the number of edges (3 or 4) and `index` is 1-based within the
/// configurations of that order.
#[derive(Debug, Clone, PartialEq)]
pub enum StartupEvent {
    /// A sweep over `total` configurations of the given order begins.
    Phase {
        /// Number of external edges in this sweep (3 or 4).
        order: usize,
        /// Total number of configurations to visit in this phase.
        total: usize,
    },
    /// A basis of the given shape is available for `spins`.
    Progress {
        /// Number of external edges (3 or 4).
        order: usize,
        /// 1-based position within the configurations of this order.
        index: usize,
        /// Total number of configurations in this phase.
        total: usize,
        /// External spin configuration.
        spins: Vec<Spin>,
        /// Shape of the resulting canonical basis tensor.
        shape: Vec<usize>,
    },
    /// `spins` cannot couple to j=0 and was skipped; this is not a failure.
    Skipped {
        /// Number of external edges (3 or 4).
        order: usize,
        /// External spin configuration that could not couple to j=0.
        spins: Vec<Spin>,
        /// Validation error explaining why the configuration was skipped.
        error: YuzuhaError,
    },
    /// Building the basis for `spins` failed unexpectedly.
    Failed {
        /// Number of external edges (3 or 4).
        order: usize,
        /// External spin configuration whose basis failed to build.
        spins: Vec<Spin>,
        /// Error returned while constructing the basis.
        error: YuzuhaError,
    },
    /// The sweep is complete.
    Done(StartupReport),
}

/// Pre-compute and cache canonical bases for commonly used configurations.
///
/// Two sweeps are run:
/// 1. 3rd-order bases: one edge from `special_spins`, the other two from
///    `general_spins`, with the special edge in each of the three positions.
/// 2. 4th-order bases: two edges fixed at j=1/2 in each of the six position
///    pairs, the other two from `general_spins`.
///
/// Configurations are visited in a deterministic order and edges are oriented
/// as `n-1` incoming and one outgoing. Bases already in the cache are not
/// recomputed, so repeated calls are cheap. Configurations with no valid
/// coupling to j=0 are reported as [`StartupEvent::Skipped`] and not counted.
///
/// # Example
/// ```no_run
/// use yuzuha::{startup_database, StartupConfig, StartupEvent};
///
/// let report = startup_database(&StartupConfig::default(), |event| {
///     if let StartupEvent::Failed { spins, error, .. } = event {
///         eprintln!("{spins:?}: {error}");
///     }
/// });
/// println!("{} bases ready", report.succeeded);
/// ```
pub fn startup_database(
    config: &StartupConfig,
    on_event: impl FnMut(&StartupEvent),
) -> StartupReport {
    run_sweep(
        config,
        |spec| Ok(build_canonical_basis_data(spec)?.shape().to_vec()),
        on_event,
    )
}

fn third_order_configs(config: &StartupConfig) -> BTreeSet<Vec<Spin>> {
    let mut configs = BTreeSet::new();
    for &s in &config.special_spins {
        for &a in &config.general_spins {
            for &b in &config.general_spins {
                configs.insert(vec![s, a, b]);
                configs.insert(vec![a, s, b]);
                configs.insert(vec![a, b, s]);
            }
        }
    }
    configs
}

fn fourth_order_configs(config: &StartupConfig) -> BTreeSet<Vec<Spin>> {
    let h = Spin::new(1).expect("1 is non-negative");
    let mut configs = BTreeSet::new();
    for &a in &config.general_spins {
        for &b in &config.general_spins {
            configs.insert(vec![h, h, a, b]);
            configs.insert(vec![h, a, h, b]);
            configs.insert(vec![h, a, b, h]);
            configs.insert(vec![a, h, h, b]);
            configs.insert(vec![a, h, b, h]);
            configs.insert(vec![a, b, h, h]);
        }
    }
    configs
}

/// The sweep with the basis builder injected, so failures can be tested.
fn run_sweep(
    config: &StartupConfig,
    mut build: impl FnMut(&CGSpec) -> Result<Vec<usize>>,
    mut on_event: impl FnMut(&StartupEvent),
) -> StartupReport {
    let mut report = StartupReport::default();

    for (order, configs) in [
        (3, third_order_configs(config)),
        (4, fourth_order_configs(config)),
    ] {
        let total = configs.len();
        on_event(&StartupEvent::Phase { order, total });

        for (i, spins) in configs.into_iter().enumerate() {
            let n = spins.len();
            let edges = spins
                .iter()
                .enumerate()
                .map(|(axis, &j)| Edge::new(j, Direction::canonical(axis, n)))
                .collect();
            match CGSpec::from_edges(edges).and_then(|spec| build(&spec)) {
                Ok(shape) => {
                    report.attempted += 1;
                    report.succeeded += 1;
                    on_event(&StartupEvent::Progress {
                        order,
                        index: i + 1,
                        total,
                        spins,
                        shape,
                    });
                }
                Err(error @ YuzuhaError::InvalidCGTSpec(_)) => {
                    on_event(&StartupEvent::Skipped {
                        order,
                        spins,
                        error,
                    });
                }
                Err(error) => {
                    report.attempted += 1;
                    report.failed += 1;
                    on_event(&StartupEvent::Failed {
                        order,
                        spins,
                        error,
                    });
                }
            }
        }
    }

    on_event(&StartupEvent::Done(report));
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::{TestCacheGuard, cgbasis_cache};

    fn narrow() -> StartupConfig {
        StartupConfig::from_doubled(&[1], &[1, 2]).unwrap()
    }

    #[test]
    fn test_default_config() {
        let config = StartupConfig::default();
        assert_eq!(
            config
                .special_spins
                .iter()
                .map(Spin::twice)
                .collect::<Vec<_>>(),
            [1, 2]
        );
        assert_eq!(
            config
                .general_spins
                .iter()
                .map(Spin::twice)
                .collect::<Vec<_>>(),
            [1, 2, 3, 4, 5, 6]
        );
    }

    #[test]
    fn test_from_doubled_rejects_negative_spins() {
        assert!(StartupConfig::from_doubled(&[-1], &[1]).is_err());
    }

    #[test]
    fn test_configurations_are_deduplicated() {
        let config = StartupConfig::from_doubled(&[1], &[1]).unwrap();
        assert_eq!(third_order_configs(&config).len(), 1);
        assert_eq!(fourth_order_configs(&config).len(), 1);
    }

    #[test]
    fn test_sweep_populates_the_cache_and_reports() {
        let _guard = TestCacheGuard::new();
        let mut events = Vec::new();
        let report = startup_database(&narrow(), |e| events.push(e.clone()));

        assert!(report.succeeded > 0);
        assert_eq!(report.failed, 0);
        assert_eq!(report.attempted, report.succeeded);
        assert_eq!(cgbasis_cache().size().unwrap(), report.succeeded);

        let phases: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                StartupEvent::Phase { order, .. } => Some(*order),
                _ => None,
            })
            .collect();
        assert_eq!(phases, [3, 4]);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StartupEvent::Skipped { .. }))
        );
        assert_eq!(events.last(), Some(&StartupEvent::Done(report)));

        let enumerated =
            third_order_configs(&narrow()).len() + fourth_order_configs(&narrow()).len();
        assert!(
            report.attempted < enumerated,
            "skipped configurations are not attempted"
        );
    }

    #[test]
    fn test_unexpected_failures_are_reported() {
        let mut failures = 0;
        let report = run_sweep(
            &narrow(),
            |_| Err(YuzuhaError::CacheError("synthetic backend failure".into())),
            |e| {
                if let StartupEvent::Failed { error, .. } = e {
                    assert!(error.to_string().contains("synthetic backend failure"));
                    failures += 1;
                }
            },
        );
        assert_eq!(report.succeeded, 0);
        assert_eq!(report.failed, failures);
        assert_eq!(report.attempted, failures);
        assert!(failures > 0);
    }
}
