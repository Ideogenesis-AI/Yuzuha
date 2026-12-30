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

//! Cache statistics and their human-readable summary

use std::fmt;
use std::path::PathBuf;

/// Statistics for one cache database.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheStats {
    /// Number of cached entries
    pub size: usize,
    /// Path of the database file
    pub db_path: PathBuf,
    /// Size of the database file in bytes, `0` if the file does not exist
    pub db_size_bytes: u64,
}

/// Statistics for all three cache databases.
///
/// The [`Display`](fmt::Display) implementation is the summary printed by
/// [`print_cache_stats`](super::print_cache_stats).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllCacheStats {
    /// Canonical basis cache (`cgbasis.db`)
    pub cgbasis: CacheStats,
    /// X-symbol cache (`xsymbol.db`)
    pub xsymbol: CacheStats,
    /// R-symbol cache (`rsymbol.db`)
    pub rsymbol: CacheStats,
}

/// Format a byte count with one decimal and a binary unit, e.g. `1.2 MB`.
pub fn format_size(bytes: u64) -> String {
    let mut value = bytes as f64;
    for unit in ["B", "KB", "MB", "GB"] {
        if value < 1024.0 {
            return format!("{value:.1} {unit}");
        }
        value /= 1024.0;
    }
    format!("{value:.1} TB")
}

impl fmt::Display for AllCacheStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_section(f, "CG basis cache", &self.cgbasis)?;
        write!(f, "\n\n")?;
        write_section(f, "X-symbol cache", &self.xsymbol)?;
        write!(f, "\n\n")?;
        write_section(f, "R-symbol cache", &self.rsymbol)
    }
}

fn write_section(f: &mut fmt::Formatter<'_>, title: &str, stats: &CacheStats) -> fmt::Result {
    writeln!(f, "{title}:")?;
    writeln!(f, "  Entries: {}", stats.size)?;
    writeln!(f, "  Database: {}", stats.db_path.display())?;
    write!(f, "  Size: {}", format_size(stats.db_size_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(size: usize, path: &str, bytes: u64) -> CacheStats {
        CacheStats {
            size,
            db_path: PathBuf::from(path),
            db_size_bytes: bytes,
        }
    }

    #[test]
    fn test_format_size_scales_units() {
        assert_eq!(format_size(0), "0.0 B");
        assert_eq!(format_size(1023), "1023.0 B");
        assert_eq!(format_size(2048), "2.0 KB");
        assert_eq!(format_size(1536 * 1024), "1.5 MB");
        assert_eq!(format_size(3 * 1024u64.pow(3)), "3.0 GB");
        assert_eq!(format_size(3 * 1024u64.pow(4)), "3.0 TB");
    }

    #[test]
    fn test_display_layout() {
        let all = AllCacheStats {
            cgbasis: stats(3, "c.db", 10),
            xsymbol: stats(1, "x.db", 2048),
            rsymbol: stats(2, "r.db", 0),
        };
        assert_eq!(
            all.to_string(),
            "CG basis cache:\n  Entries: 3\n  Database: c.db\n  Size: 10.0 B\n\n\
             X-symbol cache:\n  Entries: 1\n  Database: x.db\n  Size: 2.0 KB\n\n\
             R-symbol cache:\n  Entries: 2\n  Database: r.db\n  Size: 0.0 B"
        );
    }
}
