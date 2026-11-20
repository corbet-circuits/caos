// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! The real pressure reader: Linux pressure-stall information from `/proc`.
//! The pure gate logic and the `PressureReader` trait live in `sporewright::idle`.

use sporewright::idle::{PressureFile, PressureReader, Psi, parse_psi};

/// Reads `/proc/pressure/{cpu,memory,io}`; an unreadable file is `None`
/// (the gate then reads it as busy).
pub struct ProcPressure {
    root: std::path::PathBuf,
}

impl Default for ProcPressure {
    fn default() -> Self {
        Self::with_root("/proc/pressure")
    }
}

impl ProcPressure {
    /// Read `<root>/{cpu,memory,io}` instead of `/proc/pressure` (tests).
    pub fn with_root(root: impl Into<std::path::PathBuf>) -> Self {
        ProcPressure { root: root.into() }
    }
}

impl PressureReader for ProcPressure {
    fn read(&self, f: PressureFile) -> Option<Psi> {
        let name = match f {
            PressureFile::Cpu => "cpu",
            PressureFile::Memory => "memory",
            PressureFile::Io => "io",
        };
        parse_psi(&std::fs::read_to_string(self.root.join(name)).ok()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_a_fake_pressure_directory() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(
            d.path().join("cpu"),
            "some avg10=12.50 avg60=0.00 avg300=0.00 total=1\n",
        )
        .unwrap();
        let r = ProcPressure::with_root(d.path());
        assert_eq!(r.read(PressureFile::Cpu).unwrap().some_avg10, 12.5);
        assert!(
            r.read(PressureFile::Memory).is_none(),
            "missing file is unknown"
        );
    }

    #[test]
    fn the_real_reader_parses_this_machines_files_when_present() {
        if let Some(p) = ProcPressure::default().read(PressureFile::Cpu) {
            assert!(p.some_avg10 >= 0.0);
        }
    }
}
