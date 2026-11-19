// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! The real pressure reader: Linux pressure-stall information from `/proc`.
//! The pure gate logic and the `PressureReader` trait live in `sporewright::slack`.

use sporewright::slack::{PressureFile, PressureReader, Psi, parse_psi};

/// Reads `/proc/pressure/{cpu,memory,io}`; an unreadable file is `None`
/// (the gate then reads it as busy).
pub struct ProcPressure;

impl PressureReader for ProcPressure {
    fn read(&self, f: PressureFile) -> Option<Psi> {
        let p = match f {
            PressureFile::Cpu => "/proc/pressure/cpu",
            PressureFile::Memory => "/proc/pressure/memory",
            PressureFile::Io => "/proc/pressure/io",
        };
        parse_psi(&std::fs::read_to_string(p).ok()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_real_reader_parses_this_machines_files_when_present() {
        if let Some(p) = ProcPressure.read(PressureFile::Cpu) {
            assert!(p.some_avg10 >= 0.0);
        }
    }
}
