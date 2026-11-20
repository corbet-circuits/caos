// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! Idle-gated jobs: the few fixed one-off jobs (compaction, publishing, git
//! commit) have no schedule. A job states only what kind of resource it
//! needs (a coarse enum) and starts when the system has idle capacity for it,
//! measured from Linux pressure-stall information (PSI), not from a clock.
//!
//! Gate. A job needing `Need::Cpu` starts when `/proc/pressure/cpu`
//! `some avg10` is below the threshold; `Need::Memory` when
//! `/proc/pressure/memory` `some avg10` and `full avg10` are below theirs;
//! `Need::Uplink` has no kernel counter, so the coarse proxy is
//! `/proc/pressure/io` `some avg10` (a stand-in, not a measurement).
//!
//! Aging. The thresholds relax with the time the job has been waiting:
//! `limit(w) = base * (1 + w / aging_secs)`. PSI averages cannot exceed 100,
//! so after `aging_secs * (100 / base - 1)` of waiting the job starts under
//! any load: it cannot starve.
//!
//! Hard memory ceiling. PSI is advice for WHEN to start; the ceiling is not
//! enforced here. The caller (systemd: `MemoryMax=` on the unit that runs the
//! job steps) applies it.
//!
//! No PSI source. PSI is an optional feature of the runtime crate
//! (`sporewright-reconcile`, feature `psi`, default on, Linux only). Without
//! it, or on another OS, the default source is [`UnknownPressure`]: every
//! reading is unknown, which is the same case as an unreadable file, so a
//! build without PSI never runs heavy work blind: jobs are held until aging
//! admits them. A caller with its own idle signal implements
//! [`PressureReader`] and installs it (`Engine::with_pressure`).
//!
//! An unreadable or unparsable pressure file (kernel without PSI) counts as
//! BUSY, the conservative reading: a fresh job is held, and
//! the aging term still starts it eventually (limit = base * (1 + wait/aging),
//! evaluated against a reading of 100, the worst case). The io pressure that
//! stands in for `Need::Uplink` is a stand-in until a network counter exists.

use serde::Deserialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Need {
    Cpu,
    Memory,
    Uplink,
}

/// One `/proc/pressure/*` file: the `avg10` figures of both lines.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Psi {
    pub some_avg10: f64,
    pub full_avg10: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PressureFile {
    Cpu,
    Memory,
    Io,
}

/// Injectable source of pressure readings (tests use a fixed table).
pub trait PressureReader: Send + Sync {
    fn read(&self, f: PressureFile) -> Option<Psi>;
}

/// Parse `some avg10=0.00 avg60=0.00 avg300=0.00 total=0` (+ optional `full ...`).
pub fn parse_psi(text: &str) -> Option<Psi> {
    let mut out = Psi::default();
    let mut any = false;
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let kind = it.next()?;
        let avg10 = it
            .find_map(|t| t.strip_prefix("avg10="))
            .and_then(|v| v.parse::<f64>().ok())?;
        match kind {
            "some" => out.some_avg10 = avg10,
            "full" => out.full_avg10 = avg10,
            _ => continue,
        }
        any = true;
    }
    any.then_some(out)
}

/// A source that knows nothing: every reading is unknown. This is the
/// default when the reconciler is built without the `psi` feature or on a
/// non-Linux OS. Unknown counts as BUSY (see the module docs), so heavy jobs
/// start only through aging unless the caller supplies its own
/// [`PressureReader`].
#[derive(Debug, Clone, Copy, Default)]
pub struct UnknownPressure;

impl PressureReader for UnknownPressure {
    fn read(&self, _f: PressureFile) -> Option<Psi> {
        None
    }
}

/// A fixed table, for tests and dry runs.
pub struct FixedPressure {
    pub cpu: Option<Psi>,
    pub memory: Option<Psi>,
    pub io: Option<Psi>,
}

impl PressureReader for FixedPressure {
    fn read(&self, f: PressureFile) -> Option<Psi> {
        match f {
            PressureFile::Cpu => self.cpu,
            PressureFile::Memory => self.memory,
            PressureFile::Io => self.io,
        }
    }
}

/// Thresholds (percent of time stalled, avg10) and the aging scale. These are
/// system settings of the machine, not properties of any job.
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct IdleConfig {
    pub cpu_some_max: f64,
    pub memory_some_max: f64,
    pub memory_full_max: f64,
    pub io_some_max: f64,
    /// Waiting this long doubles every threshold.
    pub aging_secs: f64,
}

impl Default for IdleConfig {
    fn default() -> Self {
        IdleConfig {
            cpu_some_max: 20.0,
            memory_some_max: 5.0,
            memory_full_max: 1.0,
            io_some_max: 20.0,
            aging_secs: 3600.0,
        }
    }
}

/// A snapshot of the pressure at planning time (the files are read once).
pub struct Gate<'a> {
    cfg: &'a IdleConfig,
    cpu: Option<Psi>,
    memory: Option<Psi>,
    io: Option<Psi>,
}

impl<'a> Gate<'a> {
    pub fn sample(cfg: &'a IdleConfig, r: &dyn PressureReader) -> Gate<'a> {
        Gate {
            cfg,
            cpu: r.read(PressureFile::Cpu),
            memory: r.read(PressureFile::Memory),
            io: r.read(PressureFile::Io),
        }
    }

    /// True when no source produced any reading (no PSI available).
    pub fn is_blind(&self) -> bool {
        self.cpu.is_none() && self.memory.is_none() && self.io.is_none()
    }

    /// May a job with this need start, having waited `waited_secs`?
    pub fn admit(&self, need: Need, waited_secs: f64) -> bool {
        let f = 1.0 + waited_secs.max(0.0) / self.cfg.aging_secs.max(1.0);
        // Unreadable counts as total stall (100): busy until aging relaxes it.
        let busy = Psi {
            some_avg10: 100.0,
            full_avg10: 100.0,
        };
        match need {
            Need::Cpu => self.cpu.unwrap_or(busy).some_avg10 < self.cfg.cpu_some_max * f,
            Need::Memory => {
                let p = self.memory.unwrap_or(busy);
                p.some_avg10 < self.cfg.memory_some_max * f
                    && p.full_avg10 < self.cfg.memory_full_max * f
            }
            // No network counter exists: io pressure stands in for uplink.
            Need::Uplink => self.io.unwrap_or(busy).some_avg10 < self.cfg.io_some_max * f,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_the_kernel_format() {
        let p = parse_psi(
            "some avg10=1.50 avg60=0.80 avg300=0.10 total=123\nfull avg10=0.25 avg60=0.00 avg300=0.00 total=9\n",
        )
        .unwrap();
        assert_eq!((p.some_avg10, p.full_avg10), (1.5, 0.25));
        // The cpu file has no `full` line on older kernels.
        let c = parse_psi("some avg10=3.00 avg60=1.00 avg300=0.50 total=5\n").unwrap();
        assert_eq!((c.some_avg10, c.full_avg10), (3.0, 0.0));
        assert!(parse_psi("garbage").is_none());
    }
}

#[cfg(test)]
mod gate_tests {
    use super::*;

    fn psi(some: f64, full: f64) -> Option<Psi> {
        Some(Psi {
            some_avg10: some,
            full_avg10: full,
        })
    }

    fn table(cpu: f64, mem_some: f64, mem_full: f64) -> FixedPressure {
        FixedPressure {
            cpu: psi(cpu, 0.0),
            memory: psi(mem_some, mem_full),
            io: psi(0.0, 0.0),
        }
    }

    #[test]
    fn starts_below_the_thresholds_and_holds_above() {
        let cfg = IdleConfig::default();
        let idle = Gate::sample(&cfg, &table(1.0, 0.1, 0.0));
        assert!(idle.admit(Need::Cpu, 0.0));
        assert!(idle.admit(Need::Memory, 0.0));
        assert!(idle.admit(Need::Uplink, 0.0));
        let busy = Gate::sample(&cfg, &table(60.0, 30.0, 0.0));
        assert!(!busy.admit(Need::Cpu, 0.0));
        assert!(!busy.admit(Need::Memory, 0.0));
        // Memory also holds on `full` stalls alone.
        let stall = Gate::sample(&cfg, &table(1.0, 0.1, 5.0));
        assert!(!stall.admit(Need::Memory, 0.0));
        assert!(stall.admit(Need::Cpu, 0.0), "needs are independent");
    }

    #[test]
    fn waiting_relaxes_the_limit_so_a_job_cannot_starve() {
        let cfg = IdleConfig::default();
        let busy = Gate::sample(&cfg, &table(60.0, 0.0, 0.0));
        assert!(!busy.admit(Need::Cpu, 0.0));
        assert!(!busy.admit(Need::Cpu, cfg.aging_secs));
        // limit(w) = 20 * (1 + w / 3600) exceeds 60 once w > 7200 s.
        assert!(busy.admit(Need::Cpu, 2.0 * cfg.aging_secs + 1.0));
        // Under total stall (100 %) it still starts after aging * (100/base - 1).
        let jam = Gate::sample(&cfg, &table(100.0, 0.0, 0.0));
        assert!(jam.admit(Need::Cpu, cfg.aging_secs * 4.0 + 1.0));
    }

    #[test]
    fn the_unknown_source_is_blind_and_counts_as_busy() {
        let cfg = IdleConfig::default();
        let g = Gate::sample(&cfg, &UnknownPressure);
        assert!(g.is_blind());
        assert!(!g.admit(Need::Cpu, 0.0));
        assert!(g.admit(Need::Cpu, cfg.aging_secs * 100.0));
    }

    #[test]
    fn an_unreadable_file_means_busy_but_aging_still_starts_the_job() {
        let cfg = IdleConfig::default();
        let none = FixedPressure {
            cpu: None,
            memory: None,
            io: None,
        };
        let g = Gate::sample(&cfg, &none);
        assert!(!g.admit(Need::Memory, 0.0));
        assert!(!g.admit(Need::Cpu, 0.0));
        assert!(!g.admit(Need::Uplink, 0.0));
        // limit = base * (1 + w/aging) passes 100 for every need eventually.
        let late = cfg.aging_secs * 100.0;
        assert!(g.admit(Need::Memory, late));
        assert!(g.admit(Need::Cpu, late));
        assert!(g.admit(Need::Uplink, late));
    }
}
