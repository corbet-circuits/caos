// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! The TOML manifest: STRUCTURE ONLY - assets, deps, partitions, steps, jobs,
//! plus machine-level capacity. No deadlines, TTLs, worth or cost (rule 16).
//!
//! Vocabulary mirrors Dagster/Rivers: asset key (`name`), partition
//! definition, materialization.

use crate::util::{parse_date, parse_duration};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Deserializer};
use sporewright::idle::{IdleConfig, Need};
use sporewright::planner::SchedConfig;
use std::collections::{HashMap, HashSet};

fn de_dur<'de, D: Deserializer<'de>>(d: D) -> Result<i64, D::Error> {
    let s = String::deserialize(d)?;
    parse_duration(&s).map_err(serde::de::Error::custom)
}

fn de_dur_opt<'de, D: Deserializer<'de>>(d: D) -> Result<Option<i64>, D::Error> {
    match Option::<String>::deserialize(d)? {
        None => Ok(None),
        Some(s) => parse_duration(&s)
            .map(Some)
            .map_err(serde::de::Error::custom),
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    #[serde(default = "d_conc")]
    pub max_concurrency: usize,
    #[serde(default = "d_batch")]
    pub batch_size: usize,
    #[serde(default = "d_pass")]
    pub max_runs_per_pass: usize,
    #[serde(default = "d_timeout", deserialize_with = "de_dur")]
    pub step_timeout: i64,
    #[serde(default = "d_backoff", deserialize_with = "de_dur")]
    pub backoff_base: i64,
    /// After retries are exhausted a partition rests this long before a new try.
    #[serde(default = "d_cooloff", deserialize_with = "de_dur")]
    pub failure_cooloff: i64,
    #[serde(default = "d_ns")]
    pub namespace: String,
}
fn d_conc() -> usize {
    2
}
fn d_batch() -> usize {
    100
}
fn d_pass() -> usize {
    10_000
}
fn d_timeout() -> i64 {
    300
}
fn d_backoff() -> i64 {
    30
}
fn d_cooloff() -> i64 {
    86_400
}
fn d_ns() -> String {
    "sporewright-reconcile".into()
}
impl Default for Settings {
    fn default() -> Self {
        Settings {
            max_concurrency: d_conc(),
            batch_size: d_batch(),
            max_runs_per_pass: d_pass(),
            step_timeout: d_timeout(),
            backoff_base: d_backoff(),
            failure_cooloff: d_cooloff(),
            namespace: d_ns(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DepMode {
    /// Upstream partition with the same key (1:1).
    SameKey,
    /// Every upstream partition (fan-in); fingerprint covers all outputs.
    All,
    /// Upstream must be settled but its outputs do not enter the fingerprint.
    OrderOnly,
    /// Upstream partition with the same key, but the fingerprint covers every
    /// item of the upstream group the item belongs to (see `StepOutput::group`;
    /// an item without a group is its own group). The dependent waits while
    /// any item of the group is pending. Same partition kind only.
    SameGroup,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Dep {
    Name(String),
    Full {
        asset: String,
        mode: Option<DepMode>,
    },
}

impl Dep {
    pub fn asset(&self) -> &str {
        match self {
            Dep::Name(n) => n,
            Dep::Full { asset, .. } => asset,
        }
    }
    fn mode(&self) -> Option<DepMode> {
        match self {
            Dep::Name(_) => None,
            Dep::Full { mode, .. } => *mode,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Window {
    Daily,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Partition {
    #[default]
    None,
    Static {
        keys: Vec<String>,
    },
    Dynamic {
        key: String,
    },
    Time {
        window: Window,
        /// First day, `YYYY-MM-DD`; keys run from here to today.
        start: String,
    },
}

impl Partition {
    /// Same-key mapping makes sense only between equal partition kinds.
    fn same_kind(&self, o: &Partition) -> bool {
        std::mem::discriminant(self) == std::mem::discriminant(o)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Step {
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    /// The step takes all the items of one plan batch in a single call
    /// (`run_batch`). Not allowed on a `discover` step.
    #[serde(default)]
    pub batch: bool,
}

/// An asset declaration: STRUCTURE ONLY . What exists, what
/// it depends on, how it is partitioned, which actions are possible. There is
/// no field that sets a deadline, a TTL, a worth or a cost; the scheduler
/// estimates gain and cost itself.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Asset {
    pub name: String,
    #[serde(default)]
    pub deps: Vec<Dep>,
    #[serde(default)]
    pub partition: Partition,
    pub step: Step,
    /// Step version: bump to force every partition stale (part of the fingerprint).
    #[serde(default = "d_version")]
    pub version: String,
    #[serde(default)]
    pub retries: u32,
    #[serde(default, deserialize_with = "de_dur_opt")]
    pub timeout: Option<i64>,
    /// Structure: the step looks at the outside world, so re-checking an
    /// already built item is a possible action (it may observe a change).
    /// A derived asset (default) is a pure function of its inputs and is
    /// rebuilt only when its fingerprint changes.
    #[serde(default)]
    pub observes: bool,
    /// Structure: a dynamic-partition asset can be asked to discover new keys.
    /// The step prints `{"status":"ok","new_keys":[...]}`.
    pub discover: Option<Step>,
    /// OPTIONAL bug guard, off by default: a maximum age after which an item
    /// is always eligible whatever the estimates say. Not a scheduling
    /// mechanism; a way to notice that the estimators are wrong.
    #[serde(default, deserialize_with = "de_dur_opt")]
    pub safety_floor: Option<i64>,
    /// Set for `[[job]]`s: the resource the job needs (idle-gated).
    #[serde(skip)]
    pub need: Option<Need>,
}
fn d_version() -> String {
    "1".into()
}

/// A idle-gated job: no schedule, no partitions. It becomes eligible when
/// its inputs (deps) change, or its version is bumped, or it is backfilled;
/// it STARTS when the machine has idle capacity for its need.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JobDef {
    pub name: String,
    #[serde(default)]
    pub deps: Vec<Dep>,
    pub step: Step,
    #[serde(default = "d_version")]
    pub version: String,
    #[serde(default)]
    pub retries: u32,
    #[serde(default, deserialize_with = "de_dur_opt")]
    pub timeout: Option<i64>,
    pub need: Need,
}

/// Measured capacity limits of the machine and its external resources.
/// Configured here, outside the asset declarations: they bound what the
/// scheduler may spend, they promise nothing to any asset.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Capacity {
    /// Optional fixed processing capacity in items per day; absent means
    /// measured from the runs finished in the last 24 hours.
    pub items_per_day: Option<f64>,
    /// Daily units per named external resource. Steps report spending
    /// against a resource (`{"cost_units":40,"resource":"neurons"}`).
    #[serde(default)]
    pub units_per_day: HashMap<String, i64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Raw {
    #[serde(default)]
    settings: Settings,
    #[serde(default)]
    capacity: Capacity,
    #[serde(default)]
    scheduler: SchedConfig,
    #[serde(default)]
    idle: IdleConfig,
    #[serde(default, rename = "asset")]
    assets: Vec<Asset>,
    #[serde(default, rename = "job")]
    jobs: Vec<JobDef>,
}

#[derive(Debug, Clone)]
pub struct Manifest {
    pub settings: Settings,
    pub capacity: Capacity,
    pub scheduler: SchedConfig,
    pub idle: IdleConfig,
    /// Assets, then jobs (a job is an unpartitioned asset with a `need`).
    pub assets: Vec<Asset>,
}

/// Keys that would set a deadline, a worth, a cost or a class. Refused.
const FORBIDDEN: &[&str] = &[
    "freshness",
    "ttl",
    "on_upstream_change",
    "budget_class",
    "budget_cost",
    "deadline",
    "fresh_within",
    "max_age",
    "worth",
    "value",
    "cost",
    "priority",
    "schedule",
    "cron",
    "interval",
];

fn refuse_deadlines(text: &str) -> Result<()> {
    let v: toml::Value = toml::from_str(text).context("manifest parse")?;
    if v.get("budget").is_some() {
        bail!(
            "`[[budget]]` is gone: per-class budgets were per-asset promises. \
             Configure measured limits in `[capacity.units_per_day]` and let steps report \
             `resource` and `cost_units`"
        );
    }
    if v.get("scheduler").and_then(|t| t.get("min_gain")).is_some() {
        bail!(
            "`[scheduler] min_gain` was removed: a pass always uses its whole capacity \
             (no minimum gain)"
        );
    }
    if v.get("scheduler")
        .and_then(|t| t.get("exploration"))
        .is_some()
    {
        bail!(
            "`[scheduler] exploration` was removed: exploration is Thompson sampling now \
             and needs no weight"
        );
    }
    for table in ["asset", "job"] {
        let Some(items) = v.get(table).and_then(|x| x.as_array()) else {
            continue;
        };
        for it in items {
            let name = it.get("name").and_then(|n| n.as_str()).unwrap_or("?");
            for k in FORBIDDEN {
                if it.get(*k).is_some() {
                    bail!(
                        "{table} {name}: `{k}` is not allowed. Declarations state structure only: \
                         no deadlines, TTLs, worth, cost or classes. The \
                         scheduler estimates gain and cost itself; the only guard is the optional \
                         `safety_floor`"
                    );
                }
            }
        }
    }
    Ok(())
}

/// A dependency with its mode resolved.
#[derive(Debug, Clone)]
pub struct ResolvedDep {
    pub asset: usize,
    pub mode: DepMode,
}

impl Manifest {
    pub fn parse(text: &str) -> Result<Manifest> {
        refuse_deadlines(text)?;
        let raw: Raw = toml::from_str(text).context("manifest parse")?;
        let mut assets = raw.assets;
        for j in raw.jobs {
            assets.push(Asset {
                name: j.name,
                deps: j.deps,
                partition: Partition::None,
                step: j.step,
                version: j.version,
                retries: j.retries,
                timeout: j.timeout,
                observes: false,
                discover: None,
                safety_floor: None,
                need: Some(j.need),
            });
        }
        let m = Manifest {
            settings: raw.settings,
            capacity: raw.capacity,
            scheduler: raw.scheduler,
            idle: raw.idle,
            assets,
        };
        m.validate()?;
        Ok(m)
    }

    pub fn load(path: &std::path::Path) -> Result<Manifest> {
        let t =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Self::parse(&t)
    }

    pub fn asset(&self, name: &str) -> Option<&Asset> {
        self.assets.iter().find(|a| a.name == name)
    }

    /// Daily unit limit of a named external resource, if configured.
    pub fn units_cap(&self, resource: &str) -> Option<i64> {
        self.capacity.units_per_day.get(resource).copied()
    }

    fn validate(&self) -> Result<()> {
        let mut seen = HashSet::new();
        for a in &self.assets {
            if a.name.is_empty() || !seen.insert(a.name.as_str()) {
                bail!("empty or duplicate asset name {:?}", a.name);
            }
            if a.step.command.is_empty() {
                bail!("asset {}: empty step command", a.name);
            }
            if a.discover.is_some() && !matches!(a.partition, Partition::Dynamic { .. }) {
                bail!("asset {}: discover needs a dynamic partition", a.name);
            }
            if a.discover.as_ref().is_some_and(|d| d.batch) {
                bail!("asset {}: a discover step cannot be a batch step", a.name);
            }
            if let Partition::Time { start, .. } = &a.partition {
                parse_date(start).with_context(|| format!("asset {}", a.name))?;
            }
            for d in &a.deps {
                let Some(up) = self.asset(d.asset()) else {
                    bail!("asset {}: unknown dep {}", a.name, d.asset());
                };
                let keyed = match d.mode() {
                    Some(DepMode::SameKey) => Some("same_key"),
                    Some(DepMode::SameGroup) => Some("same_group"),
                    _ => None,
                };
                if let Some(m) = keyed
                    && !a.partition.same_kind(&up.partition)
                {
                    bail!(
                        "asset {}: {m} dep {} has a different partition kind",
                        a.name,
                        up.name
                    );
                }
            }
        }
        self.topo().map(|_| ())
    }

    /// Asset indices in dependency order; errors on a cycle.
    pub fn topo(&self) -> Result<Vec<usize>> {
        let idx: HashMap<&str, usize> = self
            .assets
            .iter()
            .enumerate()
            .map(|(i, a)| (a.name.as_str(), i))
            .collect();
        let mut state = vec![0u8; self.assets.len()];
        let mut out = Vec::new();
        fn visit(
            i: usize,
            m: &Manifest,
            idx: &HashMap<&str, usize>,
            state: &mut [u8],
            out: &mut Vec<usize>,
        ) -> Result<()> {
            match state[i] {
                2 => return Ok(()),
                1 => bail!("dependency cycle at {}", m.assets[i].name),
                _ => {}
            }
            state[i] = 1;
            for d in &m.assets[i].deps {
                if let Some(&j) = idx.get(d.asset()) {
                    visit(j, m, idx, state, out)?;
                }
            }
            state[i] = 2;
            out.push(i);
            Ok(())
        }
        for i in 0..self.assets.len() {
            visit(i, self, &idx, &mut state, &mut out)?;
        }
        Ok(out)
    }

    pub fn resolved_deps(&self, i: usize) -> Vec<ResolvedDep> {
        let a = &self.assets[i];
        a.deps
            .iter()
            .filter_map(|d| {
                let j = self.assets.iter().position(|x| x.name == d.asset())?;
                let up = &self.assets[j];
                let mode = d.mode().unwrap_or(
                    if a.partition != Partition::None && a.partition.same_kind(&up.partition) {
                        DepMode::SameKey
                    } else {
                        DepMode::All
                    },
                );
                Some(ResolvedDep { asset: j, mode })
            })
            .collect()
    }
}
