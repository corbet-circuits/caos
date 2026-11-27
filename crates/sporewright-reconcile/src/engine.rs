// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! The reconciler: fingerprints, staleness, planning, bounded execution.
//!
//! Generic by construction: nothing here knows what an asset *is*. Assets are
//! names, partitions are keys, steps are opaque commands (or closures).

use crate::index::{self, AssetIndex, Index};
use crate::lineage::{Dataset, Lineage};
use crate::manifest::{Asset, DepMode, Manifest, Partition};
#[cfg(all(feature = "psi", target_os = "linux"))]
use crate::pressure::ProcPressure;
use crate::runner::{StepFailure, StepRunner, StepTask};
use crate::store::{StepOutput, Store};
use crate::util::{date_key, now_secs, parse_date, sha_hex};
use anyhow::Result;
use serde::Serialize;
#[cfg(not(all(feature = "psi", target_os = "linux")))]
use sporewright::idle::UnknownPressure;
use sporewright::idle::{Gate, PressureReader};
use sporewright::planner::{
    self, BatchCapacity, GroupRate, LifeStats, LifeTable, SECS_PER_DAY, Sampler, Scored, SeededRng,
};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::sync::{Mutex, MutexGuard, mpsc};

/// The unpartitioned asset's single partition key.
pub const NO_KEY: &str = "_";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Fresh,
    /// Never materialized.
    Never,
    StaleFingerprint,
    /// Past the optional `safety_floor` (a bug guard, off by default).
    StaleFloor,
    StaleForced,
    /// Retry scheduled (exponential backoff).
    Backoff,
    /// Retries exhausted; resting until the cool-off ends or a backfill.
    Failed,
    /// An input is not settled yet.
    Blocked,
    /// The world no longer has the item; it keeps its history and is never
    /// scheduled again.
    Gone,
    /// The step refused the item for its current inputs: recorded, not
    /// runnable, not pending. A new fingerprint or a backfill retries it.
    Refused,
    /// A `same_key`/`same_group` upstream item is refused (or itself
    /// upstream-refused): not runnable, not pending.
    UpstreamRefused,
}

impl Status {
    pub fn runnable(self) -> bool {
        matches!(
            self,
            Status::Never | Status::StaleFingerprint | Status::StaleFloor | Status::StaleForced
        )
    }
    /// Downstream waits while an input is pending.
    fn pending(self) -> bool {
        !matches!(
            self,
            Status::Fresh
                | Status::Failed
                | Status::Gone
                | Status::Refused
                | Status::UpstreamRefused
        )
    }
}

pub struct PartEval {
    pub key: String,
    pub status: Status,
    /// Desired fingerprint; filled only for runnable partitions.
    pub fingerprint: String,
    pub hash: Option<String>,
    pub attempt: u32,
}

pub struct AssetEval {
    pub parts: Vec<PartEval>,
    by_key: HashMap<String, usize>,
    /// Aggregate of all (key, output hash) pairs, for fan-in dependencies.
    agg: String,
    pending: usize,
    /// Rate evidence of the whole asset (the group prior of its items).
    group: GroupRate,
    /// Built, valid items of an observing asset: candidates for a re-check.
    recheck: Vec<ItemObs>,
    /// Item key to group name; filled only when a `same_group` dependent exists.
    group_of: HashMap<String, String>,
    /// Per group: aggregate hash of its (key, output hash) pairs and the
    /// number of pending items; same condition.
    groups: HashMap<String, GroupAgg>,
}

struct GroupAgg {
    hash: String,
    pending: usize,
}

/// Compact evidence of one built item.
pub struct ItemObs {
    part: u32,
    confirmed_at: i64,
    first_at: i64,
    changes: u32,
}

#[derive(Debug, Clone)]
pub struct Planned {
    pub asset: String,
    pub key: String,
    pub fingerprint: String,
    pub attempt: u32,
    pub reason: Status,
    pub action: Action,
    /// Expected gain per measured cost (the rank key).
    pub score: f64,
    /// Manifest position of the asset.
    pub asset_idx: usize,
    /// Dense id of the item (`u32::MAX` for a discovery action).
    pub slot: u32,
}

/// What a planned item is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    /// Build a missing or stale item (its stored state is known wrong).
    Build,
    /// Look again at a valid item of an observing asset.
    Recheck,
    /// Ask an asset for new keys.
    Discover,
}

/// Key of the per-asset discovery action (not a partition).
pub const DISCOVER_KEY: &str = "~discover";

#[derive(Debug, Default)]
pub struct Plan {
    pub items: Vec<Planned>,
    /// Build-type partitions in total (items is capped by the limit).
    pub runnable_total: usize,
    /// Candidates held back because a capacity limit (units per day) is used up.
    pub capacity_held: usize,
    /// Runnable jobs held back for lack of idle capacity.
    pub idle_held: usize,
    /// Jobs that are runnable but waiting for idle capacity (their wait starts now).
    pub jobs_waiting: Vec<String>,
    /// Horizon used, in days (diagnostics).
    pub horizon_days: f64,
}

#[derive(Debug, Default, Serialize)]
pub struct Summary {
    pub planned: usize,
    pub ok: usize,
    /// Successful runs whose output hash changed (outbox row written).
    pub changed: usize,
    /// Successful runs with an unchanged hash (early cutoff, no outbox row).
    pub unchanged: usize,
    pub failed: usize,
    pub capacity_held: usize,
    pub idle_held: usize,
    pub rechecks: usize,
    /// Items a step reported gone (they stop being scheduled).
    pub gone: usize,
    /// Items a step refused (recorded against their fingerprint).
    pub refused: usize,
    pub discoveries: usize,
    pub new_keys: usize,
    pub batches: usize,
}

#[derive(Debug, Default, Serialize)]
pub struct AssetStatus {
    pub asset: String,
    pub partitions: usize,
    pub fresh: usize,
    pub stale: usize,
    pub never: usize,
    pub backoff: usize,
    pub failed: usize,
    pub blocked: usize,
    pub gone: usize,
    pub refused: usize,
    /// Items whose upstream item is refused.
    pub upstream_refused: usize,
}

pub struct Engine {
    pub manifest: Manifest,
    pub store: Store,
    pub lineage: Option<Lineage>,
    clock: Box<dyn Fn() -> i64 + Send + Sync>,
    pressure: Box<dyn PressureReader>,
    /// The persistent in-memory item index (built on the first plan).
    index: Mutex<Option<Index>>,
    /// Source of randomness for Thompson sampling (injectable).
    sampler: Mutex<Box<dyn Sampler>>,
}

/// What a pass has already done: the next plan skips it.
#[derive(Debug, Default, Clone)]
pub struct Done {
    /// Non-indexed items by asset name, and discovery markers.
    keys: HashMap<String, HashSet<String>>,
    /// Indexed items by manifest position and dense id.
    slots: HashMap<usize, HashSet<u32>>,
}

impl Done {
    pub fn add(&mut self, p: &Planned, indexed: bool) {
        if p.slot == u32::MAX || !indexed {
            self.keys
                .entry(p.asset.clone())
                .or_default()
                .insert(p.key.clone());
        } else {
            self.slots.entry(p.asset_idx).or_default().insert(p.slot);
        }
    }
    fn has_slot(&self, asset: usize, slot: u32) -> bool {
        self.slots.get(&asset).is_some_and(|s| s.contains(&slot))
    }
}

fn base_hash(a: &Asset) -> String {
    let args = a.step.args.join("\u{1f}");
    sha_hex(&[&a.name, &a.version, &a.step.command, &args])
}

/// One ranked candidate in a bounded top-k set. Better = higher score, then
/// the lower id (ids ascend with asset and slot, so ties resolve alike on
/// every pass).
struct Entry {
    score: f64,
    s: Scored,
}
impl PartialEq for Entry {
    fn eq(&self, o: &Entry) -> bool {
        self.cmp(o).is_eq()
    }
}
impl Eq for Entry {}
impl PartialOrd for Entry {
    fn partial_cmp(&self, o: &Entry) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Entry {
    fn cmp(&self, o: &Entry) -> std::cmp::Ordering {
        self.score
            .total_cmp(&o.score)
            .then_with(|| o.s.id.cmp(&self.s.id))
    }
}

/// The best `k` candidates seen, in O(log k) per accepted one. `threshold()`
/// is what a new candidate must beat (for a cheap rejection in the hot loop).
struct TopK {
    k: usize,
    heap: BinaryHeap<Reverse<Entry>>,
}
impl TopK {
    fn new(k: usize) -> TopK {
        TopK {
            k: k.max(1),
            heap: BinaryHeap::with_capacity(k.max(1) + 1),
        }
    }
    fn threshold(&self) -> f64 {
        if self.heap.len() < self.k {
            f64::NEG_INFINITY
        } else {
            self.heap.peek().map_or(f64::NEG_INFINITY, |e| e.0.score)
        }
    }
    fn push(&mut self, e: Entry) {
        if self.heap.len() < self.k {
            self.heap.push(Reverse(e));
        } else if self.heap.peek().is_some_and(|w| e > w.0) {
            self.heap.pop();
            self.heap.push(Reverse(e));
        }
    }
}

impl Engine {
    pub fn new(manifest: Manifest, store: Store) -> Engine {
        let seed = manifest.scheduler.seed;
        Engine {
            manifest,
            store,
            lineage: None,
            clock: Box::new(now_secs),
            #[cfg(all(feature = "psi", target_os = "linux"))]
            pressure: Box::new(ProcPressure::default()),
            #[cfg(not(all(feature = "psi", target_os = "linux")))]
            pressure: Box::new(UnknownPressure),
            index: Mutex::new(None),
            sampler: Mutex::new(Box::new(SeededRng::new(seed))),
        }
    }

    /// Replace the Thompson sampler (tests; the default is seeded from
    /// `[scheduler] seed`).
    pub fn with_sampler(mut self, s: impl Sampler + 'static) -> Self {
        self.sampler = Mutex::new(Box::new(s));
        self
    }

    /// Replace the pressure source of the idle gate (tests).
    pub fn with_pressure(mut self, p: impl PressureReader + 'static) -> Self {
        self.pressure = Box::new(p);
        self
    }

    pub fn with_clock(mut self, f: impl Fn() -> i64 + Send + Sync + 'static) -> Self {
        self.clock = Box::new(f);
        self
    }

    pub fn with_lineage(mut self, l: Lineage) -> Self {
        self.lineage = Some(l);
        self
    }

    pub fn now(&self) -> i64 {
        (self.clock)()
    }

    /// Register assets and create the partitions the manifest itself defines
    /// (unpartitioned, static, time up to today). Dynamic ones are added by hand.
    pub fn sync(&mut self) -> Result<()> {
        let now = self.now();
        for a in &self.manifest.assets {
            self.store
                .upsert_asset(&a.name, &sha_hex(&[&format!("{a:?}")]), now)?;
            match &a.partition {
                Partition::None => {
                    self.store.add_partitions(&a.name, [NO_KEY], now)?;
                }
                Partition::Static { keys } => {
                    self.store.add_partitions(&a.name, keys, now)?;
                }
                Partition::Dynamic { .. } => {}
                Partition::Time { start, .. } => {
                    let first = match self.store.max_key(&a.name)? {
                        Some(k) => parse_date(&k)? + 1,
                        None => parse_date(start)?,
                    };
                    let today = now.div_euclid(86_400);
                    if first <= today {
                        self.store
                            .add_partitions(&a.name, (first..=today).map(date_key), now)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Classify every partition of every asset, in dependency order.
    pub fn evaluate(&self, now: i64) -> Result<Vec<Option<AssetEval>>> {
        let order = self.manifest.topo()?;
        let mut evals: Vec<Option<AssetEval>> =
            (0..self.manifest.assets.len()).map(|_| None).collect();
        for i in order {
            // Plain item pools live in the index, not in an evaluation.
            if self.is_indexed(i) {
                continue;
            }
            let e = self.eval_asset(i, now, &evals)?;
            evals[i] = Some(e);
        }
        Ok(evals)
    }

    /// An asset that is a plain pool of comparable items (no dependencies,
    /// nothing depends on it) is held in the persistent index.
    pub fn is_indexed(&self, i: usize) -> bool {
        let a = &self.manifest.assets[i];
        a.deps.is_empty()
            && !self
                .manifest
                .assets
                .iter()
                .any(|b| b.deps.iter().any(|d| d.asset() == a.name))
    }

    fn lock_index(&self) -> MutexGuard<'_, Option<Index>> {
        self.index.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Build the index of one asset from the store (the cold start).
    fn build_asset_index(&self, i: usize) -> Result<AssetIndex> {
        let a = &self.manifest.assets[i];
        let base = base_hash(a);
        let mut ai = AssetIndex::new(base.clone(), self.store.pid_end(&a.name)?);
        self.store.for_each_partition(&a.name, |r| {
            let desired = sha_hex(&[&base, &r.key]);
            ai.load(&r, &desired);
            Ok(())
        })?;
        Ok(ai)
    }

    /// Make the index current: build it on first use, rebuild what an outside
    /// writer or a wholesale change (backfill) invalidated. Commits made by
    /// the engine itself keep it current without this.
    fn ensure_index(&self, slot: &mut Option<Index>) -> Result<()> {
        let gens = self.store.gens();
        let dv = self.store.data_version()?;
        let n = self.manifest.assets.len();
        let stale = match slot {
            None => true,
            Some(ix) => ix.seen != gens || ix.data_version != dv || ix.assets.len() != n,
        };
        if stale {
            let mut assets = Vec::with_capacity(n);
            for i in 0..n {
                assets.push(if self.is_indexed(i) {
                    Some(self.build_asset_index(i)?)
                } else {
                    None
                });
            }
            let mut ix = Index {
                assets,
                pooled: LifeStats::default(),
                seen: gens,
                data_version: dv,
            };
            ix.repool();
            *slot = Some(ix);
            return Ok(());
        }
        let Some(ix) = slot.as_mut() else {
            return Ok(());
        };
        let mut changed = false;
        for i in 0..n {
            let base = base_hash(&self.manifest.assets[i]);
            if ix.assets[i].as_ref().is_some_and(|a| a.base != base) {
                ix.assets[i] = Some(self.build_asset_index(i)?);
                changed = true;
            }
        }
        if changed {
            ix.repool();
        }
        Ok(())
    }

    /// The fitted lifetime of an indexed asset (diagnostics, tests).
    pub fn life_table(&self, asset: &str) -> Result<Option<LifeTable>> {
        let mut g = self.lock_index();
        self.ensure_index(&mut g)?;
        let ix = g.as_ref().expect("index built");
        let Some(i) = self.manifest.assets.iter().position(|a| a.name == asset) else {
            return Ok(None);
        };
        let prior = planner::prior_hazards(&self.manifest.scheduler);
        Ok(ix.assets[i]
            .as_ref()
            .map(|a| LifeTable::fit(&self.manifest.scheduler, &prior, &ix.pooled, &a.life)))
    }

    /// Bytes held by the item records of the index (diagnostics).
    pub fn index_bytes(&self) -> usize {
        self.lock_index().as_ref().map_or(0, Index::item_bytes)
    }

    /// Build or refresh the index now (cold start; a plan does it on demand).
    pub fn warm_index(&self) -> Result<()> {
        let mut g = self.lock_index();
        self.ensure_index(&mut g)
    }

    /// Apply a committed change to the index when it was in step with the
    /// store before the change; otherwise leave it to be rebuilt.
    fn ix_apply(&mut self, before: crate::store::Gens, f: impl FnOnce(&mut Index)) {
        let after = self.store.gens();
        let g = self.index.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Some(ix) = g.as_mut()
            && ix.seen == before
        {
            f(ix);
            ix.seen = after;
        }
    }

    fn eval_asset(&self, i: usize, now: i64, evals: &[Option<AssetEval>]) -> Result<AssetEval> {
        let a: &Asset = &self.manifest.assets[i];
        let deps = self.manifest.resolved_deps(i);
        let base = base_hash(a);
        let n_rows = self.store.count_partitions(&a.name)?;
        let mut parts = Vec::with_capacity(n_rows);
        let mut agg = sha2::Sha256::default();
        let mut pending = 0;
        // Downstream assets need this asset's per-key hashes and aggregate; a leaf
        // asset (the common big pool) keeps neither, which saves ~150 B per item.
        let has_dependents = self
            .manifest
            .assets
            .iter()
            .any(|b| b.deps.iter().any(|d| d.asset() == a.name));
        let mut by_key = HashMap::with_capacity(if has_dependents { n_rows } else { 0 });
        let has_group_dependents = self.manifest.assets.iter().enumerate().any(|(j, _)| {
            self.manifest
                .resolved_deps(j)
                .iter()
                .any(|d| d.asset == i && d.mode == DepMode::SameGroup)
        });
        let mut group_of: HashMap<String, String> = HashMap::new();
        let mut gstate: HashMap<String, (sha2::Sha256, usize)> = HashMap::new();
        let mut group = GroupRate::default();
        let mut recheck = Vec::new();
        self.store.for_each_partition(&a.name, |r| {
            if let (Some(first), Some(at)) = (r.first_at, r.materialized_at) {
                group.changes += r.chg as f64;
                group.exposure_days += (at - first).max(0) as f64 / SECS_PER_DAY;
            }
            let gname: Option<String> =
                has_group_dependents.then(|| r.group_key.clone().unwrap_or_else(|| r.key.clone()));
            if let Some(g) = &gname {
                group_of.insert(r.key.clone(), g.clone());
            }
            let mut gnote = |pending: bool, hash: Option<&str>| {
                if let Some(g) = &gname {
                    let e = gstate.entry(g.clone()).or_default();
                    note(&mut e.0, &r.key, hash);
                    e.1 += pending as usize;
                }
            };
            if r.gone_at.is_some() {
                gnote(false, r.output_hash.as_deref());
                // Settled for good: keeps its history, is never scheduled.
                if has_dependents {
                    note(&mut agg, &r.key, r.output_hash.as_deref());
                    by_key.insert(r.key.clone(), parts.len());
                }
                parts.push(PartEval {
                    key: r.key,
                    status: Status::Gone,
                    fingerprint: String::new(),
                    hash: if has_dependents { r.output_hash } else { None },
                    attempt: 1,
                });
                return Ok(());
            }
            let mut blocked = false;
            let mut up_refused = false;
            let mut inputs: Vec<&str> = vec![&base, &r.key];
            for d in &deps {
                let up = evals[d.asset].as_ref().expect("topological order");
                let up_name = self.manifest.assets[d.asset].name.as_str();
                match d.mode {
                    DepMode::SameKey => match up.by_key.get(&r.key).map(|&j| &up.parts[j]) {
                        Some(p)
                            if matches!(p.status, Status::Refused | Status::UpstreamRefused) =>
                        {
                            up_refused = true;
                        }
                        Some(p) if !p.status.pending() && p.hash.is_some() => {
                            inputs.push(up_name);
                            inputs.push(p.hash.as_deref().unwrap_or(""));
                        }
                        _ => blocked = true,
                    },
                    DepMode::All => {
                        if up.pending > 0 {
                            blocked = true;
                        }
                        inputs.push(up_name);
                        inputs.push(&up.agg);
                    }
                    DepMode::OrderOnly => {
                        if up.pending > 0 {
                            blocked = true;
                        }
                    }
                    DepMode::SameGroup => match up.by_key.get(&r.key).map(|&j| &up.parts[j]) {
                        Some(p)
                            if matches!(p.status, Status::Refused | Status::UpstreamRefused) =>
                        {
                            up_refused = true;
                        }
                        Some(_) => {
                            let ga = up.group_of.get(&r.key).and_then(|g| up.groups.get(g));
                            match ga {
                                Some(ga) if ga.pending == 0 => {
                                    inputs.push(up_name);
                                    inputs.push("group");
                                    inputs.push(&ga.hash);
                                }
                                _ => blocked = true,
                            }
                        }
                        None => blocked = true,
                    },
                }
            }
            let status = if up_refused {
                Status::UpstreamRefused
            } else if blocked {
                Status::Blocked
            } else if r.next_attempt_at > now && (r.attempts > 0 || r.parked) {
                if r.parked {
                    Status::Failed
                } else {
                    Status::Backoff
                }
            } else {
                let desired = sha_hex(&inputs);
                let status = match &r.fingerprint {
                    None => Status::Never,
                    Some(f) if *f != desired => Status::StaleFingerprint,
                    Some(_) if r.forced => Status::StaleForced,
                    Some(_) if r.refused.is_some() => Status::Refused,
                    Some(_) => match (a.safety_floor, r.materialized_at) {
                        (Some(floor), Some(at)) if at + floor <= now => Status::StaleFloor,
                        _ => Status::Fresh,
                    },
                };
                if status.runnable() {
                    parts.push(PartEval {
                        key: r.key.clone(),
                        status,
                        fingerprint: desired,
                        hash: if has_dependents {
                            r.output_hash.clone()
                        } else {
                            None
                        },
                        attempt: r.attempts + 1,
                    });
                    gnote(true, r.output_hash.as_deref());
                    if has_dependents {
                        note(&mut agg, &r.key, r.output_hash.as_deref());
                        by_key.insert(r.key, parts.len() - 1);
                    }
                    pending += 1;
                    return Ok(());
                }
                status
            };
            if status.pending() {
                pending += 1;
            }
            gnote(status.pending(), r.output_hash.as_deref());
            if has_dependents {
                note(&mut agg, &r.key, r.output_hash.as_deref());
            }
            if status == Status::Fresh
                && a.observes
                && let Some(at) = r.materialized_at
            {
                recheck.push(ItemObs {
                    part: parts.len() as u32,
                    confirmed_at: at,
                    first_at: r.first_at.unwrap_or(at),
                    changes: r.chg,
                });
            }
            parts.push(PartEval {
                key: r.key.clone(),
                status,
                fingerprint: String::new(),
                hash: if has_dependents {
                    r.output_hash.clone()
                } else {
                    None
                },
                attempt: r.attempts + 1,
            });
            if has_dependents {
                by_key.insert(r.key, parts.len() - 1);
            }
            Ok(())
        })?;
        use sha2::Digest;
        Ok(AssetEval {
            parts,
            by_key,
            agg: crate::util::hex(&agg.finalize()),
            pending,
            group,
            recheck,
            group_of,
            groups: gstate
                .into_iter()
                .map(|(g, (h, pending))| {
                    (
                        g,
                        GroupAgg {
                            hash: crate::util::hex(&h.finalize()),
                            pending,
                        },
                    )
                })
                .collect(),
        })
    }

    /// Measured processing capacity per day, in items: the configured
    /// `items_per_day`, else the runs finished in the last 24 hours (never
    /// below one batch).
    fn capacity_per_day(&self, now: i64) -> Result<f64> {
        if let Some(c) = self.manifest.capacity.items_per_day {
            return Ok(c);
        }
        let done = self.store.runs_finished_since(now - 86_400)? as f64;
        Ok(done.max(self.manifest.settings.batch_size as f64))
    }

    /// What to do next (dry): at most `limit` items, the best expected gain
    /// per measured cost first (see `scheduler`), within the remaining unit
    /// limits of the capped resources; `exclude` skips what this pass already
    /// did. Building a missing or stale item competes with re-checking a
    /// valid one and with discovering new keys on one scale.
    pub fn plan(
        &self,
        now: i64,
        limit: usize,
        exclude: &HashSet<(String, String)>,
    ) -> Result<Plan> {
        let mut done = Done::default();
        for (asset, key) in exclude {
            let pos = self.manifest.assets.iter().position(|a| a.name == *asset);
            match pos {
                Some(i) if self.is_indexed(i) && key != DISCOVER_KEY => {
                    if let Some(pid) = self.store.pid_of(asset, key)? {
                        done.slots.entry(i).or_default().insert(pid);
                    }
                }
                _ => {
                    done.keys
                        .entry(asset.clone())
                        .or_default()
                        .insert(key.clone());
                }
            }
        }
        self.plan_done(now, limit, &done)
    }

    /// [`Engine::plan`] with the pass's own record of what it did.
    pub fn plan_done(&self, now: i64, limit: usize, done: &Done) -> Result<Plan> {
        let mut guard = self.lock_index();
        self.ensure_index(&mut guard)?;
        let ix = guard.as_ref().expect("index built");
        let evals = self.evaluate(now)?;
        let cfg = &self.manifest.scheduler;
        let mut smp = self.sampler.lock().unwrap_or_else(|e| e.into_inner());
        let mut plan = Plan::default();
        let stats = self.store.load_action_stats()?;
        // Resource table: index + 1 is the id carried by candidates.
        let mut res_names: Vec<&str> = self
            .manifest
            .capacity
            .units_per_day
            .keys()
            .map(String::as_str)
            .collect();
        res_names.sort_unstable();
        let day = now.div_euclid(86_400);
        let mut units_left = Vec::with_capacity(res_names.len());
        for r in &res_names {
            let cap = self.manifest.units_cap(r).unwrap_or(0);
            units_left.push((cap - self.store.budget_used(r, day)?) as f64);
        }
        let capped = !res_names.is_empty();
        let known: usize = (0..self.manifest.assets.len())
            .map(|i| match (&ix.assets[i], &evals[i]) {
                (Some(a), _) => a.live,
                (None, Some(e)) => e.parts.len(),
                _ => 0,
            })
            .sum::<usize>()
            .max(1);
        let cap_day = self.capacity_per_day(now)?;
        let horizon = planner::horizon_days(cfg, known, cap_day);
        plan.horizon_days = horizon;
        let time_cap = self.manifest.settings.max_concurrency.max(1) as f64 * SECS_PER_DAY;
        let gate = Gate::sample(&self.manifest.idle, self.pressure.as_ref());
        let prior = planner::prior_hazards(cfg);

        // Cost of an asset's action: measured (EMA) or the neutral prior.
        let cost_for = |asset: &str, kind: &str| -> (f64, f32, u16, bool) {
            match stats.get(&(asset.to_string(), kind.to_string())) {
                Some(s) => {
                    let rid = s
                        .resource
                        .as_deref()
                        .and_then(|r| res_names.iter().position(|n| *n == r))
                        .map_or(0, |i| i as u16 + 1);
                    let cap = s
                        .resource
                        .as_deref()
                        .and_then(|r| self.manifest.units_cap(r));
                    (
                        planner::cost_of(s.ema_secs, s.ema_units, time_cap, cap.map(|c| c as f64)),
                        s.ema_units as f32,
                        rid,
                        false,
                    )
                }
                None => (
                    planner::cost_of(cfg.prior_cost_secs, cfg.prior_cost_units, time_cap, None),
                    0.0,
                    0,
                    capped,
                ),
            }
        };

        // Candidates of one resource class compete in one bounded set: at most
        // `limit` of them can be picked, whatever their number.
        let mut classes: Vec<TopK> = (0..=res_names.len()).map(|_| TopK::new(limit)).collect();
        let mut extra: Vec<Scored> = Vec::new();
        let mut unmeasured = vec![false; self.manifest.assets.len()];
        let mut waiting: Vec<String> = Vec::new();
        let id_of = |asset: usize, slot: u32| ((asset as u64) << 32) | slot as u64;
        for (i, a) in self.manifest.assets.iter().enumerate() {
            let skip = done.keys.get(a.name.as_str());
            let (cost, units, rid, unmeas) = cost_for(&a.name, "run");
            unmeasured[i] = unmeas;
            let gate_ok = match a.need {
                None => true,
                Some(n) => {
                    let since = self.store.job_wait_since(&a.name)?.unwrap_or(now);
                    gate.admit(n, (now - since).max(0) as f64)
                }
            };
            // The group's change rate and lifetime, as a draw (Thompson).
            let group = match (&ix.assets[i], &evals[i]) {
                (Some(ai), _) => ai.rate,
                (None, Some(e)) => e.group,
                _ => GroupRate::default(),
            };
            let lam_s = smp.draw(planner::group_posterior(cfg, &group));
            let table = match &ix.assets[i] {
                Some(ai) => LifeTable::fit(cfg, &prior, &ix.pooled, &ai.life),
                None => LifeTable::fit(cfg, &prior, &ix.pooled, &LifeStats::default()),
            };
            let value = table.build_value(horizon, lam_s);
            let k_item = cfg.item_strength_days.max(1e-9);
            let ka = k_item * lam_s;

            if let Some(ai) = &ix.assets[i] {
                // Indexed pool: one pass over a dense array.
                let mut local = unmeas.then(|| TopK::new(1));
                let target = if local.is_some() {
                    None
                } else {
                    Some(rid as usize)
                };
                let mut thr = match &local {
                    Some(l) => l.threshold(),
                    None => classes[rid as usize].threshold(),
                };
                let build_score = value / cost;
                let floor = a.safety_floor;
                let observes = a.observes;
                let now_u = now.max(0) as u64;
                for (slot, it) in ai.items.iter().enumerate() {
                    let cls = it.flags & index::CLASS_MASK;
                    if cls >= index::GONE {
                        continue;
                    }
                    if it.flags & index::HOLD != 0 && it.until as u64 > now_u {
                        continue;
                    }
                    let mut build = cls != index::VALID;
                    if !build && let Some(f) = floor {
                        build = it.conf as i64 + f <= now;
                    }
                    let (gain, score, required) = if build {
                        if done.has_slot(i, slot as u32) {
                            continue;
                        }
                        plan.runnable_total += 1;
                        if !gate_ok {
                            plan.idle_held += 1;
                            if !waiting.contains(&a.name) {
                                waiting.push(a.name.clone());
                            }
                            continue;
                        }
                        (value, build_score, true)
                    } else if observes {
                        let age = (it.conf.saturating_sub(it.born)) as f64 / SECS_PER_DAY;
                        let obs_days = (it.conf.saturating_sub(it.first)) as f64 / SECS_PER_DAY;
                        let dt = (now_u.saturating_sub(it.conf as u64)) as f64 / SECS_PER_DAY;
                        let lam = (ka + it.chg as f64) / (k_item + obs_days);
                        let g = planner::recheck_gain_aged(&table, lam, age, dt, horizon);
                        (g, g / cost, false)
                    } else {
                        continue;
                    };
                    if score > thr {
                        if !required && done.has_slot(i, slot as u32) {
                            continue;
                        }
                        let e = Entry {
                            score,
                            s: Scored {
                                id: id_of(i, slot as u32),
                                gain,
                                cost,
                                required,
                                group: i as u16,
                                resource: rid,
                                units,
                            },
                        };
                        match (&mut local, target) {
                            (Some(l), _) => {
                                l.push(e);
                                thr = l.threshold();
                            }
                            (None, Some(t)) => {
                                classes[t].push(e);
                                thr = classes[t].threshold();
                            }
                            _ => {}
                        }
                    }
                }
                if let Some(l) = local {
                    for Reverse(e) in l.heap {
                        classes[rid as usize].push(e);
                    }
                }
            } else if let Some(e) = &evals[i] {
                // Pool with dependencies or dependents: evaluated per pass.
                let gp = planner::group_posterior(cfg, &e.group);
                for (pi, p) in e.parts.iter().enumerate() {
                    if !p.status.runnable() || skip.is_some_and(|s| s.contains(p.key.as_str())) {
                        continue;
                    }
                    plan.runnable_total += 1;
                    if !gate_ok {
                        plan.idle_held += 1;
                        if !waiting.contains(&a.name) {
                            waiting.push(a.name.clone());
                        }
                        continue;
                    }
                    extra.push(Scored {
                        id: id_of(i, pi as u32),
                        gain: planner::build_gain(lam_s.max(1e-6), horizon),
                        cost,
                        required: true,
                        group: i as u16,
                        resource: rid,
                        units,
                    });
                }
                for it in &e.recheck {
                    let p = &e.parts[it.part as usize];
                    if skip.is_some_and(|s| s.contains(p.key.as_str())) {
                        continue;
                    }
                    let post = planner::item_posterior(
                        cfg,
                        planner::Gamma {
                            alpha: gp.alpha,
                            beta: gp.beta,
                        },
                        it.changes as f64,
                        (it.confirmed_at - it.first_at) as f64 / SECS_PER_DAY,
                    );
                    let dt = (now - it.confirmed_at) as f64 / SECS_PER_DAY;
                    extra.push(Scored {
                        id: id_of(i, it.part),
                        gain: planner::recheck_gain(post.mean().max(1e-6), dt, horizon),
                        cost,
                        required: false,
                        group: i as u16,
                        resource: rid,
                        units,
                    });
                }
            }
            // Discovery: the expected number of new items accumulated since the last one.
            if a.discover.is_some() && !skip.is_some_and(|s| s.contains(DISCOVER_KEY)) {
                let st = stats.get(&(a.name.clone(), "discover".to_string()));
                let (found, observed_days, dt, cap) =
                    match st.and_then(|s| Some((s, s.first_at?, s.last_at?))) {
                        Some((s, first, last)) => (
                            s.found as f64,
                            (last - first) as f64 / SECS_PER_DAY,
                            (now - last) as f64 / SECS_PER_DAY,
                            s.max_found.max(1) as f64 + 1.0,
                        ),
                        None => (0.0, 0.0, 1.0, cfg.prior_discover_cap),
                    };
                let yield_rate = planner::discover_posterior(cfg, found, observed_days);
                let (dcost, dunits, drid, dunmeas) = cost_for(&a.name, "discover");
                let k_hat = planner::expected_new(smp.draw(yield_rate), dt, cap);
                extra.push(Scored {
                    id: id_of(i, u32::MAX),
                    gain: k_hat * value,
                    cost: dcost,
                    required: false,
                    group: i as u16,
                    resource: drid,
                    units: dunits,
                });
                unmeasured[i] |= dunmeas;
            }
        }
        plan.jobs_waiting = waiting;
        let mut cands: Vec<Scored> = extra;
        for c in classes {
            cands.extend(c.heap.into_iter().map(|Reverse(e)| e.s));
        }
        let mut cap = BatchCapacity {
            max_items: limit,
            units_left,
            unmeasured,
        };
        let sel = planner::select(cfg, cands, &mut cap);
        plan.capacity_held = sel.held;
        for (id, score) in sel.ids.into_iter().zip(sel.scores) {
            let (ai_idx, slot) = ((id >> 32) as usize, (id & 0xFFFF_FFFF) as u32);
            let a = &self.manifest.assets[ai_idx];
            if slot == u32::MAX {
                plan.items.push(Planned {
                    asset: a.name.clone(),
                    key: DISCOVER_KEY.to_string(),
                    fingerprint: String::new(),
                    attempt: 1,
                    reason: Status::Fresh,
                    action: Action::Discover,
                    score,
                    asset_idx: ai_idx,
                    slot,
                });
                continue;
            }
            if let Some(idx) = &ix.assets[ai_idx] {
                let it = idx.items[slot as usize];
                let key = self
                    .store
                    .key_of(&a.name, slot)?
                    .ok_or_else(|| anyhow::anyhow!("index slot {slot} of {} has no row", a.name))?;
                // A re-check re-runs the stored build (same inputs); a build uses
                // the desired fingerprint. Both are `hash(base, key)` here.
                let fp = sha_hex(&[&idx.base, &key]);
                let cls = it.flags & index::CLASS_MASK;
                let (action, reason) = match cls {
                    index::VALID if a.safety_floor.is_some_and(|f| it.conf as i64 + f <= now) => {
                        (Action::Build, Status::StaleFloor)
                    }
                    index::VALID => (Action::Recheck, Status::Fresh),
                    index::NEVER => (Action::Build, Status::Never),
                    index::STALE => (Action::Build, Status::StaleFingerprint),
                    _ => (Action::Build, Status::StaleForced),
                };
                plan.items.push(Planned {
                    asset: a.name.clone(),
                    key,
                    fingerprint: fp,
                    attempt: it.attempts as u32 + 1,
                    reason,
                    action,
                    score,
                    asset_idx: ai_idx,
                    slot,
                });
            } else {
                let e = evals[ai_idx].as_ref().expect("evaluated");
                let p = &e.parts[slot as usize];
                let is_build = p.status.runnable();
                let fp = if is_build {
                    p.fingerprint.clone()
                } else {
                    // A re-check re-runs the stored build: same inputs.
                    self.store.fingerprint(&a.name, &p.key)?.unwrap_or_default()
                };
                plan.items.push(Planned {
                    asset: a.name.clone(),
                    key: p.key.clone(),
                    fingerprint: fp,
                    attempt: p.attempt,
                    reason: p.status,
                    action: if is_build {
                        Action::Build
                    } else {
                        Action::Recheck
                    },
                    score,
                    asset_idx: ai_idx,
                    slot,
                });
            }
        }
        Ok(plan)
    }

    pub fn status(&self, now: i64) -> Result<Vec<AssetStatus>> {
        let evals = self.evaluate(now)?;
        let mut guard = self.lock_index();
        self.ensure_index(&mut guard)?;
        let ix = guard.as_ref().expect("index built");
        let mut out = Vec::new();
        for (i, a) in self.manifest.assets.iter().enumerate() {
            let mut s = AssetStatus {
                asset: a.name.clone(),
                ..Default::default()
            };
            if let Some(ai) = &ix.assets[i] {
                let c = ai.counts(now);
                s.partitions = ai
                    .items
                    .iter()
                    .filter(|t| t.class() != index::ABSENT)
                    .count();
                s.fresh = c.fresh;
                s.stale = c.stale;
                s.never = c.never;
                s.backoff = c.backoff;
                s.failed = c.failed;
                s.gone = c.gone;
                s.refused = c.refused;
                out.push(s);
                continue;
            }
            for p in &evals[i].as_ref().expect("evaluated").parts {
                s.partitions += 1;
                match p.status {
                    Status::Fresh => s.fresh += 1,
                    Status::Never => s.never += 1,
                    Status::Backoff => s.backoff += 1,
                    Status::Failed => s.failed += 1,
                    Status::Blocked => s.blocked += 1,
                    Status::Gone => s.gone += 1,
                    Status::Refused => s.refused += 1,
                    Status::UpstreamRefused => s.upstream_refused += 1,
                    _ => s.stale += 1,
                }
            }
            out.push(s);
        }
        Ok(out)
    }

    /// One reconcile pass: repeat plan + bounded execution until nothing is
    /// worth doing, the pass cap (this pass's capacity) is hit, or the unit
    /// limits stop everything.
    pub fn run_once(&mut self, runner: &dyn StepRunner) -> Result<Summary> {
        let now = self.now();
        self.store.recover(now)?;
        self.sync()?;
        let st = self.manifest.settings.clone();
        let mut sum = Summary::default();
        let mut done = Done::default();
        while sum.planned < st.max_runs_per_pass {
            let limit = st.batch_size.min(st.max_runs_per_pass - sum.planned).max(1);
            let plan = self.plan_done(self.now(), limit, &done)?;
            sum.capacity_held = plan.capacity_held;
            sum.idle_held = plan.idle_held;
            for j in &plan.jobs_waiting {
                self.store.mark_job_waiting(j, self.now())?;
            }
            if plan.items.is_empty() {
                break;
            }
            sum.batches += 1;
            sum.planned += plan.items.len();
            for p in &plan.items {
                let indexed = self.is_indexed(p.asset_idx);
                done.add(p, indexed);
            }
            self.execute(runner, plan.items, &mut sum)?;
        }
        Ok(sum)
    }

    /// Execute planned items now, at the engine clock. For a dispatcher that
    /// applies its own constraints (politeness, leases) between `plan` and the
    /// run and so executes only what it could start.
    pub fn execute_plan(
        &mut self,
        runner: &dyn StepRunner,
        items: Vec<Planned>,
    ) -> Result<Summary> {
        let mut sum = Summary {
            planned: items.len(),
            ..Default::default()
        };
        if !items.is_empty() {
            sum.batches = 1;
            self.execute(runner, items, &mut sum)?;
        }
        Ok(sum)
    }

    fn execute(
        &mut self,
        runner: &dyn StepRunner,
        items: Vec<Planned>,
        sum: &mut Summary,
    ) -> Result<()> {
        let now = self.now();
        let ids = self.store.begin_runs(
            &items
                .iter()
                .map(|p| (p.asset.as_str(), p.key.as_str(), p.attempt))
                .collect::<Vec<_>>(),
            now,
        )?;
        let st = self.manifest.settings.clone();
        let mut tasks = Vec::with_capacity(items.len());
        for (p, id) in items.iter().zip(&ids) {
            let a = self
                .manifest
                .asset(&p.asset)
                .expect("planned asset exists")
                .clone();
            let discover = p.action == Action::Discover;
            let step = if discover {
                a.discover.clone().expect("discover step")
            } else {
                a.step.clone()
            };
            tasks.push(StepTask {
                asset: p.asset.clone(),
                partition: p.key.clone(),
                fingerprint: p.fingerprint.clone(),
                attempt: p.attempt,
                command: step.command,
                args: step.args,
                timeout_secs: a.timeout.unwrap_or(st.step_timeout),
                discover,
            });
            if !discover {
                self.emit(Event::Start, *id, &a, &p.key, None, now)?;
            }
        }
        // Call units: the items of a batch asset (build or re-check) on their
        // first attempt form one unit per asset; every other item is a unit of
        // one. An item on a retry goes into a call of its own (still through
        // `run_batch`), so the one item that breaks a whole call is isolated
        // and cannot park its batch-mates.
        let mut units: Vec<Vec<usize>> = Vec::new();
        let mut batch_unit: HashMap<&str, usize> = HashMap::new();
        for (i, p) in items.iter().enumerate() {
            let batched = p.action != Action::Discover
                && self.manifest.asset(&p.asset).is_some_and(|a| a.step.batch);
            if batched && p.attempt <= 1 {
                match batch_unit.get(p.asset.as_str()) {
                    Some(&u) => units[u].push(i),
                    None => {
                        batch_unit.insert(p.asset.as_str(), units.len());
                        units.push(vec![i]);
                    }
                }
            } else {
                units.push(vec![i]);
            }
        }
        let is_batch: Vec<bool> = units
            .iter()
            .map(|u| {
                let p = &items[u[0]];
                p.action != Action::Discover
                    && self.manifest.asset(&p.asset).is_some_and(|a| a.step.batch)
            })
            .collect();
        if units.len() == 1 && !is_batch[0] {
            // One task: no worker thread.
            let t0 = std::time::Instant::now();
            let res = runner.run(&tasks[0]);
            let secs = t0.elapsed().as_secs_f64();
            return self.settle(&items[0], ids[0], res, secs, sum);
        }
        let queue = Mutex::new((0..units.len()).collect::<VecDeque<_>>());
        let (tx, rx) = mpsc::channel();
        let workers = st.max_concurrency.clamp(1, units.len().max(1));
        let (queue, tasks_ref, units_ref, batch_ref) = (&queue, &tasks, &units, &is_batch);
        std::thread::scope(|sc| -> Result<()> {
            for _ in 0..workers {
                let tx = tx.clone();
                sc.spawn(move || {
                    loop {
                        let next = queue.lock().ok().and_then(|mut q| q.pop_front());
                        let Some(u) = next else { break };
                        let t0 = std::time::Instant::now();
                        let done = if batch_ref[u] {
                            let ts: Vec<StepTask> =
                                units_ref[u].iter().map(|&i| tasks_ref[i].clone()).collect();
                            UnitDone::Batch(runner.run_batch(&ts))
                        } else {
                            UnitDone::One(runner.run(&tasks_ref[units_ref[u][0]]))
                        };
                        if tx.send((u, done, t0.elapsed().as_secs_f64())).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(tx);
            for (u, done, secs) in rx {
                let idx = &units[u];
                match done {
                    UnitDone::One(res) => {
                        self.settle(&items[idx[0]], ids[idx[0]], res, secs, sum)?;
                    }
                    UnitDone::Batch(res) => {
                        let n = idx.len();
                        let each = secs / n as f64;
                        let outs: Vec<Result<StepOutput, StepFailure>> = match res {
                            Ok(v) if v.len() == n => v,
                            Ok(v) => {
                                let e = format!(
                                    "batch call returned {} results for {n} tasks",
                                    v.len()
                                );
                                (0..n).map(|_| Err(StepFailure::new(e.clone()))).collect()
                            }
                            Err(f) => {
                                // The whole call failed: every item carries the
                                // error and an even share of the spend.
                                let (q, rem) = (f.cost_units / n as i64, f.cost_units % n as i64);
                                (0..n)
                                    .map(|k| {
                                        Err(StepFailure {
                                            error: f.error.clone(),
                                            cost_units: q + if k == 0 { rem } else { 0 },
                                            resource: f.resource.clone(),
                                        })
                                    })
                                    .collect()
                            }
                        };
                        for (&i, r) in idx.iter().zip(outs) {
                            self.settle(&items[i], ids[i], r, each, sum)?;
                        }
                    }
                }
            }
            Ok(())
        })
    }

    /// Commit the outcome of one step and keep the index in step.
    fn settle(
        &mut self,
        p: &Planned,
        id: i64,
        res: Result<StepOutput, StepFailure>,
        secs: f64,
        sum: &mut Summary,
    ) -> Result<()> {
        let st = self.manifest.settings.clone();
        let a = self
            .manifest
            .asset(&p.asset)
            .expect("planned asset exists")
            .clone();
        let now = self.now();
        let discover = p.action == Action::Discover;
        let kind = if discover { "discover" } else { "run" };
        let cfg = self.manifest.scheduler.clone();
        let g0 = self.store.gens();
        let secs_of = |cost_secs: Option<f64>| cost_secs.unwrap_or(secs);
        // A refusal needs a well-formed code and has no meaning for discovery.
        let res = match res {
            Ok(o)
                if o.refused
                    .as_deref()
                    .is_some_and(|r| discover || !crate::runner::valid_reason(r)) =>
            {
                Err(StepFailure {
                    error: if discover {
                        "a discovery action cannot refuse".into()
                    } else {
                        "invalid refusal reason".into()
                    },
                    cost_units: o.cost_units,
                    resource: o.resource,
                })
            }
            r => r,
        };
        match res {
            Ok(out) => {
                let spent = out.resource.as_deref().map(|r| (r, out.cost_units));
                let mut found = 0;
                if discover {
                    found = self.store.add_partitions(&p.asset, &out.new_keys, now)?;
                    self.store.commit_discover(id, spent, now)?;
                    sum.discoveries += 1;
                    sum.new_keys += found;
                    sum.ok += 1;
                    if found > 0 {
                        self.ix_apply(g0, |ix| {
                            if let Some(ai) = ix.assets[p.asset_idx].as_mut() {
                                ai.append_new(found);
                            }
                        });
                    }
                } else if let Some(reason) = out.refused.as_deref() {
                    self.store.commit_refused(
                        id,
                        &p.asset,
                        &p.key,
                        &p.fingerprint,
                        reason,
                        spent,
                        now,
                    )?;
                    sum.refused += 1;
                    self.ix_apply(g0, |ix| {
                        if let Some(ai) = ix.assets[p.asset_idx].as_mut() {
                            ai.apply_refused(p.slot);
                        }
                    });
                    self.emit(Event::Complete(0), id, &a, &p.key, None, now)?;
                } else if out.gone {
                    self.store.commit_gone(id, &p.asset, &p.key, spent, now)?;
                    sum.ok += 1;
                    sum.gone += 1;
                    self.ix_apply(g0, |ix| {
                        let Index { assets, pooled, .. } = ix;
                        if let Some(ai) = assets[p.asset_idx].as_mut() {
                            ai.apply_gone(pooled, p.slot, now);
                        }
                    });
                    self.emit(Event::Complete(0), id, &a, &p.key, None, now)?;
                } else {
                    let c = self.store.commit_success(
                        id,
                        &p.asset,
                        &p.key,
                        &p.fingerprint,
                        &out,
                        spent,
                        now,
                    )?;
                    sum.ok += 1;
                    if p.action == Action::Recheck {
                        sum.rechecks += 1;
                    }
                    if c.changed {
                        sum.changed += 1;
                    } else {
                        sum.unchanged += 1;
                    }
                    self.ix_apply(g0, |ix| {
                        let Index { assets, pooled, .. } = ix;
                        if let Some(ai) = assets[p.asset_idx].as_mut() {
                            ai.apply_success(pooled, p.slot, &c, now);
                        }
                    });
                    self.emit(Event::Complete(out.rows), id, &a, &p.key, None, now)?;
                }
                self.store.record_action(
                    &cfg,
                    &p.asset,
                    kind,
                    secs_of(out.cost_secs),
                    out.cost_units as f64,
                    out.resource.as_deref(),
                    found as i64,
                    now,
                )?;
            }
            Err(f) => {
                let spent = f.resource.as_deref().map(|r| (r, f.cost_units));
                if discover {
                    self.store
                        .commit_discover_failure(id, &f.error, spent, now)?;
                } else {
                    let fs = self.store.commit_failure(
                        id,
                        &p.asset,
                        &p.key,
                        &f.error,
                        a.retries,
                        st.backoff_base,
                        st.failure_cooloff,
                        spent,
                        now,
                    )?;
                    self.ix_apply(g0, |ix| {
                        if let Some(ai) = ix.assets[p.asset_idx].as_mut() {
                            ai.apply_failure(p.slot, fs.attempts, fs.next_attempt_at, fs.parked);
                        }
                    });
                }
                self.store.record_action(
                    &cfg,
                    &p.asset,
                    kind,
                    secs,
                    f.cost_units as f64,
                    f.resource.as_deref(),
                    0,
                    now,
                )?;
                sum.failed += 1;
                if !discover {
                    self.emit(Event::Fail, id, &a, &p.key, Some(&f.error), now)?;
                }
            }
        }
        Ok(())
    }

    fn emit(
        &mut self,
        ev: Event,
        run_id: i64,
        a: &Asset,
        key: &str,
        err: Option<&str>,
        now: i64,
    ) -> Result<()> {
        let Some(l) = self.lineage.as_mut() else {
            return Ok(());
        };
        let ds_name = |name: &str, part: &Partition, key: &str| {
            if *part == Partition::None {
                name.to_string()
            } else {
                format!("{name}/{key}")
            }
        };
        let inputs: Vec<Dataset> = self
            .manifest
            .resolved_deps(
                self.manifest
                    .assets
                    .iter()
                    .position(|x| x.name == a.name)
                    .unwrap_or(0),
            )
            .iter()
            .map(|d| {
                let up = &self.manifest.assets[d.asset];
                let name = if d.mode == DepMode::SameKey {
                    ds_name(&up.name, &up.partition, key)
                } else {
                    up.name.clone()
                };
                Dataset { name, rows: None }
            })
            .collect();
        let rows = if let Event::Complete(r) = ev {
            Some(r)
        } else {
            None
        };
        let outputs = [Dataset {
            name: ds_name(&a.name, &a.partition, key),
            rows,
        }];
        let ty = match ev {
            Event::Start => "START",
            Event::Complete(_) => "COMPLETE",
            Event::Fail => "FAIL",
        };
        l.emit(ty, run_id, &a.name, key, &inputs, &outputs, err, now)
    }
}

/// The outcome of one call unit.
enum UnitDone {
    One(Result<StepOutput, StepFailure>),
    Batch(Result<Vec<Result<StepOutput, StepFailure>>, StepFailure>),
}

enum Event {
    Start,
    Complete(i64),
    Fail,
}

fn note(agg: &mut sha2::Sha256, key: &str, hash: Option<&str>) {
    use sha2::Digest;
    if let Some(h) = hash {
        agg.update((key.len() as u64).to_le_bytes());
        agg.update(key.as_bytes());
        agg.update(h.as_bytes());
    }
}
