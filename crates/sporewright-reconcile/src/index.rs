// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! The persistent in-memory item index.
//!
//! SQLite stays the source of truth. For every asset that is a plain pool of
//! comparable items (no dependencies, nothing depends on it) the engine keeps
//! one compact record per item in memory, built once from the store and then
//! updated from commits, so a plan scans a dense array instead of re-reading
//! the state. A record is 16 bytes; the slot of an item is its dense id
//! (`partitions.pid`), so no key string is held: the few picked items are
//! resolved to keys by an indexed lookup.
//!
//! The index also carries the evidence the model fits from, derived from the
//! records alone (so a rebuild and an incremental update agree exactly):
//! the group's change-rate evidence and its lifetime statistics
//! ([`LifeStats`]), plus the pool of all groups.

use crate::store::{Commit, Gens, PartRow};
use sporewright::planner::{GroupRate, LifeStats, SECS_PER_DAY};

/// Item classes (low three bits of `flags`).
pub const VALID: u8 = 0;
pub const NEVER: u8 = 1;
pub const STALE: u8 = 2;
pub const FORCED: u8 = 3;
/// Seen gone: keeps its history, is never scheduled again.
pub const GONE: u8 = 4;
/// The step refused the item for its current fingerprint: not runnable and
/// not pending until the fingerprint changes or the item is backfilled.
pub const REFUSED: u8 = 5;
/// A slot without a row (ids are dense, this is only a guard).
pub const ABSENT: u8 = 7;
pub const CLASS_MASK: u8 = 7;
/// Failed before: waiting until `until` (backoff or cool-off).
pub const HOLD: u8 = 8;
/// Retries exhausted (the wait is the cool-off).
pub const PARKED: u8 = 16;

/// One item. Times are Unix seconds (`u32` reaches 2106).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Item {
    /// First confirmation: when the item came under observation.
    pub first: u32,
    /// Origin of the item's age: its birth when a step reported one, else
    /// the first confirmation.
    pub born: u32,
    /// Last confirmation (alive and built as of then).
    pub conf: u32,
    /// `HOLD`: the next attempt is not before this; `GONE`: when it was seen gone.
    pub until: u32,
    /// Observed content changes (saturating).
    pub chg: u16,
    /// Failed attempts in the current series.
    pub attempts: u8,
    pub flags: u8,
}

impl Item {
    pub const ABSENT: Item = Item {
        first: 0,
        born: 0,
        conf: 0,
        until: 0,
        chg: 0,
        attempts: 0,
        flags: ABSENT,
    };

    pub fn class(&self) -> u8 {
        self.flags & CLASS_MASK
    }
}

fn t32(t: i64) -> u32 {
    t.clamp(0, u32::MAX as i64) as u32
}

/// The record of a stored row, classified against the desired fingerprint.
pub fn item_from(r: &PartRow, desired: &str) -> Item {
    let mut it = Item {
        first: t32(r.first_at.unwrap_or(0)),
        born: t32(r.born_at.or(r.first_at).unwrap_or(0)),
        conf: t32(r.materialized_at.unwrap_or(0)),
        until: 0,
        chg: r.chg.min(u16::MAX as u32) as u16,
        attempts: r.attempts.min(255) as u8,
        flags: VALID,
    };
    if let Some(g) = r.gone_at {
        it.flags = GONE;
        it.until = t32(g);
        return it;
    }
    it.flags = match &r.fingerprint {
        None => NEVER,
        Some(f) if f != desired => STALE,
        Some(_) if r.forced => FORCED,
        Some(_) if r.refused.is_some() => REFUSED,
        Some(_) => VALID,
    };
    if r.attempts > 0 || r.parked {
        it.flags |= HOLD;
        if r.parked {
            it.flags |= PARKED;
        }
        it.until = t32(r.next_attempt_at);
    }
    it
}

/// Counts per asset, for `status`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Counts {
    pub fresh: usize,
    pub stale: usize,
    pub never: usize,
    pub backoff: usize,
    pub failed: usize,
    pub gone: usize,
    pub refused: usize,
}

/// The index of one asset.
#[derive(Debug, Clone)]
pub struct AssetIndex {
    pub items: Vec<Item>,
    /// Fingerprint base the classes were computed against.
    pub base: String,
    pub life: LifeStats,
    pub rate: GroupRate,
    /// Items not gone.
    pub live: usize,
}

impl AssetIndex {
    pub fn new(base: String, slots: usize) -> AssetIndex {
        AssetIndex {
            items: vec![Item::ABSENT; slots],
            base,
            life: LifeStats::default(),
            rate: GroupRate::default(),
            live: 0,
        }
    }

    /// Fold one stored row in (used by the build; the dense id is the slot).
    pub fn load(&mut self, r: &PartRow, desired: &str) {
        let Some(slot) = self.items.get_mut(r.pid as usize) else {
            return;
        };
        let it = item_from(r, desired);
        *slot = it;
        if it.class() != GONE {
            self.live += 1;
        }
        if r.first_at.is_some() && r.materialized_at.is_some() && it.conf >= it.first {
            let obs_days = (it.conf - it.first) as f64 / SECS_PER_DAY;
            // Delayed entry: the item is at risk from the age it had when first seen.
            let entry = it.first.saturating_sub(it.born) as f64 / SECS_PER_DAY;
            let age = entry + obs_days;
            self.rate.changes += r.chg as f64;
            self.rate.exposure_days += obs_days;
            if it.class() == GONE {
                // Death happened between the last confirmation and the sighting.
                let mid = (it.conf as f64 + it.until as f64) / 2.0;
                let age_mid = ((mid - it.first as f64) / SECS_PER_DAY + entry).max(age);
                self.life.add_exposure(entry, age_mid);
                self.life.add_death(age_mid);
            } else {
                self.life.add_exposure(entry, age);
            }
        }
    }

    /// A success was committed for `slot` at `now`.
    pub fn apply_success(&mut self, pooled: &mut LifeStats, slot: u32, c: &Commit, now: i64) {
        let Some(it) = self.items.get_mut(slot as usize) else {
            return;
        };
        let now = t32(now);
        if it.class() == GONE || it.class() == ABSENT {
            return;
        }
        if it.first == 0 {
            it.first = now;
            it.conf = now;
            it.born = c.born_at.map_or(now, t32).min(now);
        } else if now > it.conf {
            let entry = it.first.saturating_sub(it.born) as f64 / SECS_PER_DAY;
            let a0 = entry + (it.conf - it.first) as f64 / SECS_PER_DAY;
            let a1 = entry + (now - it.first) as f64 / SECS_PER_DAY;
            self.life.add_exposure(a0, a1);
            pooled.add_exposure(a0, a1);
            self.rate.exposure_days += a1 - a0;
            it.conf = now;
        }
        if c.world_changed {
            self.rate.changes += 1.0;
            it.chg = it.chg.saturating_add(1);
        }
        it.flags = VALID;
        it.attempts = 0;
        it.until = 0;
    }

    /// A refusal was committed for `slot`: the item rests until its
    /// fingerprint changes. A refusal is no observation of the world, so the
    /// first and last confirmation (and the lifetime evidence) stay where the
    /// last real build left them, exactly as the store keeps them.
    pub fn apply_refused(&mut self, slot: u32) {
        let Some(it) = self.items.get_mut(slot as usize) else {
            return;
        };
        if it.class() == GONE || it.class() == ABSENT {
            return;
        }
        it.flags = REFUSED;
        it.attempts = 0;
        it.until = 0;
    }

    /// A failure was committed: the item waits until `next`.
    pub fn apply_failure(&mut self, slot: u32, attempts: u32, next: i64, parked: bool) {
        let Some(it) = self.items.get_mut(slot as usize) else {
            return;
        };
        if it.class() == GONE || it.class() == ABSENT {
            return;
        }
        it.attempts = attempts.min(255) as u8;
        it.until = t32(next);
        it.flags |= HOLD;
        if parked {
            it.flags |= PARKED;
        } else {
            it.flags &= !PARKED;
        }
    }

    /// The item was seen gone at `now`: its lifetime is an observed death.
    pub fn apply_gone(&mut self, pooled: &mut LifeStats, slot: u32, now: i64) {
        let Some(it) = self.items.get_mut(slot as usize) else {
            return;
        };
        if it.class() == GONE || it.class() == ABSENT {
            return;
        }
        let now = t32(now);
        if it.first != 0 {
            let entry = it.first.saturating_sub(it.born) as f64 / SECS_PER_DAY;
            let age = entry + (it.conf.max(it.first) - it.first) as f64 / SECS_PER_DAY;
            let mid = (it.conf.max(it.first) as f64 + now as f64) / 2.0;
            let age_mid = ((mid - it.first as f64) / SECS_PER_DAY + entry).max(age);
            for l in [&mut self.life, pooled] {
                l.add_exposure(age, age_mid);
                l.add_death(age_mid);
            }
        }
        it.flags = GONE;
        it.until = now;
        self.live = self.live.saturating_sub(1);
    }

    /// `n` new keys were added (ids continue the numbering).
    pub fn append_new(&mut self, n: usize) {
        let never = Item {
            flags: NEVER,
            ..Item::ABSENT
        };
        self.items.extend(std::iter::repeat_n(never, n));
        self.live += n;
    }

    pub fn counts(&self, now: i64) -> Counts {
        let mut c = Counts::default();
        for it in &self.items {
            let held = it.flags & HOLD != 0 && it.until as i64 > now;
            match it.class() {
                GONE => c.gone += 1,
                REFUSED => c.refused += 1,
                ABSENT => {}
                _ if held && it.flags & PARKED != 0 => c.failed += 1,
                _ if held => c.backoff += 1,
                VALID => c.fresh += 1,
                NEVER => c.never += 1,
                _ => c.stale += 1,
            }
        }
        c
    }
}

/// All indexed assets plus the pooled lifetime statistics.
#[derive(Debug)]
pub struct Index {
    /// By manifest position; `None` for assets the index does not hold.
    pub assets: Vec<Option<AssetIndex>>,
    pub pooled: LifeStats,
    /// Store counters and file data version the contents correspond to.
    pub seen: Gens,
    pub data_version: i64,
}

impl Index {
    /// Re-derive the pool from the groups.
    pub fn repool(&mut self) {
        let mut p = LifeStats::default();
        for a in self.assets.iter().flatten() {
            for b in 0..p.dead.len() {
                p.dead[b] += a.life.dead[b];
                p.expo[b] += a.life.expo[b];
            }
        }
        self.pooled = p;
    }

    /// Bytes held by the item records.
    pub fn item_bytes(&self) -> usize {
        self.assets
            .iter()
            .flatten()
            .map(|a| a.items.capacity() * std::mem::size_of::<Item>())
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_is_20_bytes() {
        assert_eq!(std::mem::size_of::<Item>(), 20);
    }

    #[test]
    fn incremental_updates_equal_a_rebuild() {
        let day = 86_400u32;
        let mut ai = AssetIndex::new("b".into(), 3);
        ai.items[0] = Item {
            flags: NEVER,
            ..Item::ABSENT
        };
        ai.items[1] = ai.items[0];
        ai.items[2] = ai.items[0];
        ai.live = 3;
        let mut pooled = LifeStats::default();
        let t0 = 1_700_000_000i64;
        let ok = Commit::default();
        let chg = Commit {
            changed: true,
            reobs: true,
            world_changed: true,
            born_at: None,
        };
        ai.apply_success(&mut pooled, 0, &ok, t0);
        ai.apply_success(&mut pooled, 1, &ok, t0);
        ai.apply_success(&mut pooled, 0, &chg, t0 + 3 * day as i64);
        ai.apply_success(&mut pooled, 0, &ok, t0 + 5 * day as i64);
        ai.apply_gone(&mut pooled, 1, t0 + 4 * day as i64);
        // Built twice, then refused: the refusal keeps the lifetime evidence
        // of the two builds (a rebuild from the store must agree).
        ai.apply_success(&mut pooled, 2, &ok, t0);
        ai.apply_success(&mut pooled, 2, &ok, t0 + day as i64);
        ai.apply_refused(2);
        // The same state as store rows.
        let rows = [
            PartRow {
                key: "a".into(),
                fingerprint: Some("d".into()),
                output_hash: None,
                materialized_at: Some(t0 + 5 * day as i64),
                forced: false,
                attempts: 0,
                next_attempt_at: 0,
                parked: false,
                first_at: Some(t0),
                obs: 2,
                chg: 1,
                pid: 0,
                gone_at: None,
                born_at: None,
                refused: None,
                group_key: None,
            },
            PartRow {
                key: "b".into(),
                fingerprint: Some("d".into()),
                output_hash: None,
                materialized_at: Some(t0),
                forced: false,
                attempts: 0,
                next_attempt_at: 0,
                parked: false,
                first_at: Some(t0),
                obs: 0,
                chg: 0,
                pid: 1,
                gone_at: Some(t0 + 4 * day as i64),
                born_at: None,
                refused: None,
                group_key: None,
            },
            PartRow {
                key: "c".into(),
                fingerprint: Some("d".into()),
                output_hash: None,
                materialized_at: Some(t0 + day as i64),
                forced: false,
                attempts: 0,
                next_attempt_at: 0,
                parked: false,
                first_at: Some(t0),
                obs: 1,
                chg: 0,
                pid: 2,
                gone_at: None,
                born_at: None,
                refused: Some("r".into()),
                group_key: None,
            },
        ];
        let mut rb = AssetIndex::new("b".into(), 3);
        for r in &rows {
            rb.load(r, "d");
        }
        assert_eq!(ai.items, rb.items);
        assert_eq!(ai.items[2].class(), REFUSED);
        assert_eq!(ai.counts(t0).refused, 1);
        assert_eq!(ai.live, rb.live);
        assert!((ai.rate.exposure_days - rb.rate.exposure_days).abs() < 1e-9);
        assert_eq!(ai.rate.changes, rb.rate.changes);
        for b in 0..ai.life.dead.len() {
            assert!((ai.life.dead[b] - rb.life.dead[b]).abs() < 1e-9, "dead {b}");
            assert!((ai.life.expo[b] - rb.life.expo[b]).abs() < 1e-9, "expo {b}");
        }
    }
}
