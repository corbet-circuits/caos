// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! SQLite state (WAL): assets, partitions, materializations, runs, budgets,
//! the transactional outbox and the per-output cursors.

use anyhow::{Result, bail};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS assets(
  name TEXT PRIMARY KEY, spec_hash TEXT NOT NULL, updated_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS partitions(
  asset TEXT NOT NULL, key TEXT NOT NULL,
  fingerprint TEXT, output_hash TEXT, output_uri TEXT, rows INTEGER,
  materialized_at INTEGER,
  forced INTEGER NOT NULL DEFAULT 0,
  attempts INTEGER NOT NULL DEFAULT 0,
  next_attempt_at INTEGER NOT NULL DEFAULT 0,
  parked INTEGER NOT NULL DEFAULT 0,
  last_error TEXT,
  created_at INTEGER NOT NULL,
  first_at INTEGER,
  obs INTEGER NOT NULL DEFAULT 0,
  chg INTEGER NOT NULL DEFAULT 0,
  pid INTEGER,
  gone_at INTEGER,
  born_at INTEGER,
  refused TEXT,
  group_key TEXT,
  PRIMARY KEY(asset, key)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS materializations(
  id INTEGER PRIMARY KEY, asset TEXT NOT NULL, partition_key TEXT NOT NULL,
  fingerprint TEXT NOT NULL, output_uri TEXT, output_hash TEXT NOT NULL,
  rows INTEGER, cost_units INTEGER, changed INTEGER NOT NULL, created_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY, asset TEXT NOT NULL, partition_key TEXT NOT NULL,
  attempt INTEGER NOT NULL, status TEXT NOT NULL, started_at INTEGER NOT NULL,
  finished_at INTEGER, error TEXT);
CREATE TABLE IF NOT EXISTS budgets(
  class TEXT NOT NULL, day INTEGER NOT NULL, used INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(class, day)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS outbox(
  seq INTEGER PRIMARY KEY, change_key TEXT UNIQUE NOT NULL, asset TEXT NOT NULL,
  partition_key TEXT NOT NULL, kind TEXT NOT NULL, payload_json TEXT NOT NULL,
  created_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS cursors(output TEXT PRIMARY KEY, last_seq INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS action_stats(
  asset TEXT NOT NULL, kind TEXT NOT NULL, n INTEGER NOT NULL DEFAULT 0,
  ema_secs REAL NOT NULL, ema_units REAL NOT NULL, resource TEXT,
  found INTEGER NOT NULL DEFAULT 0, first_at INTEGER, last_at INTEGER,
  max_found INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(asset, kind)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS job_wait(asset TEXT PRIMARY KEY, since INTEGER NOT NULL);
";

/// Bumped by every change of the stored state through this handle; the
/// in-memory item index (see `index`) uses them to know what it has seen.
#[derive(Debug, Default)]
struct Counters {
    adds: AtomicU64,
    resets: AtomicU64,
    state: AtomicU64,
}

/// A snapshot of the change counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Gens {
    /// Partitions were added (an index can append).
    pub adds: u64,
    /// Rows were changed wholesale (backfill): an index must rebuild.
    pub resets: u64,
    /// Item state changed (commit of a success, failure or gone).
    pub state: u64,
}

pub struct Store {
    conn: Connection,
    counters: Counters,
}

#[derive(Debug, Clone)]
pub struct PartRow {
    pub key: String,
    pub fingerprint: Option<String>,
    pub output_hash: Option<String>,
    pub materialized_at: Option<i64>,
    pub forced: bool,
    pub attempts: u32,
    pub next_attempt_at: i64,
    pub parked: bool,
    /// First materialization (start of the observation exposure).
    pub first_at: Option<i64>,
    /// Genuine re-observations and the changes among them.
    pub obs: u32,
    pub chg: u32,
    /// Dense per-asset id (0, 1, 2 ... in order of creation): the slot of the
    /// item in the in-memory index and the handle for a key lookup.
    pub pid: u32,
    /// When the item was seen gone (the world removed it); it keeps its row
    /// and history but is never scheduled again.
    pub gone_at: Option<i64>,
    /// When the item came into existence in the world, if a step said so
    /// (a posted date). Its age is counted from here; otherwise from `first_at`.
    pub born_at: Option<i64>,
    /// Reason code of a refusal for the stored fingerprint (see `commit_refused`).
    pub refused: Option<String>,
    /// Group the step reported for the item (see `DepMode::SameGroup`).
    pub group_key: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OutboxRow {
    pub seq: i64,
    pub change_key: String,
    pub asset: String,
    #[serde(rename = "partition")]
    pub partition_key: String,
    pub kind: String,
    pub payload: serde_json::Value,
    pub created_at: i64,
}

/// What a finished, successful step reports (already validated).
#[derive(Debug, Clone, Default)]
pub struct StepOutput {
    /// Seconds the step says the action cost, when wall time is not the cost
    /// (a step that hands the work to a remote worker, a simulated step);
    /// otherwise the engine measures.
    pub cost_secs: Option<f64>,
    pub output_uri: String,
    pub output_hash: String,
    pub rows: i64,
    pub cost_units: i64,
    /// External resource the units were spent against (counted against
    /// `[capacity.units_per_day]`).
    pub resource: Option<String>,
    /// Keys found by a discovery action.
    pub new_keys: Vec<String>,
    /// The step saw that the item no longer exists in the world (status
    /// `gone`). The item stops being scheduled but keeps its history.
    pub gone: bool,
    /// The item's birth in the world, when the step knows it (a posted date).
    /// Lets the lifetime model count age from birth and risk only from the
    /// first sighting (delayed entry), which removes survivorship bias for
    /// items that were already old when first seen.
    pub born_at: Option<i64>,
    /// The step declines to build the item for its current inputs (status
    /// `refused`): a reason code, `[a-z0-9_.:-]{1,64}`. Not a failure, not
    /// retried until the fingerprint changes or the item is backfilled.
    pub refused: Option<String>,
    /// Group the item belongs to, for dependents using `same_group`. A
    /// reported value replaces the stored one; none keeps it.
    pub group: Option<String>,
}

/// The retry state a failure left behind.
#[derive(Debug, Clone, Copy)]
pub struct FailState {
    pub attempts: u32,
    pub next_attempt_at: i64,
    pub parked: bool,
}

/// What a successful commit learned (the evidence the index needs).
#[derive(Debug, Clone, Copy, Default)]
pub struct Commit {
    /// The output hash differs from the stored one (an outbox row was written).
    pub changed: bool,
    /// Same inputs as the stored build: a genuine re-observation.
    pub reobs: bool,
    /// A re-observation whose output differs: the world changed.
    pub world_changed: bool,
    /// The item's birth as stored after this commit (a step's report wins
    /// the first time only).
    pub born_at: Option<i64>,
}

/// Measured cost and yield of one kind of action (`run`, `discover`) of an asset.
#[derive(Debug, Clone)]
pub struct ActionStat {
    pub n: u32,
    pub ema_secs: f64,
    pub ema_units: f64,
    pub resource: Option<String>,
    pub found: i64,
    pub first_at: Option<i64>,
    pub last_at: Option<i64>,
    /// The most new keys one discovery action ever returned.
    pub max_found: i64,
}

impl Store {
    pub fn open(path: &Path) -> Result<Store> {
        let conn = Connection::open(path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        Self::init(conn)
    }

    pub fn open_memory() -> Result<Store> {
        Self::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> Result<Store> {
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "cache_size", -2000)?;
        conn.busy_timeout(std::time::Duration::from_secs(10))?;
        conn.execute_batch(SCHEMA)?;
        migrate(&conn)?;
        Ok(Store {
            conn,
            counters: Counters::default(),
        })
    }

    /// Change counters (see [`Gens`]).
    pub fn gens(&self) -> Gens {
        Gens {
            adds: self.counters.adds.load(Ordering::Relaxed),
            resets: self.counters.resets.load(Ordering::Relaxed),
            state: self.counters.state.load(Ordering::Relaxed),
        }
    }

    /// SQLite's data version: changes when ANOTHER connection (another
    /// process, e.g. the CLI) committed to the file.
    pub fn data_version(&self) -> Result<i64> {
        Ok(self
            .conn
            .query_row("PRAGMA data_version", [], |r| r.get(0))?)
    }

    /// Raw connection (tests install failure triggers through it).
    ///
    /// Taking the raw handle invalidates the in-memory index (the engine cannot
    /// see what is written through it).
    pub fn conn(&self) -> &Connection {
        self.counters.resets.fetch_add(1, Ordering::Relaxed);
        &self.conn
    }

    pub fn upsert_asset(&self, name: &str, spec_hash: &str, now: i64) -> Result<()> {
        self.conn.execute(
            "INSERT INTO assets(name,spec_hash,updated_at) VALUES(?1,?2,?3)
             ON CONFLICT(name) DO UPDATE SET spec_hash=?2, updated_at=?3",
            params![name, spec_hash, now],
        )?;
        Ok(())
    }

    /// Add partition keys in one transaction; returns how many were new.
    pub fn add_partitions<I: IntoIterator<Item = S>, S: AsRef<str>>(
        &mut self,
        asset: &str,
        keys: I,
        now: i64,
    ) -> Result<usize> {
        let tx = self.conn.transaction()?;
        let mut n = 0;
        {
            let mut next: i64 = tx.query_row(
                "SELECT COALESCE(max(pid)+1,0) FROM partitions WHERE asset=?1",
                [asset],
                |r| r.get(0),
            )?;
            let mut st = tx.prepare_cached(
                "INSERT OR IGNORE INTO partitions(asset,key,created_at,pid) VALUES(?1,?2,?3,?4)",
            )?;
            for k in keys {
                let added = st.execute(params![asset, k.as_ref(), now, next])?;
                next += added as i64;
                n += added;
            }
        }
        tx.commit()?;
        if n > 0 {
            self.counters.adds.fetch_add(1, Ordering::Relaxed);
        }
        Ok(n)
    }

    pub fn max_key(&self, asset: &str) -> Result<Option<String>> {
        Ok(self.conn.query_row(
            "SELECT max(key) FROM partitions WHERE asset=?1",
            [asset],
            |r| r.get(0),
        )?)
    }

    pub fn load_partitions(&self, asset: &str) -> Result<Vec<PartRow>> {
        let mut st = self.conn.prepare_cached(
            "SELECT key,fingerprint,output_hash,materialized_at,forced,attempts,next_attempt_at,parked,
                    first_at,obs,chg,pid,gone_at,born_at,refused,group_key
             FROM partitions WHERE asset=?1 ORDER BY key",
        )?;
        let rows = st.query_map([asset], |r| {
            Ok(PartRow {
                key: r.get(0)?,
                fingerprint: r.get(1)?,
                output_hash: r.get(2)?,
                materialized_at: r.get(3)?,
                forced: r.get::<_, i64>(4)? != 0,
                attempts: r.get::<_, i64>(5)? as u32,
                next_attempt_at: r.get(6)?,
                parked: r.get::<_, i64>(7)? != 0,
                first_at: r.get(8)?,
                obs: r.get::<_, i64>(9)? as u32,
                chg: r.get::<_, i64>(10)? as u32,
                pid: r.get::<_, Option<i64>>(11)?.unwrap_or(0) as u32,
                gone_at: r.get(12)?,
                born_at: r.get(13)?,
                refused: r.get(14)?,
                group_key: r.get(15)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Mark partitions with `from <= key <= to` (inclusive, string order) stale.
    pub fn backfill(&self, asset: &str, from: Option<&str>, to: Option<&str>) -> Result<usize> {
        self.counters.resets.fetch_add(1, Ordering::Relaxed);
        Ok(self.conn.execute(
            "UPDATE partitions SET forced=1, next_attempt_at=0, parked=0, attempts=0
             WHERE asset=?1 AND gone_at IS NULL AND key>=COALESCE(?2,key) AND key<=COALESCE(?3,key)",
            params![asset, from, to],
        )?)
    }

    /// Runs left `running` by a crash can never finish: close them.
    pub fn recover(&self, now: i64) -> Result<usize> {
        Ok(self.conn.execute(
            "UPDATE runs SET status='aborted', finished_at=?1, error='process died before commit'
             WHERE status='running'",
            [now],
        )?)
    }

    pub fn begin_runs(&mut self, items: &[(&str, &str, u32)], now: i64) -> Result<Vec<i64>> {
        let tx = self.conn.transaction()?;
        let mut ids = Vec::with_capacity(items.len());
        {
            let mut st = tx.prepare_cached(
                "INSERT INTO runs(asset,partition_key,attempt,status,started_at)
                 VALUES(?1,?2,?3,'running',?4)",
            )?;
            for (a, k, at) in items {
                st.execute(params![a, k, at, now])?;
                ids.push(tx.last_insert_rowid());
            }
        }
        tx.commit()?;
        Ok(ids)
    }

    pub fn budget_used(&self, class: &str, day: i64) -> Result<i64> {
        Ok(self
            .conn
            .query_row(
                "SELECT used FROM budgets WHERE class=?1 AND day=?2",
                params![class, day],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0))
    }

    /// Materialization + early-cutoff check + outbox row + run close + budget,
    /// all in ONE transaction. Returns whether an outbox row (a real change)
    /// was written.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_success(
        &mut self,
        run_id: i64,
        asset: &str,
        key: &str,
        fingerprint: &str,
        out: &StepOutput,
        budget: Option<(&str, i64)>,
        now: i64,
    ) -> Result<Commit> {
        let tx = self.conn.transaction()?;
        let (prev, prev_fp, prev_born): (Option<String>, Option<String>, Option<i64>) = tx
            .query_row(
                "SELECT output_hash, fingerprint, born_at FROM partitions WHERE asset=?1 AND key=?2",
                params![asset, key],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?
            .unwrap_or((None, None, None));
        let born_at = prev_born.or(out.born_at);
        let changed = prev.as_deref() != Some(out.output_hash.as_str());
        // A genuine re-observation: same inputs as the stored build. A
        // different output then means the world changed (rate evidence);
        // a different fingerprint means our own inputs moved (not evidence).
        let reobs = prev_fp.as_deref() == Some(fingerprint) && prev.is_some();
        let world_changed = reobs && changed;
        tx.execute(
            "UPDATE partitions SET fingerprint=?3, output_hash=?4, output_uri=?5, rows=?6,
               materialized_at=?7, forced=0, attempts=0, next_attempt_at=0, parked=0, last_error=NULL,
               first_at=COALESCE(first_at,?7), obs=obs+?8, chg=chg+?9, born_at=?10,
               refused=NULL, group_key=COALESCE(?11,group_key)
             WHERE asset=?1 AND key=?2",
            params![
                asset,
                key,
                fingerprint,
                out.output_hash,
                out.output_uri,
                out.rows,
                now,
                reobs as i64,
                world_changed as i64,
                born_at,
                out.group
            ],
        )?;
        tx.execute("DELETE FROM job_wait WHERE asset=?1", [asset])?;
        tx.execute(
            "INSERT INTO materializations(asset,partition_key,fingerprint,output_uri,output_hash,
               rows,cost_units,changed,created_at) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9)",
            params![
                asset,
                key,
                fingerprint,
                out.output_uri,
                out.output_hash,
                out.rows,
                out.cost_units,
                changed,
                now
            ],
        )?;
        if changed {
            let kind = if prev.is_none() { "created" } else { "updated" };
            let change_key = crate::util::sha_hex(&[asset, key, fingerprint, &out.output_hash]);
            let payload = serde_json::json!({
                "asset": asset, "partition": key, "fingerprint": fingerprint,
                "output_uri": out.output_uri, "output_hash": out.output_hash, "rows": out.rows,
            });
            tx.execute(
                "INSERT OR IGNORE INTO outbox(change_key,asset,partition_key,kind,payload_json,created_at)
                 VALUES(?1,?2,?3,?4,?5,?6)",
                params![change_key, asset, key, kind, payload.to_string(), now],
            )?;
        }
        tx.execute(
            "UPDATE runs SET status='ok', finished_at=?2 WHERE id=?1",
            params![run_id, now],
        )?;
        if let Some((class, cost)) = budget {
            add_budget(&tx, class, now.div_euclid(86_400), cost)?;
        }
        tx.commit()?;
        self.counters.state.fetch_add(1, Ordering::Relaxed);
        Ok(Commit {
            changed,
            reobs,
            world_changed,
            born_at,
        })
    }

    /// The step refused the item for its current inputs: record the reason
    /// against the fingerprint (no output), write one `refused` outbox row,
    /// leave `first_at` and `materialized_at` as they are (a refusal is no
    /// observation of the world, so the lifetime evidence stays where the
    /// last real build left it),
    /// close the run as `refused` and count the spend, in ONE transaction.
    /// Returns whether the stored state changed (a new fingerprint or reason).
    #[allow(clippy::too_many_arguments)]
    pub fn commit_refused(
        &mut self,
        run_id: i64,
        asset: &str,
        key: &str,
        fingerprint: &str,
        reason: &str,
        budget: Option<(&str, i64)>,
        now: i64,
    ) -> Result<bool> {
        let tx = self.conn.transaction()?;
        let (fp, was): (Option<String>, Option<String>) = tx.query_row(
            "SELECT fingerprint, refused FROM partitions WHERE asset=?1 AND key=?2",
            params![asset, key],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let changed = fp.as_deref() != Some(fingerprint) || was.as_deref() != Some(reason);
        tx.execute(
            "UPDATE partitions SET fingerprint=?3, refused=?4, output_hash=NULL, output_uri=NULL,
               rows=NULL, forced=0, attempts=0, next_attempt_at=0, parked=0, last_error=NULL
             WHERE asset=?1 AND key=?2",
            params![asset, key, fingerprint, reason],
        )?;
        tx.execute("DELETE FROM job_wait WHERE asset=?1", [asset])?;
        let change_key = crate::util::sha_hex(&[asset, key, "refused", fingerprint, reason]);
        let payload = serde_json::json!({
            "asset": asset, "partition": key, "fingerprint": fingerprint, "reason": reason,
        });
        tx.execute(
            "INSERT OR IGNORE INTO outbox(change_key,asset,partition_key,kind,payload_json,created_at)
             VALUES(?1,?2,?3,'refused',?4,?5)",
            params![change_key, asset, key, payload.to_string(), now],
        )?;
        tx.execute(
            "UPDATE runs SET status='refused', finished_at=?2 WHERE id=?1",
            params![run_id, now],
        )?;
        if let Some((class, cost)) = budget {
            add_budget(&tx, class, now.div_euclid(86_400), cost)?;
        }
        tx.commit()?;
        self.counters.state.fetch_add(1, Ordering::Relaxed);
        Ok(changed)
    }

    /// Set the group of items in one transaction (for embedders that know the
    /// grouping outside a step). Unknown keys are ignored; returns how many
    /// rows were touched.
    pub fn set_groups(&mut self, asset: &str, groups: &[(&str, &str)]) -> Result<usize> {
        let tx = self.conn.transaction()?;
        let mut n = 0;
        {
            let mut st =
                tx.prepare_cached("UPDATE partitions SET group_key=?3 WHERE asset=?1 AND key=?2")?;
            for (k, g) in groups {
                n += st.execute(params![asset, k, g])?;
            }
        }
        tx.commit()?;
        self.counters.state.fetch_add(1, Ordering::Relaxed);
        Ok(n)
    }

    /// The step saw the item gone: stamp `gone_at` (the row, the history and
    /// the last confirmation stay), write one `gone` outbox row, close the
    /// run and count the spend, in ONE transaction. Returns whether the item
    /// was newly marked.
    pub fn commit_gone(
        &mut self,
        run_id: i64,
        asset: &str,
        key: &str,
        budget: Option<(&str, i64)>,
        now: i64,
    ) -> Result<bool> {
        let tx = self.conn.transaction()?;
        let (fp, hash, was): (Option<String>, Option<String>, Option<i64>) = tx.query_row(
            "SELECT fingerprint, output_hash, gone_at FROM partitions WHERE asset=?1 AND key=?2",
            params![asset, key],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;
        let fresh = was.is_none();
        if fresh {
            tx.execute(
                "UPDATE partitions SET gone_at=?3, forced=0, attempts=0, next_attempt_at=0,
                   parked=0, last_error=NULL WHERE asset=?1 AND key=?2",
                params![asset, key, now],
            )?;
            let change_key = crate::util::sha_hex(&[
                asset,
                key,
                "gone",
                fp.as_deref().unwrap_or(""),
                hash.as_deref().unwrap_or(""),
            ]);
            let payload = serde_json::json!({
                "asset": asset, "partition": key, "gone_at": now,
                "last_output_hash": hash,
            });
            tx.execute(
                "INSERT OR IGNORE INTO outbox(change_key,asset,partition_key,kind,payload_json,created_at)
                 VALUES(?1,?2,?3,'gone',?4,?5)",
                params![change_key, asset, key, payload.to_string(), now],
            )?;
        }
        tx.execute(
            "UPDATE runs SET status='ok', finished_at=?2 WHERE id=?1",
            params![run_id, now],
        )?;
        if let Some((class, cost)) = budget {
            add_budget(&tx, class, now.div_euclid(86_400), cost)?;
        }
        tx.commit()?;
        self.counters.state.fetch_add(1, Ordering::Relaxed);
        Ok(fresh)
    }

    /// One past the highest dense id of the asset (its number of slots).
    pub fn pid_end(&self, asset: &str) -> Result<usize> {
        Ok(self.conn.query_row(
            "SELECT COALESCE(max(pid)+1,0) FROM partitions WHERE asset=?1",
            [asset],
            |r| r.get::<_, i64>(0),
        )? as usize)
    }

    /// Dense id of a key.
    pub fn pid_of(&self, asset: &str, key: &str) -> Result<Option<u32>> {
        Ok(self
            .conn
            .prepare_cached("SELECT pid FROM partitions WHERE asset=?1 AND key=?2")?
            .query_row(params![asset, key], |r| r.get::<_, i64>(0))
            .optional()?
            .map(|p| p as u32))
    }

    /// Key of the item with this dense id.
    pub fn key_of(&self, asset: &str, pid: u32) -> Result<Option<String>> {
        Ok(self
            .conn
            .prepare_cached("SELECT key FROM partitions WHERE asset=?1 AND pid=?2")?
            .query_row(params![asset, pid as i64], |r| r.get(0))
            .optional()?)
    }

    /// Record a failed attempt; schedule backoff or park after the last retry.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_failure(
        &mut self,
        run_id: i64,
        asset: &str,
        key: &str,
        error: &str,
        retries: u32,
        backoff_base: i64,
        cooloff: i64,
        budget: Option<(&str, i64)>,
        now: i64,
    ) -> Result<FailState> {
        let tx = self.conn.transaction()?;
        let attempts: i64 = tx.query_row(
            "SELECT attempts FROM partitions WHERE asset=?1 AND key=?2",
            params![asset, key],
            |r| r.get(0),
        )?;
        let attempts = attempts + 1;
        let (attempts_stored, next, parked) = if attempts > retries as i64 {
            (0, now + cooloff, 1)
        } else {
            (
                attempts,
                now + backoff_base.saturating_mul(1 << (attempts - 1).min(20)),
                0,
            )
        };
        tx.execute(
            "UPDATE partitions SET attempts=?3, next_attempt_at=?4, parked=?5, last_error=?6
             WHERE asset=?1 AND key=?2",
            params![asset, key, attempts_stored, next, parked, error],
        )?;
        tx.execute(
            "UPDATE runs SET status='failed', finished_at=?2, error=?3 WHERE id=?1",
            params![run_id, now, error],
        )?;
        if let Some((class, cost)) = budget {
            add_budget(&tx, class, now.div_euclid(86_400), cost)?;
        }
        tx.commit()?;
        self.counters.state.fetch_add(1, Ordering::Relaxed);
        Ok(FailState {
            attempts: attempts_stored as u32,
            next_attempt_at: next,
            parked: parked != 0,
        })
    }

    pub fn outbox_read(&self, output: &str, limit: usize) -> Result<Vec<OutboxRow>> {
        let after = self.cursor(output)?;
        let mut st = self.conn.prepare(
            "SELECT seq,change_key,asset,partition_key,kind,payload_json,created_at
             FROM outbox WHERE seq>?1 ORDER BY seq LIMIT ?2",
        )?;
        let rows = st.query_map(params![after, limit as i64], |r| {
            let p: String = r.get(5)?;
            Ok(OutboxRow {
                seq: r.get(0)?,
                change_key: r.get(1)?,
                asset: r.get(2)?,
                partition_key: r.get(3)?,
                kind: r.get(4)?,
                payload: serde_json::from_str(&p).unwrap_or(serde_json::Value::Null),
                created_at: r.get(6)?,
            })
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    pub fn cursor(&self, output: &str) -> Result<i64> {
        Ok(self
            .conn
            .query_row(
                "SELECT last_seq FROM cursors WHERE output=?1",
                [output],
                |r| r.get(0),
            )
            .optional()?
            .unwrap_or(0))
    }

    /// Advance a cursor; never moves backwards, never beyond the log head.
    pub fn outbox_ack(&self, output: &str, seq: i64) -> Result<i64> {
        let head: i64 =
            self.conn
                .query_row("SELECT COALESCE(max(seq),0) FROM outbox", [], |r| r.get(0))?;
        if seq > head {
            bail!("ack {seq} is beyond the log head {head}");
        }
        self.conn.execute(
            "INSERT INTO cursors(output,last_seq) VALUES(?1,?2)
             ON CONFLICT(output) DO UPDATE SET last_seq=max(last_seq,?2)",
            params![output, seq],
        )?;
        self.cursor(output)
    }

    /// Consistent copy of the whole database (VACUUM INTO).
    pub fn snapshot(&self, to: &Path) -> Result<()> {
        if to.exists() {
            bail!("snapshot target {} already exists", to.display());
        }
        let p = to
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("non-UTF-8 snapshot path"))?;
        self.conn.execute("VACUUM INTO ?1", [p])?;
        Ok(())
    }
}

fn add_budget(tx: &rusqlite::Transaction, class: &str, day: i64, cost: i64) -> Result<()> {
    tx.execute(
        "INSERT INTO budgets(class,day,used) VALUES(?1,?2,?3)
         ON CONFLICT(class,day) DO UPDATE SET used=used+?3",
        params![class, day, cost],
    )?;
    Ok(())
}

impl Store {
    /// Record one action's measured cost (`kind` = `run` or `discover`):
    /// exponential moving average of seconds and reported units, plus the
    /// number of new keys a discovery found.
    #[allow(clippy::too_many_arguments)]
    pub fn record_action(
        &self,
        cfg: &sporewright::planner::SchedConfig,
        asset: &str,
        kind: &str,
        secs: f64,
        units: f64,
        resource: Option<&str>,
        found: i64,
        now: i64,
    ) -> Result<()> {
        let prev = self.action_stat(asset, kind)?;
        let (n, secs_e, units_e) = match &prev {
            None => (0, secs, units),
            Some(p) => (
                p.n,
                sporewright::planner::ema(cfg, p.ema_secs, p.n, secs),
                sporewright::planner::ema(cfg, p.ema_units, p.n, units),
            ),
        };
        self.conn.execute(
            "INSERT INTO action_stats(asset,kind,n,ema_secs,ema_units,resource,found,first_at,last_at,max_found)
             VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?8,?7)
             ON CONFLICT(asset,kind) DO UPDATE SET n=?3, ema_secs=?4, ema_units=?5,
               resource=COALESCE(?6,resource), found=found+?7, last_at=?8,
               max_found=max(max_found,?7)",
            params![asset, kind, n + 1, secs_e, units_e, resource, found, now],
        )?;
        Ok(())
    }

    pub fn action_stat(&self, asset: &str, kind: &str) -> Result<Option<ActionStat>> {
        Ok(self
            .conn
            .query_row(
                "SELECT n,ema_secs,ema_units,resource,found,first_at,last_at,max_found
                 FROM action_stats WHERE asset=?1 AND kind=?2",
                params![asset, kind],
                |r| {
                    Ok(ActionStat {
                        n: r.get::<_, i64>(0)? as u32,
                        ema_secs: r.get(1)?,
                        ema_units: r.get(2)?,
                        resource: r.get(3)?,
                        found: r.get(4)?,
                        first_at: r.get(5)?,
                        last_at: r.get(6)?,
                        max_found: r.get(7)?,
                    })
                },
            )
            .optional()?)
    }

    /// Every measured action, keyed by (asset, kind).
    pub fn load_action_stats(
        &self,
    ) -> Result<std::collections::HashMap<(String, String), ActionStat>> {
        let mut st = self.conn.prepare(
            "SELECT asset,kind,n,ema_secs,ema_units,resource,found,first_at,last_at,max_found FROM action_stats",
        )?;
        let rows = st.query_map([], |r| {
            Ok((
                (r.get::<_, String>(0)?, r.get::<_, String>(1)?),
                ActionStat {
                    n: r.get::<_, i64>(2)? as u32,
                    ema_secs: r.get(3)?,
                    ema_units: r.get(4)?,
                    resource: r.get(5)?,
                    found: r.get(6)?,
                    first_at: r.get(7)?,
                    last_at: r.get(8)?,
                    max_found: r.get(9)?,
                },
            ))
        })?;
        Ok(rows.collect::<std::result::Result<_, _>>()?)
    }

    /// Runs that finished successfully since `ts`: the measured throughput.
    pub fn runs_finished_since(&self, ts: i64) -> Result<i64> {
        Ok(self.conn.query_row(
            "SELECT count(*) FROM runs WHERE status IN ('ok','failed','refused') AND finished_at>=?1",
            [ts],
            |r| r.get(0),
        )?)
    }

    /// When a runnable job started waiting for idle capacity (set once, cleared on success).
    pub fn job_wait_since(&self, asset: &str) -> Result<Option<i64>> {
        Ok(self
            .conn
            .query_row("SELECT since FROM job_wait WHERE asset=?1", [asset], |r| {
                r.get(0)
            })
            .optional()?)
    }

    pub fn mark_job_waiting(&self, asset: &str, now: i64) -> Result<()> {
        self.conn.execute(
            "INSERT OR IGNORE INTO job_wait(asset,since) VALUES(?1,?2)",
            params![asset, now],
        )?;
        Ok(())
    }
}

impl Store {
    /// The stored fingerprint of a partition (a valid item's inputs).
    pub fn fingerprint(&self, asset: &str, key: &str) -> Result<Option<String>> {
        Ok(self
            .conn
            .query_row(
                "SELECT fingerprint FROM partitions WHERE asset=?1 AND key=?2",
                params![asset, key],
                |r| r.get(0),
            )
            .optional()?
            .flatten())
    }
}

impl Store {
    /// Close a successful discovery run (its spending still counts).
    pub fn commit_discover(
        &mut self,
        run_id: i64,
        spent: Option<(&str, i64)>,
        now: i64,
    ) -> Result<()> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "UPDATE runs SET status='ok', finished_at=?2 WHERE id=?1",
            params![run_id, now],
        )?;
        if let Some((class, cost)) = spent {
            add_budget(&tx, class, now.div_euclid(86_400), cost)?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn commit_discover_failure(
        &mut self,
        run_id: i64,
        error: &str,
        spent: Option<(&str, i64)>,
        now: i64,
    ) -> Result<()> {
        let tx = self.conn.transaction()?;
        tx.execute(
            "UPDATE runs SET status='failed', finished_at=?2, error=?3 WHERE id=?1",
            params![run_id, now, error],
        )?;
        if let Some((class, cost)) = spent {
            add_budget(&tx, class, now.div_euclid(86_400), cost)?;
        }
        tx.commit()?;
        Ok(())
    }
}

impl Store {
    pub fn count_partitions(&self, asset: &str) -> Result<usize> {
        Ok(self.conn.query_row(
            "SELECT count(*) FROM partitions WHERE asset=?1",
            [asset],
            |r| r.get::<_, i64>(0),
        )? as usize)
    }

    /// Stream the partitions of an asset in key order without materializing
    /// the whole table (the peak memory of a pass is the per-item evidence,
    /// not the raw rows).
    pub fn for_each_partition<F: FnMut(PartRow) -> Result<()>>(
        &self,
        asset: &str,
        mut f: F,
    ) -> Result<()> {
        let mut st = self.conn.prepare_cached(
            "SELECT key,fingerprint,output_hash,materialized_at,forced,attempts,next_attempt_at,parked,
                    first_at,obs,chg,pid,gone_at,born_at,refused,group_key
             FROM partitions WHERE asset=?1 ORDER BY key",
        )?;
        let mut rows = st.query([asset])?;
        while let Some(r) = rows.next()? {
            f(PartRow {
                key: r.get(0)?,
                fingerprint: r.get(1)?,
                output_hash: r.get(2)?,
                materialized_at: r.get(3)?,
                forced: r.get::<_, i64>(4)? != 0,
                attempts: r.get::<_, i64>(5)? as u32,
                next_attempt_at: r.get(6)?,
                parked: r.get::<_, i64>(7)? != 0,
                first_at: r.get(8)?,
                obs: r.get::<_, i64>(9)? as u32,
                chg: r.get::<_, i64>(10)? as u32,
                pid: r.get::<_, Option<i64>>(11)?.unwrap_or(0) as u32,
                gone_at: r.get(12)?,
                born_at: r.get(13)?,
                refused: r.get(14)?,
                group_key: r.get(15)?,
            })?;
        }
        Ok(())
    }
}

/// Bring a database written by an earlier milestone up to the current layout,
/// in place and without losing a row. `CREATE TABLE IF NOT EXISTS` has already
/// created whatever tables were missing; this adds the columns and indexes
/// that older tables lack and fills the new dense item ids.
fn migrate(conn: &Connection) -> Result<()> {
    let has = |table: &str, col: &str| -> Result<bool> {
        let mut st = conn.prepare(&format!("PRAGMA table_info({table})"))?;
        let names = st.query_map([], |r| r.get::<_, String>(1))?;
        for n in names {
            if n? == col {
                return Ok(true);
            }
        }
        Ok(false)
    };
    // (table, column, definition) in the order they were introduced.
    const ADDED: &[(&str, &str, &str)] = &[
        ("partitions", "first_at", "INTEGER"),
        ("partitions", "obs", "INTEGER NOT NULL DEFAULT 0"),
        ("partitions", "chg", "INTEGER NOT NULL DEFAULT 0"),
        ("partitions", "pid", "INTEGER"),
        ("partitions", "gone_at", "INTEGER"),
        ("partitions", "born_at", "INTEGER"),
        ("partitions", "refused", "TEXT"),
        ("partitions", "group_key", "TEXT"),
        ("action_stats", "max_found", "INTEGER NOT NULL DEFAULT 0"),
    ];
    for (t, c, def) in ADDED {
        if !has(t, c)? {
            conn.execute_batch(&format!("ALTER TABLE {t} ADD COLUMN {c} {def}"))?;
        }
    }
    // Dense ids for rows that have none (all of them, on a database from
    // before ids existed), numbered per asset in creation order.
    conn.execute_batch(
        "UPDATE partitions SET pid = n.rn FROM (
           SELECT asset a, key k,
                  row_number() OVER (PARTITION BY asset ORDER BY created_at, key) - 1 AS rn
           FROM partitions) n
         WHERE partitions.pid IS NULL AND partitions.asset = n.a AND partitions.key = n.k;
         CREATE UNIQUE INDEX IF NOT EXISTS partitions_pid ON partitions(asset, pid);",
    )?;
    Ok(())
}
