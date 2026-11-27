// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! Databases written by earlier milestones open in place, lose nothing and
//! gain the new columns, ids and tables.

use rusqlite::{Connection, params};
use sporewright_reconcile::store::Store;

/// The milestone-1 schema, verbatim.
const M1: &str = "
CREATE TABLE assets(
  name TEXT PRIMARY KEY, spec_hash TEXT NOT NULL, updated_at INTEGER NOT NULL);
CREATE TABLE partitions(
  asset TEXT NOT NULL, key TEXT NOT NULL,
  fingerprint TEXT, output_hash TEXT, output_uri TEXT, rows INTEGER,
  materialized_at INTEGER,
  forced INTEGER NOT NULL DEFAULT 0,
  attempts INTEGER NOT NULL DEFAULT 0,
  next_attempt_at INTEGER NOT NULL DEFAULT 0,
  parked INTEGER NOT NULL DEFAULT 0,
  last_error TEXT,
  created_at INTEGER NOT NULL,
  PRIMARY KEY(asset, key)) WITHOUT ROWID;
CREATE TABLE materializations(
  id INTEGER PRIMARY KEY, asset TEXT NOT NULL, partition_key TEXT NOT NULL,
  fingerprint TEXT NOT NULL, output_uri TEXT, output_hash TEXT NOT NULL,
  rows INTEGER, cost_units INTEGER, changed INTEGER NOT NULL, created_at INTEGER NOT NULL);
CREATE TABLE runs(
  id INTEGER PRIMARY KEY, asset TEXT NOT NULL, partition_key TEXT NOT NULL,
  attempt INTEGER NOT NULL, status TEXT NOT NULL, started_at INTEGER NOT NULL,
  finished_at INTEGER, error TEXT);
CREATE TABLE budgets(
  class TEXT NOT NULL, day INTEGER NOT NULL, used INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(class, day)) WITHOUT ROWID;
CREATE TABLE outbox(
  seq INTEGER PRIMARY KEY, change_key TEXT UNIQUE NOT NULL, asset TEXT NOT NULL,
  partition_key TEXT NOT NULL, kind TEXT NOT NULL, payload_json TEXT NOT NULL,
  created_at INTEGER NOT NULL);
CREATE TABLE cursors(output TEXT PRIMARY KEY, last_seq INTEGER NOT NULL);
";

/// Milestone 2 added observation evidence, the action table and job waits.
const M2_EXTRA: &str = "
ALTER TABLE partitions ADD COLUMN first_at INTEGER;
ALTER TABLE partitions ADD COLUMN obs INTEGER NOT NULL DEFAULT 0;
ALTER TABLE partitions ADD COLUMN chg INTEGER NOT NULL DEFAULT 0;
CREATE TABLE action_stats(
  asset TEXT NOT NULL, kind TEXT NOT NULL, n INTEGER NOT NULL DEFAULT 0,
  ema_secs REAL NOT NULL, ema_units REAL NOT NULL, resource TEXT,
  found INTEGER NOT NULL DEFAULT 0, first_at INTEGER, last_at INTEGER,
  PRIMARY KEY(asset, kind)) WITHOUT ROWID;
CREATE TABLE job_wait(asset TEXT PRIMARY KEY, since INTEGER NOT NULL);
";

fn fill(c: &Connection, m2: bool) {
    c.execute_batch(M1).unwrap();
    if m2 {
        c.execute_batch(M2_EXTRA).unwrap();
    }
    c.execute("INSERT INTO assets VALUES('ads','h',1)", params![])
        .unwrap();
    for (i, k) in ["b", "a", "c"].iter().enumerate() {
        c.execute(
            "INSERT INTO partitions(asset,key,fingerprint,output_hash,materialized_at,created_at)
             VALUES('ads',?1,'fp','oh',?2,?3)",
            params![k, 1000 + i as i64, 10 + i as i64],
        )
        .unwrap();
    }
    c.execute(
        "INSERT INTO partitions(asset,key,created_at) VALUES('other','z',5)",
        [],
    )
    .unwrap();
    c.execute(
        "INSERT INTO outbox(change_key,asset,partition_key,kind,payload_json,created_at)
         VALUES('ck','ads','a','created','{}',1)",
        [],
    )
    .unwrap();
    c.execute("INSERT INTO cursors VALUES('out',1)", [])
        .unwrap();
    c.execute("INSERT INTO budgets VALUES('api',20000,7)", [])
        .unwrap();
    if m2 {
        c.execute(
            "UPDATE partitions SET first_at=500, obs=4, chg=2 WHERE key='a'",
            [],
        )
        .unwrap();
        c.execute(
            "INSERT INTO action_stats VALUES('ads','run',3,1.5,2.0,'api',0,1,2)",
            [],
        )
        .unwrap();
    }
}

fn check(path: &std::path::Path, m2: bool) {
    let st = Store::open(path).unwrap();
    // Nothing lost.
    assert_eq!(st.count_partitions("ads").unwrap(), 3);
    assert_eq!(st.count_partitions("other").unwrap(), 1);
    let rows = st.load_partitions("ads").unwrap();
    assert_eq!(rows.len(), 3);
    let a = rows.iter().find(|r| r.key == "a").unwrap();
    assert_eq!(a.output_hash.as_deref(), Some("oh"));
    assert_eq!(a.materialized_at, Some(1001));
    if m2 {
        assert_eq!((a.first_at, a.obs, a.chg), (Some(500), 4, 2));
        let s = st.action_stat("ads", "run").unwrap().unwrap();
        assert_eq!((s.n, s.ema_secs, s.max_found), (3, 1.5, 0));
    } else {
        assert_eq!((a.first_at, a.obs, a.chg), (None, 0, 0));
    }
    assert!(a.gone_at.is_none());
    // Dense ids per asset in creation order: b (created 10), a (11), c (12).
    let by_key = |k: &str| rows.iter().find(|r| r.key == k).unwrap().pid;
    assert_eq!((by_key("b"), by_key("a"), by_key("c")), (0, 1, 2));
    assert_eq!(st.key_of("ads", 2).unwrap().as_deref(), Some("c"));
    assert_eq!(st.key_of("other", 0).unwrap().as_deref(), Some("z"));
    assert_eq!(st.outbox_read("out", 10).unwrap().len(), 0, "cursor kept");
    assert_eq!(st.budget_used("api", 20000).unwrap(), 7);
    // New keys continue the numbering; the unique index holds.
    let mut st = st;
    assert_eq!(st.add_partitions("ads", ["d", "a"], 99).unwrap(), 1);
    assert_eq!(st.key_of("ads", 3).unwrap().as_deref(), Some("d"));
    // Reopening a migrated file is a no-op.
    drop(st);
    let st = Store::open(path).unwrap();
    assert_eq!(st.count_partitions("ads").unwrap(), 4);
}

#[test]
fn a_milestone_1_database_upgrades_in_place() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m1.db");
    fill(&Connection::open(&path).unwrap(), false);
    check(&path, false);
}

#[test]
fn a_milestone_2_database_upgrades_in_place() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m2.db");
    fill(&Connection::open(&path).unwrap(), true);
    check(&path, true);
}

#[test]
fn an_old_database_gains_the_refused_and_group_columns() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("old.db");
    fill(&Connection::open(&path).unwrap(), true);
    let mut st = Store::open(&path).unwrap();
    let rows = st.load_partitions("ads").unwrap();
    assert!(
        rows.iter()
            .all(|r| r.refused.is_none() && r.group_key.is_none())
    );
    // The new writes work on the migrated file.
    let ids = st.begin_runs(&[("ads", "a", 1)], 5).unwrap();
    assert!(
        st.commit_refused(ids[0], "ads", "a", "fp2", "reason_x", None, 6)
            .unwrap()
    );
    assert_eq!(
        st.set_groups("ads", &[("b", "g1"), ("zz", "g2")]).unwrap(),
        1
    );
    let rows = st.load_partitions("ads").unwrap();
    let a = rows.iter().find(|r| r.key == "a").unwrap();
    assert_eq!(a.refused.as_deref(), Some("reason_x"));
    assert!(a.output_hash.is_none());
    let b = rows.iter().find(|r| r.key == "b").unwrap();
    assert_eq!(b.group_key.as_deref(), Some("g1"));
    // Reopening is a no-op.
    drop(st);
    let st = Store::open(&path).unwrap();
    assert_eq!(st.load_partitions("ads").unwrap().len(), 3);
}
