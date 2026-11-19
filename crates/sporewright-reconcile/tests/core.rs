// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! Core-loop tests with fixtures only: in-memory/temp SQLite, closure steps.

use sporewright_reconcile::engine::{Engine, Status};
use sporewright_reconcile::manifest::Manifest;
use sporewright_reconcile::runner::{FnRunner, StepFailure, StepTask};
use sporewright_reconcile::store::{StepOutput, Store};
use sporewright_reconcile::util::days_from_civil;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};

fn t0() -> i64 {
    days_from_civil(2026, 11, 19) * 86_400 + 43_200
}

fn engine(toml: &str) -> (Engine, Arc<AtomicI64>) {
    let clock = Arc::new(AtomicI64::new(t0()));
    let c = clock.clone();
    let e = Engine::new(
        Manifest::parse(toml).unwrap(),
        Store::open_memory().unwrap(),
    )
    .with_clock(move || c.load(Ordering::SeqCst));
    (e, clock)
}

fn out(hash: &str, cost: i64) -> Result<StepOutput, StepFailure> {
    Ok(StepOutput {
        output_uri: format!("mem://{hash}"),
        output_hash: hash.into(),
        rows: 1,
        cost_units: cost,
        ..Default::default()
    })
}

/// Runner whose output hash per asset is looked up in a shared table.
fn versioned(
    table: Arc<Mutex<HashMap<String, String>>>,
) -> FnRunner<impl Fn(&StepTask) -> Result<StepOutput, StepFailure> + Send + Sync> {
    FnRunner(move |t: &StepTask| {
        let h = table
            .lock()
            .unwrap()
            .get(&t.asset)
            .cloned()
            .unwrap_or_else(|| "v1".into());
        out(&h, 0)
    })
}

fn count(e: &Engine, sql: &str) -> i64 {
    e.store.conn().query_row(sql, [], |r| r.get(0)).unwrap()
}

const CHAIN: &str = r#"
[[asset]]
name = "a"
partition = { kind = "static", keys = ["x", "y"] }
step = { command = "true" }
[[asset]]
name = "b"
deps = ["a"]
partition = { kind = "static", keys = ["x", "y"] }
step = { command = "true" }
"#;

fn plan_len(e: &Engine) -> usize {
    e.plan(e.now(), 1000, &HashSet::new()).unwrap().items.len()
}

#[test]
fn fingerprint_change_marks_downstream_stale() {
    let (mut e, _) = engine(CHAIN);
    let table = Arc::new(Mutex::new(HashMap::new()));
    let r = versioned(table.clone());
    let s = e.run_once(&r).unwrap();
    assert_eq!((s.ok, s.failed), (4, 0));
    assert_eq!(plan_len(&e), 0);

    // A produces a new output for x: b/x (same key) goes stale, b/y does not.
    table.lock().unwrap().insert("a".into(), "v2".into());
    e.store.backfill("a", Some("x"), Some("x")).unwrap();
    e.sync().unwrap();
    let p = e.plan(e.now(), 100, &HashSet::new()).unwrap();
    assert_eq!(p.items.len(), 1);
    assert_eq!(p.items[0].asset, "a");
    let s = e.run_once(&r).unwrap();
    assert_eq!(s.ok, 2, "a/x and then b/x");
    assert_eq!(plan_len(&e), 0);

    // Bumping the step version is a fingerprint change for all partitions.
    e.manifest.assets[1].version = "2".into();
    assert_eq!(plan_len(&e), 2);
}

#[test]
fn safety_floor_is_an_off_by_default_bug_guard() {
    // Derived asset, no floor: nothing ever makes it eligible by age.
    let (mut e, clock) = engine(
        r#"[[asset]]
name = "t"
step = { command = "true" }"#,
    );
    let r = versioned(Default::default());
    e.run_once(&r).unwrap();
    clock.store(t0() + 400 * 86_400, Ordering::SeqCst);
    assert_eq!(plan_len(&e), 0);

    // With a floor, an item older than it is always eligible.
    let (mut e, clock) = engine(
        r#"[[asset]]
name = "t"
safety_floor = "100s"
step = { command = "true" }"#,
    );
    e.run_once(&r).unwrap();
    clock.store(t0() + 99, Ordering::SeqCst);
    assert_eq!(plan_len(&e), 0);
    clock.store(t0() + 100, Ordering::SeqCst);
    let p = e.plan(e.now(), 10, &HashSet::new()).unwrap();
    assert_eq!(p.items[0].reason, Status::StaleFloor);
    let s = e.run_once(&r).unwrap();
    // Same output: re-materialized, but no second outbox row.
    assert_eq!((s.ok, s.unchanged), (1, 1));
    assert_eq!(count(&e, "SELECT count(*) FROM outbox"), 1);
}

#[test]
fn early_cutoff_stops_propagation_and_outbox() {
    let (mut e, _) = engine(CHAIN);
    let r = versioned(Default::default());
    e.run_once(&r).unwrap();
    let outbox = count(&e, "SELECT count(*) FROM outbox");
    assert_eq!(outbox, 4);
    e.store.backfill("a", None, None).unwrap();
    let s = e.run_once(&r).unwrap();
    // Both a partitions re-ran with an identical hash; b never became stale.
    assert_eq!((s.ok, s.changed, s.unchanged), (2, 0, 2));
    assert_eq!(count(&e, "SELECT count(*) FROM outbox"), outbox);
    assert_eq!(count(&e, "SELECT count(*) FROM runs WHERE asset='b'"), 2);
}

#[test]
fn rerun_with_same_fingerprint_is_a_noop() {
    let (mut e, _) = engine(CHAIN);
    let r = versioned(Default::default());
    e.run_once(&r).unwrap();
    let runs = count(&e, "SELECT count(*) FROM runs");
    let s = e.run_once(&r).unwrap();
    assert_eq!(s.planned, 0);
    assert_eq!(count(&e, "SELECT count(*) FROM runs"), runs);
}

#[test]
fn retries_backoff_then_park() {
    let (mut e, clock) = engine(
        r#"[settings]
backoff_base = "30s"
failure_cooloff = "1h"
[[asset]]
name = "f"
retries = 2
observes = true
step = { command = "true" }"#,
    );
    let attempts = Arc::new(Mutex::new(Vec::new()));
    let a = attempts.clone();
    let r = FnRunner(move |t: &StepTask| {
        a.lock().unwrap().push(t.attempt);
        Err(StepFailure::new("boom"))
    });
    let st = |e: &Engine| e.status(e.now()).unwrap().remove(0);
    e.run_once(&r).unwrap();
    assert_eq!(st(&e).backoff, 1);
    clock.store(t0() + 29, Ordering::SeqCst);
    assert_eq!(e.run_once(&r).unwrap().planned, 0);
    clock.store(t0() + 30, Ordering::SeqCst);
    e.run_once(&r).unwrap(); // attempt 2, next backoff 60s
    clock.store(t0() + 30 + 59, Ordering::SeqCst);
    assert_eq!(e.run_once(&r).unwrap().planned, 0);
    clock.store(t0() + 30 + 60, Ordering::SeqCst);
    e.run_once(&r).unwrap(); // attempt 3 = last retry, then parked
    assert_eq!(*attempts.lock().unwrap(), vec![1, 2, 3]);
    assert_eq!(st(&e).failed, 1);
    clock.store(t0() + 90 + 3599, Ordering::SeqCst);
    assert_eq!(e.run_once(&r).unwrap().planned, 0);
    clock.store(t0() + 90 + 3600, Ordering::SeqCst);
    assert_eq!(e.run_once(&r).unwrap().planned, 1, "cool-off over");
}

#[test]
fn budget_cap_stops_batch_and_resets_next_day() {
    let (mut e, clock) = engine(
        r#"[capacity.units_per_day]
neurons = 5
[[asset]]
name = "n"
partition = { kind = "dynamic", key = "id" }
observes = true
step = { command = "true" }"#,
    );
    e.store
        .add_partitions("n", (0..10).map(|i| format!("k{i}")), t0())
        .unwrap();
    let r = FnRunner(|_: &StepTask| {
        Ok(StepOutput {
            output_hash: "h".into(),
            cost_units: 2,
            resource: Some("neurons".into()),
            ..Default::default()
        })
    });
    // The first run is a probe (cost unmeasured); then the measured cost
    // (2 units) is checked against the remaining cap (5 - 2 = 3, then 1).
    let s = e.run_once(&r).unwrap();
    assert_eq!((s.ok, s.capacity_held), (2, 8));
    assert_eq!(
        e.store
            .budget_used("neurons", t0().div_euclid(86_400))
            .unwrap(),
        4
    );
    clock.store(t0() + 86_400, Ordering::SeqCst);
    assert_eq!(e.run_once(&r).unwrap().ok, 2, "new day, new cap");
}

#[test]
fn dynamic_partitions_add_single_and_bulk() {
    let (mut e, _) = engine(
        r#"[[asset]]
name = "d"
partition = { kind = "dynamic", key = "entity_id" }
observes = true
step = { command = "true" }"#,
    );
    e.sync().unwrap();
    assert_eq!(plan_len(&e), 0);
    assert_eq!(e.store.add_partitions("d", ["c1"], t0()).unwrap(), 1);
    assert_eq!(
        e.store
            .add_partitions("d", ["c1", "c2", "c3"], t0())
            .unwrap(),
        2
    );
    let p = e.plan(e.now(), 10, &HashSet::new()).unwrap();
    assert_eq!(p.items.len(), 3);
    assert!(p.items.iter().all(|i| i.reason == Status::Never));
}

#[test]
fn time_partitions_and_backfill_range() {
    let (mut e, _) = engine(
        r#"[[asset]]
name = "day"
partition = { kind = "time", window = "daily", start = "2026-11-15" }
step = { command = "true" }"#,
    );
    let r = versioned(Default::default());
    assert_eq!(e.run_once(&r).unwrap().ok, 5, "11-15 ..= 11-19");
    assert_eq!(
        e.store
            .backfill("day", Some("2026-11-16"), Some("2026-11-17"))
            .unwrap(),
        2
    );
    let p = e.plan(e.now(), 10, &HashSet::new()).unwrap();
    assert_eq!(
        p.items.iter().map(|i| i.key.as_str()).collect::<Vec<_>>(),
        ["2026-11-16", "2026-11-17"]
    );
    assert!(p.items.iter().all(|i| i.reason == Status::StaleForced));
    let s = e.run_once(&r).unwrap();
    assert_eq!((s.ok, s.unchanged), (2, 2));
    assert_eq!(plan_len(&e), 0);
}

#[test]
fn outbox_is_atomic_with_materialization() {
    let (mut e, _) = engine(CHAIN);
    let r = versioned(Default::default());
    // Simulated crash inside the commit transaction: the outbox insert aborts.
    e.store
        .conn()
        .execute_batch(
            "CREATE TRIGGER boom BEFORE INSERT ON outbox BEGIN SELECT RAISE(ABORT,'crash'); END;",
        )
        .unwrap();
    assert!(e.run_once(&r).is_err());
    assert_eq!(count(&e, "SELECT count(*) FROM outbox"), 0);
    assert_eq!(count(&e, "SELECT count(*) FROM materializations"), 0);
    assert_eq!(
        count(
            &e,
            "SELECT count(*) FROM partitions WHERE fingerprint IS NOT NULL"
        ),
        0
    );
    // The process "died" with runs still open; the next pass closes them.
    assert!(count(&e, "SELECT count(*) FROM runs WHERE status='running'") > 0);
    e.store.conn().execute_batch("DROP TRIGGER boom").unwrap();
    assert_eq!(e.run_once(&r).unwrap().ok, 4);
    assert_eq!(
        count(&e, "SELECT count(*) FROM runs WHERE status='running'"),
        0
    );
    assert!(count(&e, "SELECT count(*) FROM runs WHERE status='aborted'") > 0);
    assert_eq!(count(&e, "SELECT count(*) FROM outbox"), 4);
}

#[test]
fn outbox_cursor_ack_and_redelivery() {
    let (mut e, _) = engine(CHAIN);
    e.run_once(&versioned(Default::default())).unwrap();
    let first = e.store.outbox_read("lake", 3).unwrap();
    assert_eq!(first.len(), 3);
    // Not acked: the same batch comes again (at-least-once, same change keys).
    let again = e.store.outbox_read("lake", 3).unwrap();
    assert_eq!(
        first.iter().map(|r| &r.change_key).collect::<Vec<_>>(),
        again.iter().map(|r| &r.change_key).collect::<Vec<_>>()
    );
    assert_eq!(
        e.store.outbox_ack("lake", first[2].seq).unwrap(),
        first[2].seq
    );
    assert_eq!(e.store.outbox_read("lake", 10).unwrap().len(), 1);
    // Cursors are per output; ack never regresses nor passes the head.
    assert_eq!(e.store.outbox_read("hf", 10).unwrap().len(), 4);
    assert_eq!(e.store.outbox_ack("lake", 1).unwrap(), first[2].seq);
    assert!(e.store.outbox_ack("lake", 999).is_err());
    // Unique change keys: re-inserting an existing change is ignored.
    let n = e
        .store
        .conn()
        .execute(
            "INSERT OR IGNORE INTO outbox(change_key,asset,partition_key,kind,payload_json,created_at)
             SELECT change_key,asset,partition_key,kind,payload_json,created_at FROM outbox",
            [],
        )
        .unwrap();
    assert_eq!(n, 0);
    assert_eq!(count(&e, "SELECT count(*) FROM outbox"), 4);
}

#[test]
fn snapshot_is_a_valid_consistent_copy() {
    let dir = tempfile::tempdir().unwrap();
    let mut e = Engine::new(
        Manifest::parse(CHAIN).unwrap(),
        Store::open(&dir.path().join("s.db")).unwrap(),
    );
    e.run_once(&versioned(Default::default())).unwrap();
    let snap = dir.path().join("snap.db");
    e.store.snapshot(&snap).unwrap();
    let c = rusqlite::Connection::open(&snap).unwrap();
    let ok: String = c
        .query_row("PRAGMA integrity_check", [], |r| r.get(0))
        .unwrap();
    assert_eq!(ok, "ok");
    let n: i64 = c
        .query_row("SELECT count(*) FROM outbox", [], |r| r.get(0))
        .unwrap();
    assert_eq!(n, 4);
    assert!(
        e.store.snapshot(&snap).is_err(),
        "never overwrite a snapshot"
    );
}

#[test]
fn manifest_validation() {
    assert!(Manifest::parse(include_str!("../examples/assets.toml")).is_ok());
    let cyc = r#"[[asset]]
name="a"
deps=["b"]
observes=true
step={command="x"}
[[asset]]
name="b"
deps=["a"]
observes=true
step={command="x"}"#;
    assert!(
        Manifest::parse(cyc)
            .unwrap_err()
            .to_string()
            .contains("cycle")
    );
    let unk = "[[asset]]\nname=\"a\"\ndeps=[\"zz\"]\nstep={command=\"x\"}";
    assert!(Manifest::parse(unk).is_err());
    // no field sets a deadline, a TTL, a worth or a cost.
    for bad in [
        "freshness={ttl=\"1d\"}",
        "ttl=\"1d\"",
        "freshness={on_upstream_change=true}",
        "budget_class=\"n\"",
        "budget_cost=3",
        "worth=5",
        "deadline=\"1d\"",
    ] {
        let t = format!("[[asset]]\nname=\"a\"\n{bad}\nstep={{command=\"x\"}}");
        let err = Manifest::parse(&t).unwrap_err().to_string();
        assert!(
            err.contains("not allowed") && err.contains("structure only"),
            "{bad}: {err}"
        );
    }
    let old_budget =
        "[[budget]]\nclass=\"n\"\ndaily_cap=1\n[[asset]]\nname=\"a\"\nstep={command=\"x\"}";
    assert!(
        Manifest::parse(old_budget)
            .unwrap_err()
            .to_string()
            .contains("capacity.units_per_day")
    );
}

#[test]
fn manifest_with_min_gain_is_refused() {
    let err = sporewright_reconcile::manifest::Manifest::parse("[scheduler]\nmin_gain = 0.01\n")
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("removed") && err.contains("minimum gain"),
        "{err}"
    );
}
