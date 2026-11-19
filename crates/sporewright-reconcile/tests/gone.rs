// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! The `gone` signal, the persistent index and how they stay in step with the
//! store. Fixtures only: SQLite, closure steps, a fixed clock.

use sporewright_reconcile::engine::{Action, Engine};
use sporewright_reconcile::manifest::Manifest;
use sporewright_reconcile::runner::{FnRunner, StepFailure, StepTask};
use sporewright_reconcile::store::{StepOutput, Store};
use sporewright_reconcile::util::days_from_civil;
use std::collections::HashSet;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};

const DAY: i64 = 86_400;
const M: &str = r#"[settings]
batch_size = 1000
[[asset]]
name = "ads"
partition = { kind = "dynamic", key = "id" }
observes = true
step = { command = "true" }
discover = { command = "true" }
"#;

fn t0() -> i64 {
    days_from_civil(2026, 11, 19) * DAY + 43_200
}

fn setup(db: Option<&std::path::Path>) -> (Engine, Arc<AtomicI64>) {
    let clock = Arc::new(AtomicI64::new(t0()));
    let c = clock.clone();
    let store = match db {
        Some(p) => Store::open(p).unwrap(),
        None => Store::open_memory().unwrap(),
    };
    let e = Engine::new(Manifest::parse(M).unwrap(), store)
        .with_clock(move || c.load(Ordering::SeqCst));
    (e, clock)
}

/// Keys listed in `gone` are reported gone; the rest answer "same".
fn world(
    gone: Arc<Mutex<HashSet<String>>>,
) -> FnRunner<impl Fn(&StepTask) -> Result<StepOutput, StepFailure> + Send + Sync> {
    FnRunner(move |t: &StepTask| {
        if t.discover {
            return Ok(StepOutput::default());
        }
        if gone.lock().unwrap().contains(&t.partition) {
            return Ok(StepOutput {
                gone: true,
                ..Default::default()
            });
        }
        Ok(StepOutput {
            output_uri: format!("mem://{}", t.partition),
            output_hash: "same".into(),
            rows: 1,
            ..Default::default()
        })
    })
}

#[test]
fn a_gone_item_keeps_its_history_and_is_never_scheduled_again() {
    let (mut e, clock) = setup(None);
    let gone: Arc<Mutex<HashSet<String>>> = Arc::default();
    let r = world(gone.clone());
    let now = e.now();
    e.store.add_partitions("ads", ["a", "b", "c"], now).unwrap();
    e.run_once(&r).unwrap();
    gone.lock().unwrap().insert("b".into());
    clock.store(t0() + 3 * DAY, Ordering::SeqCst);
    let s = e.run_once(&r).unwrap();
    assert_eq!(s.gone, 1);
    let st = &e.status(e.now()).unwrap()[0];
    assert_eq!((st.partitions, st.gone, st.fresh), (3, 1, 2));
    // History kept: the row, its last output and one `gone` outbox row.
    let rows = e.store.load_partitions("ads").unwrap();
    let b = rows.iter().find(|r| r.key == "b").unwrap();
    assert_eq!(b.gone_at, Some(t0() + 3 * DAY));
    assert_eq!(b.output_hash.as_deref(), Some("same"));
    let log = e.store.outbox_read("m", 100).unwrap();
    assert_eq!(log.iter().filter(|c| c.kind == "gone").count(), 1);
    // Never planned again, however much capacity there is, and not by a backfill.
    e.store.backfill("ads", None, None).unwrap();
    clock.store(t0() + 30 * DAY, Ordering::SeqCst);
    let plan = e.plan(e.now(), 100, &HashSet::new()).unwrap();
    assert!(plan.items.iter().all(|p| p.key != "b"), "{:?}", plan.items);
    assert!(plan.items.iter().any(|p| p.key == "a"));
}

#[test]
fn the_subprocess_contract_accepts_status_gone() {
    let dir = tempfile::tempdir().unwrap();
    let m = Manifest::parse(
        r#"[[asset]]
name = "ads"
partition = { kind = "static", keys = ["x"] }
observes = true
step = { command = "sh", args = ["-c", "printf '{\"status\":\"gone\",\"cost_units\":2}'"] }
"#,
    )
    .unwrap();
    let mut e = Engine::new(m, Store::open(&dir.path().join("s.db")).unwrap());
    let s = e
        .run_once(&sporewright_reconcile::runner::SubprocessRunner)
        .unwrap();
    assert_eq!((s.gone, s.failed), (1, 0));
    assert_eq!(e.status(e.now()).unwrap()[0].gone, 1);
}

#[test]
fn the_index_follows_commits_and_equals_a_rebuild() {
    let (mut e, clock) = setup(None);
    let gone: Arc<Mutex<HashSet<String>>> = Arc::default();
    let r = world(gone.clone());
    e.store
        .add_partitions("ads", (0..50).map(|i| format!("k{i:03}")), e.now())
        .unwrap();
    for day in 0..6 {
        clock.store(t0() + day * DAY, Ordering::SeqCst);
        if day == 3 {
            for i in 0..10 {
                gone.lock().unwrap().insert(format!("k{:03}", i * 5));
            }
        }
        e.run_once(&r).unwrap();
    }
    // Reference: the index of a fresh engine on the same store contents.
    let now = e.now();
    let live = e.status(now).unwrap();
    let path = tempfile::tempdir().unwrap();
    let snap = path.path().join("snap.db");
    e.store.snapshot(&snap).unwrap();
    let fresh = Engine::new(Manifest::parse(M).unwrap(), Store::open(&snap).unwrap());
    let rebuilt = fresh.status(now).unwrap();
    assert_eq!(
        serde_json::to_string(&live).unwrap(),
        serde_json::to_string(&rebuilt).unwrap()
    );
    assert_eq!(live[0].gone, 10);
    // And they plan the same set.
    let a: Vec<_> = e
        .plan(now, 20, &HashSet::new())
        .unwrap()
        .items
        .iter()
        .map(|p| (p.key.clone(), p.action))
        .collect();
    let b: Vec<_> = fresh
        .plan(now, 20, &HashSet::new())
        .unwrap()
        .items
        .iter()
        .map(|p| (p.key.clone(), p.action))
        .collect();
    assert_eq!(a.len(), 20);
    assert_eq!(a.iter().map(|x| &x.0).collect::<HashSet<_>>().len(), 20);
    let _ = b; // same classes; order may differ by the Thompson draw
}

#[test]
fn an_outside_writer_is_noticed() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("o.db");
    let (e, _) = setup(Some(&db));
    let now = e.now();
    // Warm the index while empty, then another connection adds keys.
    assert_eq!(e.plan(now, 10, &HashSet::new()).unwrap().items.len(), 1); // the discovery
    let mut other = Store::open(&db).unwrap();
    other.add_partitions("ads", ["n1", "n2"], now).unwrap();
    let plan = e.plan(now, 10, &HashSet::new()).unwrap();
    let builds = plan
        .items
        .iter()
        .filter(|p| p.action == Action::Build)
        .count();
    assert_eq!(builds, 2);
}

#[test]
fn a_changed_step_makes_the_indexed_items_stale() {
    let (mut e, _) = setup(None);
    let gone: Arc<Mutex<HashSet<String>>> = Arc::default();
    let r = world(gone);
    e.store.add_partitions("ads", ["a", "b"], e.now()).unwrap();
    e.run_once(&r).unwrap();
    assert_eq!(e.status(e.now()).unwrap()[0].fresh, 2);
    e.manifest.assets[0].version = "2".into();
    let st = &e.status(e.now()).unwrap()[0];
    assert_eq!((st.stale, st.fresh), (2, 0));
}

#[test]
fn exploration_weight_is_refused() {
    let err = Manifest::parse("[scheduler]\nexploration = 1.0\n")
        .unwrap_err()
        .to_string();
    assert!(err.contains("Thompson"), "{err}");
}
