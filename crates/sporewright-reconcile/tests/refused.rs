// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! The `refused` outcome: recorded against the fingerprint, not a failure,
//! not retried until the inputs change or the item is backfilled.

use sporewright_reconcile::engine::Engine;
use sporewright_reconcile::manifest::Manifest;
use sporewright_reconcile::runner::{
    FnRunner, StepFailure, StepRunner, StepTask, SubprocessRunner,
};
use sporewright_reconcile::store::{StepOutput, Store};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

type Calls = Arc<Mutex<HashMap<String, usize>>>;

fn pool(version: &str) -> String {
    format!(
        r#"[settings]
batch_size = 100
[[asset]]
name = "items"
version = "{version}"
partition = {{ kind = "static", keys = ["k1", "k2", "k3"] }}
step = {{ command = "true" }}
"#
    )
}

fn engine(path: &std::path::Path, manifest: &str) -> Engine {
    Engine::new(
        Manifest::parse(manifest).unwrap(),
        Store::open(path).unwrap(),
    )
}

/// Refuses the keys in `refuse` (with `reason`), builds the rest; counts calls per `asset/key`.
fn runner(
    refuse: Arc<Mutex<HashSet<String>>>,
    reason: &'static str,
    calls: Calls,
) -> FnRunner<impl Fn(&StepTask) -> Result<StepOutput, StepFailure> + Send + Sync> {
    FnRunner(move |t: &StepTask| {
        *calls
            .lock()
            .unwrap()
            .entry(format!("{}/{}", t.asset, t.partition))
            .or_default() += 1;
        if refuse
            .lock()
            .unwrap()
            .contains(&format!("{}/{}", t.asset, t.partition))
        {
            return Ok(StepOutput {
                refused: Some(reason.into()),
                ..Default::default()
            });
        }
        Ok(StepOutput {
            output_uri: format!("mem://{}/{}", t.asset, t.partition),
            output_hash: format!("h-{}", t.partition),
            rows: 1,
            ..Default::default()
        })
    })
}

fn set(keys: &[&str]) -> Arc<Mutex<HashSet<String>>> {
    Arc::new(Mutex::new(keys.iter().map(|s| s.to_string()).collect()))
}

fn n(calls: &Calls, k: &str) -> usize {
    calls.lock().unwrap().get(k).copied().unwrap_or(0)
}

fn kinds(e: &Engine) -> Vec<String> {
    e.store
        .outbox_read("t", 1000)
        .unwrap()
        .into_iter()
        .map(|c| c.kind)
        .collect()
}

#[test]
fn a_refusal_is_recorded_and_not_retried() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("s.db");
    let mut e = engine(&db, &pool("1"));
    let calls = Calls::default();
    let r = runner(set(&["items/k2"]), "too_short", calls.clone());
    let s = e.run_once(&r).unwrap();
    assert_eq!((s.ok, s.failed, s.refused), (2, 0, 1));
    let st = &e.status(e.now()).unwrap()[0];
    assert_eq!((st.fresh, st.refused, st.never, st.stale), (2, 1, 0, 0));
    // Stored: reason against the fingerprint, no output.
    let rows = e.store.load_partitions("items").unwrap();
    let k2 = rows.iter().find(|r| r.key == "k2").unwrap();
    assert_eq!(k2.refused.as_deref(), Some("too_short"));
    assert!(k2.output_hash.is_none() && k2.fingerprint.is_some());
    // One outbox row of kind refused, with the reason.
    let log = e.store.outbox_read("t", 100).unwrap();
    let refused: Vec<_> = log.iter().filter(|c| c.kind == "refused").collect();
    assert_eq!(refused.len(), 1);
    assert_eq!(refused[0].payload["reason"], "too_short");
    assert_eq!(refused[0].payload["partition"], "k2");
    // The run is closed as refused.
    let runs: i64 = e
        .store
        .conn()
        .query_row(
            "SELECT count(*) FROM runs WHERE status='refused'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(runs, 1);
    // The next pass, and a fresh engine on the same file, never run it again.
    let s = e.run_once(&r).unwrap();
    assert_eq!(s.planned, 0);
    let mut e2 = engine(&db, &pool("1"));
    assert_eq!(e2.run_once(&r).unwrap().planned, 0);
    assert!(
        e2.plan(e2.now(), 100, &HashSet::new())
            .unwrap()
            .items
            .is_empty()
    );
    assert_eq!(n(&calls, "items/k2"), 1);
}

#[test]
fn a_version_bump_retries_a_refused_item() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("s.db");
    let calls = Calls::default();
    let mut e = engine(&db, &pool("1"));
    let r = runner(set(&["items/k2"]), "too_short", calls.clone());
    e.run_once(&r).unwrap();
    // Still refused under the new version: a new fingerprint, so a new outbox row.
    let mut e2 = engine(&db, &pool("2"));
    let s = e2.run_once(&r).unwrap();
    assert_eq!(s.refused, 1);
    assert_eq!(n(&calls, "items/k2"), 2);
    assert_eq!(kinds(&e2).iter().filter(|k| *k == "refused").count(), 2);
    // Another bump and the world is fine now: the refusal clears.
    let mut e3 = engine(&db, &pool("3"));
    let ok = runner(set(&[]), "x", calls.clone());
    let s = e3.run_once(&ok).unwrap();
    assert_eq!((s.refused, s.failed), (0, 0));
    let st = &e3.status(e3.now()).unwrap()[0];
    assert_eq!((st.fresh, st.refused), (3, 0));
    let rows = e3.store.load_partitions("items").unwrap();
    assert!(rows.iter().all(|r| r.refused.is_none()));
}

#[test]
fn a_backfill_retries_a_refused_item_and_the_same_refusal_adds_no_second_row() {
    let dir = tempfile::tempdir().unwrap();
    let mut e = engine(&dir.path().join("s.db"), &pool("1"));
    let calls = Calls::default();
    let r = runner(set(&["items/k2"]), "too_short", calls.clone());
    e.run_once(&r).unwrap();
    e.store.backfill("items", None, None).unwrap();
    let s = e.run_once(&r).unwrap();
    assert_eq!(s.refused, 1);
    assert_eq!(n(&calls, "items/k2"), 2);
    // Same asset, key, fingerprint and reason: one outbox row only.
    assert_eq!(kinds(&e).iter().filter(|k| *k == "refused").count(), 1);
    // Backfill and the world accepts it now.
    e.store.backfill("items", Some("k2"), Some("k2")).unwrap();
    let ok = runner(set(&[]), "x", calls.clone());
    let s = e.run_once(&ok).unwrap();
    assert_eq!((s.ok, s.refused), (1, 0));
    assert_eq!(e.status(e.now()).unwrap()[0].fresh, 3);
}

const CHAIN: &str = r#"[settings]
batch_size = 100
[[asset]]
name = "a"
partition = { kind = "static", keys = ["k1", "k2"] }
step = { command = "true" }
[[asset]]
name = "b"
deps = ["a"]
partition = { kind = "static", keys = ["k1", "k2"] }
step = { command = "true" }
[[asset]]
name = "c"
deps = [{ asset = "a", mode = "all" }]
step = { command = "true" }
"#;

#[test]
fn dependents_of_a_refused_item() {
    let mut e = Engine::new(
        Manifest::parse(CHAIN).unwrap(),
        Store::open_memory().unwrap(),
    );
    let calls = Calls::default();
    let refuse = set(&["a/k2"]);
    let r = runner(refuse.clone(), "unsupported", calls.clone());
    let s = e.run_once(&r).unwrap();
    assert_eq!(s.refused, 1);
    assert_eq!(s.failed, 0);
    let st = e.status(e.now()).unwrap();
    let by = |n: &str| st.iter().find(|s| s.asset == n).unwrap();
    // same_key dependent: k1 built, k2 upstream-refused (not pending, not run).
    assert_eq!(
        (by("b").fresh, by("b").upstream_refused, by("b").blocked),
        (1, 1, 0)
    );
    assert_eq!(n(&calls, "b/k2"), 0);
    // all-mode dependent proceeds without the refused item.
    assert_eq!((by("c").fresh, by("c").blocked), (1, 0));
    assert_eq!(n(&calls, "c/_"), 1);
    // Nothing is re-run on the next pass.
    assert_eq!(e.run_once(&r).unwrap().planned, 0);
    // The upstream builds after a backfill: the dependent becomes runnable.
    refuse.lock().unwrap().clear();
    e.store.backfill("a", Some("k2"), Some("k2")).unwrap();
    let s = e.run_once(&r).unwrap();
    assert_eq!(s.failed, 0);
    let st = e.status(e.now()).unwrap();
    let by = |n: &str| st.iter().find(|s| s.asset == n).unwrap();
    assert_eq!((by("a").fresh, by("a").refused), (2, 0));
    assert_eq!((by("b").fresh, by("b").upstream_refused), (2, 0));
    assert_eq!(n(&calls, "b/k2"), 1);
    // The all-mode dependent saw the aggregate change and rebuilt.
    assert_eq!(n(&calls, "c/_"), 2);
}

#[test]
fn an_invalid_reason_is_a_failure() {
    for bad in ["Bad Reason", "", &"x".repeat(65)] {
        let mut e = Engine::new(
            Manifest::parse(&pool("1")).unwrap(),
            Store::open_memory().unwrap(),
        );
        let r = FnRunner(move |_: &StepTask| {
            Ok(StepOutput {
                refused: Some(bad.to_string()),
                ..Default::default()
            })
        });
        let s = e.run_once(&r).unwrap();
        assert_eq!(s.refused, 0, "{bad:?}");
        assert!(s.failed > 0, "{bad:?}");
        let err: String = e
            .store
            .conn()
            .query_row(
                "SELECT error FROM runs WHERE status='failed' LIMIT 1",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert!(err.contains("invalid refusal reason"), "{err}");
    }
}

#[test]
fn the_subprocess_contract_accepts_status_refused() {
    let manifest = |reply: &str| {
        format!(
            r#"[[asset]]
name = "items"
partition = {{ kind = "static", keys = ["k1"] }}
step = {{ command = "sh", args = ["-c", "printf '{reply}'"] }}
"#
        )
    };
    let good =
        manifest(r#"{\"status\":\"refused\",\"reason\":\"no.text:1_a-b\",\"cost_units\":2}"#);
    let mut e = Engine::new(
        Manifest::parse(&good).unwrap(),
        Store::open_memory().unwrap(),
    );
    let s = e.run_once(&SubprocessRunner).unwrap();
    assert_eq!((s.refused, s.failed, s.ok), (1, 0, 0));
    assert_eq!(e.status(e.now()).unwrap()[0].refused, 1);
    let bad = manifest(r#"{\"status\":\"refused\",\"reason\":\"Not Valid\"}"#);
    let mut e = Engine::new(
        Manifest::parse(&bad).unwrap(),
        Store::open_memory().unwrap(),
    );
    let s = e.run_once(&SubprocessRunner).unwrap();
    assert_eq!((s.refused, s.failed), (0, 1));
    let none = manifest(r#"{\"status\":\"refused\"}"#);
    let mut e = Engine::new(
        Manifest::parse(&none).unwrap(),
        Store::open_memory().unwrap(),
    );
    assert_eq!(e.run_once(&SubprocessRunner).unwrap().failed, 1);
    // The trait object seam is unchanged.
    let _: &dyn StepRunner = &SubprocessRunner;
}

#[test]
fn a_refused_item_of_an_observing_asset_is_not_rechecked() {
    let dir = tempfile::tempdir().unwrap();
    let text = r#"[settings]
batch_size = 100
[[asset]]
name = "items"
observes = true
partition = { kind = "static", keys = ["k1", "k2"] }
step = { command = "true" }
"#;
    let clock = Arc::new(std::sync::atomic::AtomicI64::new(1_700_000_000));
    let c = clock.clone();
    let mut e = engine(&dir.path().join("s.db"), text)
        .with_clock(move || c.load(std::sync::atomic::Ordering::SeqCst));
    let calls = Calls::default();
    let r = runner(set(&["items/k2"]), "out_of_scope", calls.clone());
    for _ in 0..5 {
        e.run_once(&r).unwrap();
        clock.fetch_add(30 * 86_400, std::sync::atomic::Ordering::SeqCst);
    }
    // k1 is re-checked as time passes; k2 was refused once and never again.
    assert!(n(&calls, "items/k1") > 1, "{calls:?}");
    assert_eq!(n(&calls, "items/k2"), 1);
    // A backfill is the way to look again.
    e.store.backfill("items", Some("k2"), Some("k2")).unwrap();
    e.run_once(&r).unwrap();
    assert_eq!(n(&calls, "items/k2"), 2);
}
