// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! `same_group` dependencies: an item depends on its own upstream item and on
//! every sibling of the upstream group it belongs to.

use sporewright_reconcile::engine::Engine;
use sporewright_reconcile::lineage::Lineage;
use sporewright_reconcile::manifest::Manifest;
use sporewright_reconcile::runner::{FnRunner, StepFailure, StepTask};
use sporewright_reconcile::store::{StepOutput, Store};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const M: &str = r#"[settings]
batch_size = 100
[[asset]]
name = "up"
retries = 1
partition = { kind = "static", keys = ["k1", "k2", "k3", "k4"] }
step = { command = "true" }
[[asset]]
name = "down"
deps = [{ asset = "up", mode = "same_group" }]
partition = { kind = "static", keys = ["k1", "k2", "k3", "k4"] }
step = { command = "true" }
"#;

#[derive(Default)]
struct World {
    /// Output version per upstream key (part of its hash).
    ver: HashMap<String, u32>,
    /// Keys of `up` that fail.
    fail: Vec<String>,
    /// Keys of `up` that are refused.
    refuse: Vec<String>,
    calls: HashMap<String, usize>,
}

type Shared = Arc<Mutex<World>>;

fn runner(
    w: Shared,
) -> FnRunner<impl Fn(&StepTask) -> Result<StepOutput, StepFailure> + Send + Sync> {
    FnRunner(move |t: &StepTask| {
        let mut w = w.lock().unwrap();
        *w.calls
            .entry(format!("{}/{}", t.asset, t.partition))
            .or_default() += 1;
        if t.asset == "up" && w.fail.contains(&t.partition) {
            return Err(StepFailure::new("down"));
        }
        if t.asset == "up" && w.refuse.contains(&t.partition) {
            return Ok(StepOutput {
                refused: Some("nope".into()),
                ..Default::default()
            });
        }
        let v = w.ver.get(&t.partition).copied().unwrap_or(1);
        Ok(StepOutput {
            output_uri: format!("mem://{}/{}", t.asset, t.partition),
            output_hash: format!("{}-{}-{v}", t.asset, t.partition),
            rows: 1,
            ..Default::default()
        })
    })
}

fn calls(w: &Shared, k: &str) -> usize {
    w.lock().unwrap().calls.get(k).copied().unwrap_or(0)
}

fn engine() -> Engine {
    let mut e = Engine::new(Manifest::parse(M).unwrap(), Store::open_memory().unwrap());
    e.sync().unwrap();
    // g1 = {k1, k2}, g2 = {k3}; k4 has no group (its own group).
    e.store
        .set_groups("up", &[("k1", "g1"), ("k2", "g1"), ("k3", "g2")])
        .unwrap();
    e
}

#[test]
fn a_sibling_change_makes_the_dependent_stale_and_other_groups_are_unaffected() {
    let w = Shared::default();
    let r = runner(w.clone());
    let mut e = engine();
    let s = e.run_once(&r).unwrap();
    assert_eq!((s.ok, s.failed), (8, 0));
    // A change in k2 reaches down/k1 and down/k2 (group g1), nothing else.
    w.lock().unwrap().ver.insert("k2".into(), 2);
    e.store.backfill("up", Some("k2"), Some("k2")).unwrap();
    e.run_once(&r).unwrap();
    assert_eq!(calls(&w, "up/k2"), 2);
    assert_eq!(calls(&w, "down/k1"), 2);
    assert_eq!(calls(&w, "down/k2"), 2);
    assert_eq!(calls(&w, "down/k3"), 1);
    assert_eq!(calls(&w, "down/k4"), 1);
    // The ungrouped k4 is its own group: only down/k4 follows it.
    w.lock().unwrap().ver.insert("k4".into(), 2);
    e.store.backfill("up", Some("k4"), Some("k4")).unwrap();
    e.run_once(&r).unwrap();
    assert_eq!(calls(&w, "down/k4"), 2);
    assert_eq!(calls(&w, "down/k1"), 2);
    assert_eq!(calls(&w, "down/k3"), 1);
    // A rebuild with an unchanged output (early cutoff) changes nothing downstream.
    e.store.backfill("up", Some("k3"), Some("k3")).unwrap();
    e.run_once(&r).unwrap();
    assert_eq!(calls(&w, "up/k3"), 2);
    assert_eq!(calls(&w, "down/k3"), 1);
}

#[test]
fn a_pending_sibling_blocks_only_its_group() {
    let w = Shared::default();
    w.lock().unwrap().fail.push("k2".into());
    let r = runner(w.clone());
    let mut e = engine();
    e.run_once(&r).unwrap();
    // up/k2 is waiting for a retry (pending): g1 is blocked, g2 and k4 are not.
    let st = e.status(e.now()).unwrap();
    let down = st.iter().find(|s| s.asset == "down").unwrap();
    assert_eq!((down.fresh, down.blocked), (2, 2));
    assert_eq!(calls(&w, "down/k1"), 0);
    assert_eq!(calls(&w, "down/k3"), 1);
    // The sibling recovers: the whole group builds.
    w.lock().unwrap().fail.clear();
    let later = e.now() + 100;
    let mut e = e.with_clock(move || later);
    e.run_once(&r).unwrap();
    assert_eq!(calls(&w, "down/k1"), 1);
    assert_eq!(calls(&w, "down/k2"), 1);
    let st = e.status(e.now()).unwrap();
    assert_eq!(st.iter().find(|s| s.asset == "down").unwrap().fresh, 4);
}

#[test]
fn a_refused_upstream_item_leaves_its_group_siblings_running() {
    let w = Shared::default();
    w.lock().unwrap().refuse.push("k1".into());
    let r = runner(w.clone());
    let mut e = engine();
    let s = e.run_once(&r).unwrap();
    assert_eq!((s.refused, s.failed), (1, 0));
    let st = e.status(e.now()).unwrap();
    let down = st.iter().find(|s| s.asset == "down").unwrap();
    // down/k1 is upstream-refused; down/k2 (same group, own item built) runs.
    assert_eq!((down.upstream_refused, down.fresh, down.blocked), (1, 3, 0));
    assert_eq!(calls(&w, "down/k1"), 0);
    assert_eq!(calls(&w, "down/k2"), 1);
}

#[test]
fn a_reported_group_replaces_the_stored_one_and_none_keeps_it() {
    let mut st = Store::open_memory().unwrap();
    st.add_partitions("up", ["k1"], 1).unwrap();
    let out = |g: Option<&str>| StepOutput {
        output_hash: "h".into(),
        group: g.map(String::from),
        ..Default::default()
    };
    let group = |st: &Store| st.load_partitions("up").unwrap()[0].group_key.clone();
    for (rep, want) in [(Some("x"), "x"), (None, "x"), (Some("y"), "y")] {
        let id = st.begin_runs(&[("up", "k1", 1)], 2).unwrap()[0];
        st.commit_success(id, "up", "k1", "fp", &out(rep), None, 3)
            .unwrap();
        assert_eq!(group(&st).as_deref(), Some(want));
    }
}

#[test]
fn set_groups_counts_as_a_state_change() {
    let mut st = Store::open_memory().unwrap();
    st.add_partitions("up", ["k1"], 1).unwrap();
    let before = st.gens();
    assert_eq!(st.set_groups("up", &[("k1", "g")]).unwrap(), 1);
    assert!(st.gens().state > before.state);
}

#[test]
fn the_lineage_input_of_a_same_group_dependency_is_the_upstream_asset() {
    let dir = tempfile::tempdir().unwrap();
    let lin = dir.path().join("l.jsonl");
    let w = Shared::default();
    let mut e = engine().with_lineage(Lineage::open(&lin, "t").unwrap());
    e.run_once(&runner(w)).unwrap();
    let text = std::fs::read_to_string(&lin).unwrap();
    let ev: Vec<serde_json::Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let down = ev
        .iter()
        .find(|e| {
            e["job"]["name"]
                .as_str()
                .is_some_and(|n| n.contains("down"))
                && e["eventType"] == "START"
        })
        .expect("a START for down");
    assert_eq!(down["inputs"][0]["name"], "up");
}

#[test]
fn same_group_needs_equal_partition_kinds() {
    let bad = r#"[[asset]]
name = "up"
partition = { kind = "static", keys = ["a"] }
step = { command = "true" }
[[asset]]
name = "down"
deps = [{ asset = "up", mode = "same_group" }]
partition = { kind = "dynamic", key = "id" }
step = { command = "true" }
"#;
    let err = Manifest::parse(bad).unwrap_err().to_string();
    assert!(err.contains("same_group"), "{err}");
    // It is never the default mode between equal kinds.
    let m = Manifest::parse(M.replace(", mode = \"same_group\"", "").as_str()).unwrap();
    let d = m.resolved_deps(1);
    assert_eq!(d[0].mode, sporewright_reconcile::manifest::DepMode::SameKey);
}
