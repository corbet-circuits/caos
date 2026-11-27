// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! Batch steps: one call for all the items of an asset in a plan batch, with
//! every item settled on its own.

use sporewright_reconcile::engine::Engine;
use sporewright_reconcile::lineage::Lineage;
use sporewright_reconcile::manifest::Manifest;
use sporewright_reconcile::runner::{
    BatchFnRunner, BatchResults, StepFailure, StepRunner, StepTask, SubprocessRunner,
};
use sporewright_reconcile::store::{StepOutput, Store};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

fn manifest(batch: bool, keys: &str) -> String {
    format!(
        r#"[settings]
batch_size = 100
[[asset]]
name = "items"
partition = {{ kind = "static", keys = [{keys}] }}
step = {{ command = "true", batch = {batch} }}
"#
    )
}

fn engine(text: &str) -> Engine {
    Engine::new(
        Manifest::parse(text).unwrap(),
        Store::open_memory().unwrap(),
    )
}

fn ok(t: &StepTask) -> StepOutput {
    StepOutput {
        output_uri: format!("mem://{}", t.partition),
        output_hash: format!("h-{}", t.partition),
        rows: 1,
        ..Default::default()
    }
}

#[test]
fn one_call_serves_all_items_of_the_plan_batch() {
    let mut e = engine(&manifest(true, r#""k1","k2","k3","k4""#));
    let sizes = Mutex::new(Vec::new());
    let r = BatchFnRunner(|ts: &[StepTask]| -> Result<BatchResults, StepFailure> {
        sizes.lock().unwrap().push(ts.len());
        Ok(ts.iter().map(|t| Ok(ok(t))).collect())
    });
    let s = e.run_once(&r).unwrap();
    assert_eq!((s.ok, s.failed, s.changed), (4, 0, 4));
    assert_eq!(*sizes.lock().unwrap(), vec![4]);
    assert_eq!(e.status(e.now()).unwrap()[0].fresh, 4);
    // Lineage and outbox per item.
    assert_eq!(e.store.outbox_read("t", 100).unwrap().len(), 4);
}

#[test]
fn every_item_is_settled_on_its_own() {
    let dir = tempfile::tempdir().unwrap();
    let lin = dir.path().join("l.jsonl");
    let mut e = engine(&manifest(true, r#""k1","k2","k3","k4""#))
        .with_lineage(Lineage::open(&lin, "t").unwrap());
    let r = BatchFnRunner(|ts: &[StepTask]| -> Result<BatchResults, StepFailure> {
        Ok(ts
            .iter()
            .map(|t| match t.partition.as_str() {
                "k2" => Err(StepFailure::new("boom")),
                "k3" => Ok(StepOutput {
                    refused: Some("not_supported".into()),
                    ..Default::default()
                }),
                "k4" => Ok(StepOutput {
                    gone: true,
                    ..Default::default()
                }),
                _ => Ok(ok(t)),
            })
            .collect())
    });
    let s = e.run_once(&r).unwrap();
    assert_eq!((s.ok, s.failed, s.refused, s.gone), (2, 1, 1, 1));
    let st = &e.status(e.now()).unwrap()[0];
    assert_eq!((st.fresh, st.failed, st.refused, st.gone), (1, 1, 1, 1));
    let text = std::fs::read_to_string(&lin).unwrap();
    let n = |ty: &str| {
        text.lines()
            .filter(|l| l.contains(&format!("\"{ty}\"")))
            .count()
    };
    assert_eq!((n("START"), n("COMPLETE"), n("FAIL")), (4, 3, 1));
}

#[test]
fn a_whole_call_error_fails_every_item_and_splits_its_cost() {
    let mut e = engine(&manifest(true, r#""k1","k2","k3""#));
    let r = BatchFnRunner(|_: &[StepTask]| -> Result<BatchResults, StepFailure> {
        Err(StepFailure {
            error: "upstream down".into(),
            cost_units: 10,
            resource: Some("r".into()),
        })
    });
    let s = e.run_once(&r).unwrap();
    assert_eq!((s.ok, s.failed), (0, 3));
    let day = e.now().div_euclid(86_400);
    assert_eq!(e.store.budget_used("r", day).unwrap(), 10);
    let errs: i64 = e
        .store
        .conn()
        .query_row(
            "SELECT count(*) FROM runs WHERE status='failed' AND error='upstream down'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(errs, 3);
}

#[test]
fn wall_time_is_divided_over_the_items_unless_one_states_its_cost() {
    let mut e = engine(&manifest(true, r#""k1","k2","k3""#));
    let r = BatchFnRunner(|ts: &[StepTask]| -> Result<BatchResults, StepFailure> {
        std::thread::sleep(std::time::Duration::from_millis(300));
        Ok(ts.iter().map(|t| Ok(ok(t))).collect())
    });
    let t0 = std::time::Instant::now();
    e.run_once(&r).unwrap();
    let total = t0.elapsed().as_secs_f64();
    let st = e.store.action_stat("items", "run").unwrap().unwrap();
    assert_eq!(st.n, 3);
    assert!(st.ema_secs >= 0.1 - 1e-9, "{}", st.ema_secs);
    assert!(st.ema_secs <= total / 3.0 + 1e-6, "{} {total}", st.ema_secs);
    // A stated cost wins over the measured share.
    let mut e = engine(&manifest(true, r#""k1""#));
    let r = BatchFnRunner(|ts: &[StepTask]| -> Result<BatchResults, StepFailure> {
        Ok(ts
            .iter()
            .map(|t| {
                Ok(StepOutput {
                    cost_secs: Some(5.0),
                    ..ok(t)
                })
            })
            .collect())
    });
    e.run_once(&r).unwrap();
    let st = e.store.action_stat("items", "run").unwrap().unwrap();
    assert_eq!(st.ema_secs, 5.0);
}

#[test]
fn a_wrong_result_count_fails_the_whole_call() {
    let mut e = engine(&manifest(true, r#""k1","k2""#));
    let r = BatchFnRunner(|ts: &[StepTask]| -> Result<BatchResults, StepFailure> {
        Ok(vec![Ok(ok(&ts[0]))])
    });
    let s = e.run_once(&r).unwrap();
    assert_eq!((s.ok, s.failed), (0, 2));
}

/// Counts calls to `run` and `run_batch`.
#[derive(Default)]
struct Counting {
    run: AtomicUsize,
    batch: AtomicUsize,
}
impl StepRunner for Counting {
    fn run(&self, t: &StepTask) -> Result<StepOutput, StepFailure> {
        self.run.fetch_add(1, Ordering::SeqCst);
        Ok(ok(t))
    }
    fn run_batch(&self, ts: &[StepTask]) -> Result<BatchResults, StepFailure> {
        self.batch.fetch_add(1, Ordering::SeqCst);
        Ok(ts.iter().map(|t| Ok(ok(t))).collect())
    }
}

#[test]
fn units_of_one_still_use_run() {
    let r = Counting::default();
    let mut e = engine(&manifest(false, r#""k1","k2","k3""#));
    let s = e.run_once(&r).unwrap();
    assert_eq!(s.ok, 3);
    assert_eq!(r.run.load(Ordering::SeqCst), 3);
    assert_eq!(r.batch.load(Ordering::SeqCst), 0);
    // A batch asset goes through run_batch, even with a single item.
    let r = Counting::default();
    let mut e = engine(&manifest(true, r#""k1""#));
    e.run_once(&r).unwrap();
    assert_eq!(
        (r.run.load(Ordering::SeqCst), r.batch.load(Ordering::SeqCst)),
        (0, 1)
    );
    // The default run_batch calls run once per task.
    struct OnlyRun(AtomicUsize);
    impl StepRunner for OnlyRun {
        fn run(&self, t: &StepTask) -> Result<StepOutput, StepFailure> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(ok(t))
        }
    }
    let r = OnlyRun(AtomicUsize::new(0));
    let mut e = engine(&manifest(true, r#""k1","k2""#));
    assert_eq!(e.run_once(&r).unwrap().ok, 2);
    assert_eq!(r.0.load(Ordering::SeqCst), 2);
}

#[test]
fn two_batch_assets_make_two_calls() {
    let text = r#"[[asset]]
name = "a"
partition = { kind = "static", keys = ["k1", "k2"] }
step = { command = "true", batch = true }
[[asset]]
name = "b"
partition = { kind = "static", keys = ["k1", "k2"] }
step = { command = "true", batch = true }
"#;
    let r = Counting::default();
    let mut e = engine(text);
    assert_eq!(e.run_once(&r).unwrap().ok, 4);
    assert_eq!(r.batch.load(Ordering::SeqCst), 2);
}

#[test]
fn the_manifest_rules() {
    let bad = r#"[[asset]]
name = "a"
partition = { kind = "dynamic", key = "id" }
step = { command = "true" }
discover = { command = "true", batch = true }
"#;
    let err = Manifest::parse(bad).unwrap_err().to_string();
    assert!(err.contains("discover"), "{err}");
    let job = r#"[[job]]
name = "j"
step = { command = "true", batch = true }
need = "cpu"
"#;
    assert!(Manifest::parse(job).unwrap().assets[0].step.batch);
}

fn script_manifest(
    dir: &std::path::Path,
    script: &str,
    timeout: &str,
) -> (String, std::path::PathBuf) {
    let sh = dir.join("step.sh");
    std::fs::write(&sh, script).unwrap();
    let seen = dir.join("stdin.json");
    let m = format!(
        r#"[settings]
step_timeout = "{timeout}"
[[asset]]
name = "items"
partition = {{ kind = "static", keys = ["p1","p2","p3","p4","p5","p6"] }}
step = {{ command = "sh", args = [{sh:?}, {seen:?}], batch = true }}
"#
    );
    (m, seen)
}

#[test]
fn a_subprocess_batch_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let reply = r#"{"results":[
{"partition":"p1","status":"ok","output_uri":"mem://p1","output_hash":"h1","rows":3,"cost_units":1,"group":"g"},
{"partition":"p2","status":"error","error":"bad input"},
{"partition":"p3","status":"refused","reason":"too_short"},
{"partition":"p4","status":"gone"},
{"partition":"p6","status":"ok","output_hash":"a"},
{"partition":"p6","status":"ok","output_hash":"b"},
{"partition":"zz","status":"ok","output_hash":"x"}],
"cost_units":7,"resource":"r"}"#
        .replace('\n', "");
    let script = format!("cat > \"$1\"\nprintf '%s' '{reply}'\n");
    let (m, seen) = script_manifest(dir.path(), &script, "5s");
    let mut e = engine(&m);
    let s = e.run_once(&SubprocessRunner).unwrap();
    // p1 ok, p4 gone; p2, p5 (missing), p6 (duplicate) failed; p3 refused.
    assert_eq!((s.ok, s.failed, s.refused, s.gone), (2, 3, 1, 1));
    // One process, one request with all six items.
    let req: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&seen).unwrap()).unwrap();
    assert_eq!(req["asset"], "items");
    assert_eq!(req["action"], "build");
    let items = req["items"].as_array().unwrap();
    assert_eq!(items.len(), 6);
    assert!(
        items
            .iter()
            .all(|i| i["inputs_fingerprint"].is_string() && i["attempt"] == 1)
    );
    let errs: Vec<(String, String)> = {
        let mut st = e
            .store
            .conn()
            .prepare("SELECT partition_key, error FROM runs WHERE status='failed' ORDER BY partition_key")
            .unwrap();
        st.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .map(|x| x.unwrap())
            .collect()
    };
    assert_eq!(errs.len(), 3);
    assert_eq!(errs[0], ("p2".into(), "bad input".into()));
    assert_eq!(errs[1], ("p5".into(), "missing from batch reply".into()));
    assert_eq!(errs[2].0, "p6");
    assert!(errs[2].1.contains("duplicate"));
    // The call-level 7 units: 2 for the first item, 1 for the others; item p1
    // also stated 1 of its own: 3 in all for it. All against `r`.
    let day = e.now().div_euclid(86_400);
    assert_eq!(e.store.budget_used("r", day).unwrap(), 8);
    // The ok item stored its output and its group.
    let rows = e.store.load_partitions("items").unwrap();
    let p1 = rows.iter().find(|r| r.key == "p1").unwrap();
    assert_eq!(p1.output_hash.as_deref(), Some("h1"));
    assert_eq!(p1.group_key.as_deref(), Some("g"));
    let p3 = rows.iter().find(|r| r.key == "p3").unwrap();
    assert_eq!(p3.refused.as_deref(), Some("too_short"));
}

#[test]
fn a_subprocess_batch_that_cannot_answer_fails_every_item() {
    let dir = tempfile::tempdir().unwrap();
    let (m, _) = script_manifest(dir.path(), "cat >/dev/null\necho not json\n", "5s");
    let mut e = engine(&m);
    let s = e.run_once(&SubprocessRunner).unwrap();
    assert_eq!((s.ok, s.failed), (0, 6));
    let err: String = e
        .store
        .conn()
        .query_row(
            "SELECT error FROM runs WHERE status='failed' LIMIT 1",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert!(err.contains("bad batch reply"), "{err}");
}

#[test]
fn a_subprocess_batch_times_out_as_one_call() {
    let dir = tempfile::tempdir().unwrap();
    let (m, _) = script_manifest(dir.path(), "exec sleep 30\n", "1s");
    let mut e = engine(&m);
    let t = std::time::Instant::now();
    let s = e.run_once(&SubprocessRunner).unwrap();
    assert_eq!((s.ok, s.failed), (0, 6));
    assert!(t.elapsed().as_secs() < 20);
    let err: String = e
        .store
        .conn()
        .query_row(
            "SELECT error FROM runs WHERE status='failed' LIMIT 1",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert!(err.contains("timeout"), "{err}");
}

#[test]
fn one_item_that_breaks_the_call_does_not_park_the_others() {
    let text = r#"[settings]
batch_size = 100
backoff_base = "1s"
[[asset]]
name = "items"
partition = { kind = "static", keys = ["k1", "k2", "k3"] }
step = { command = "true", batch = true }
retries = 2
"#;
    let clock = std::sync::Arc::new(std::sync::atomic::AtomicI64::new(1_700_000_000));
    let c = clock.clone();
    let mut e = engine(text).with_clock(move || c.load(Ordering::SeqCst));
    let sizes = Mutex::new(Vec::new());
    // Any call that carries k2 dies as a whole (a crash of the step process).
    let r = BatchFnRunner(|ts: &[StepTask]| -> Result<BatchResults, StepFailure> {
        sizes.lock().unwrap().push(ts.len());
        if ts.iter().any(|t| t.partition == "k2") {
            return Err(StepFailure::new("exit 139"));
        }
        Ok(ts.iter().map(|t| Ok(ok(t))).collect())
    });
    for _ in 0..6 {
        e.run_once(&r).unwrap();
        clock.fetch_add(3_600, Ordering::SeqCst);
    }
    let st = &e.status(e.now()).unwrap()[0];
    assert_eq!((st.fresh, st.failed), (2, 1), "{st:?}");
    let rows = e.store.load_partitions("items").unwrap();
    let built: Vec<&str> = rows
        .iter()
        .filter(|r| r.output_hash.is_some())
        .map(|r| r.key.as_str())
        .collect();
    assert_eq!(built, ["k1", "k3"]);
    // First call with all three, then retries one item per call.
    let sizes = sizes.lock().unwrap();
    assert_eq!(sizes[0], 3);
    assert!(sizes[1..].iter().all(|&n| n == 1), "{sizes:?}");
}

#[test]
fn the_reply_cap_counts_per_item() {
    let dir = tempfile::tempdir().unwrap();
    // Six items, 300 KB of output URI each: 1.8 MB in all, above 1 MiB but
    // within 1 MiB per item.
    let big = "x".repeat(300_000);
    let results: Vec<String> = (1..=6)
        .map(|i| format!(r#"{{"partition":"p{i}","status":"ok","output_uri":"mem://{big}{i}"}}"#))
        .collect();
    let reply = format!(r#"{{"results":[{}]}}"#, results.join(","));
    let file = dir.path().join("reply.json");
    std::fs::write(&file, &reply).unwrap();
    let script = format!("cat > \"$1\"\ncat {file:?}\n");
    let (m, _) = script_manifest(dir.path(), &script, "20s");
    let mut e = engine(&m);
    let s = e.run_once(&SubprocessRunner).unwrap();
    assert_eq!((s.ok, s.failed), (6, 0));
    // Above 1 MiB per item the reply is cut and said to be cut.
    let dir = tempfile::tempdir().unwrap();
    let huge = format!(r#"{{"results":[],"pad":"{}"}}"#, "y".repeat(7 << 20));
    let file = dir.path().join("reply.json");
    std::fs::write(&file, &huge).unwrap();
    let script = format!("cat > \"$1\"\ncat {file:?}\n");
    let (m, _) = script_manifest(dir.path(), &script, "20s");
    let mut e = engine(&m);
    let s = e.run_once(&SubprocessRunner).unwrap();
    assert_eq!((s.ok, s.failed), (0, 6));
    let err: String = e
        .store
        .conn()
        .query_row(
            "SELECT error FROM runs WHERE status='failed' LIMIT 1",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert!(
        err.contains("reply larger than") && err.contains("cut"),
        "{err}"
    );
}
