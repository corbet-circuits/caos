// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! Real subprocess steps: the stdin/stdout contract, timeout and lineage.

use sporewright_reconcile::engine::Engine;
use sporewright_reconcile::lineage::Lineage;
use sporewright_reconcile::manifest::Manifest;
use sporewright_reconcile::runner::SubprocessRunner;
use sporewright_reconcile::store::Store;

fn manifest(dir: &std::path::Path) -> String {
    // The step echoes the partition it was handed into its output.
    let script = dir.join("ok.sh");
    std::fs::write(
        &script,
        "read -r line\np=$(printf %s \"$line\" | sed 's/.*\"partition\":\"\\([^\"]*\\)\".*/\\1/')\nprintf '{\"status\":\"ok\",\"output_uri\":\"mem://%s\",\"output_hash\":\"h-%s\",\"rows\":2,\"cost_units\":3}' \"$p\" \"$p\"\n",
    )
    .unwrap();
    format!(
        r#"[settings]
step_timeout = "3s"
[[asset]]
name = "good"
partition = {{ kind = "static", keys = ["p1", "p2"] }}
observes = true
step = {{ command = "sh", args = [{script:?}] }}
[[asset]]
name = "slow"
observes = true
step = {{ command = "sh", args = ["-c", "sleep 30"] }}
[[asset]]
name = "garbage"
observes = true
step = {{ command = "sh", args = ["-c", "echo not json"] }}
"#
    )
}

#[test]
fn subprocess_contract_timeout_and_lineage() {
    let dir = tempfile::tempdir().unwrap();
    let m = Manifest::parse(&manifest(dir.path())).unwrap();
    let lin = dir.path().join("lineage.jsonl");
    let mut e = Engine::new(m, Store::open_memory().unwrap())
        .with_lineage(Lineage::open(&lin, "test").unwrap());
    let t = std::time::Instant::now();
    let s = e.run_once(&SubprocessRunner).unwrap();
    assert_eq!((s.ok, s.failed), (2, 2));
    // A 3 s timeout against a 30 s sleep: the good steps keep a wide margin on a loaded machine
    // (a 1 s timeout also killed the quick `sh | sed` step under a parallel workspace test run),
    // and the slow one is still provably cut short.
    assert!(
        t.elapsed().as_secs() < 20,
        "the sleeping step was killed at its timeout"
    );
    let ch = e.store.outbox_read("o", 10).unwrap();
    assert_eq!(ch.len(), 2);
    let mut hs: Vec<_> = ch
        .iter()
        .map(|c| c.payload["output_hash"].as_str().unwrap().to_string())
        .collect();
    hs.sort();
    assert_eq!(hs, ["h-p1", "h-p2"]); // completion order is not key order
    let errs: Vec<String> = {
        let mut st = e
            .store
            .conn()
            .prepare("SELECT error FROM runs WHERE status='failed' ORDER BY asset")
            .unwrap();
        st.query_map([], |r| r.get(0))
            .unwrap()
            .map(|x| x.unwrap())
            .collect()
    };
    assert!(errs[0].contains("bad step reply"));
    assert!(errs[1].contains("timeout"));
    let text = std::fs::read_to_string(&lin).unwrap();
    let events: Vec<serde_json::Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let n = |ty: &str| events.iter().filter(|e| e["eventType"] == ty).count();
    assert_eq!((n("START"), n("COMPLETE"), n("FAIL")), (4, 2, 2));
    let c = events
        .iter()
        .find(|e| e["eventType"] == "COMPLETE")
        .unwrap();
    assert_eq!(
        c["outputs"][0]["outputFacets"]["outputStatistics"]["rowCount"],
        2
    );
    assert_eq!(c["run"]["runId"].as_str().unwrap().len(), 36);
}
