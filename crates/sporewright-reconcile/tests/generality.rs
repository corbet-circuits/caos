// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! Generality check: an invented use with no product vocabulary. A set of
//! dataset versions must stay fresh: `source_version` (one partition per
//! dataset) feeds `converted` (same key), which feeds `catalog` (fan-in).
//! Nothing in the core changes for this.

use sporewright_reconcile::engine::Engine;
use sporewright_reconcile::manifest::Manifest;
use sporewright_reconcile::runner::{FnRunner, StepFailure, StepTask};
use sporewright_reconcile::store::{StepOutput, Store};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

const M: &str = r#"
[[asset]]
name = "source_version"
partition = { kind = "static", keys = ["census", "weather", "tides"] }
observes = true
step = { command = "probe" }

[[asset]]
name = "converted"
deps = ["source_version"]
partition = { kind = "static", keys = ["census", "weather", "tides"] }
step = { command = "convert" }

[[asset]]
name = "catalog"
deps = [{ asset = "converted", mode = "all" }]
step = { command = "publish" }
"#;

#[test]
fn dataset_versions_stay_fresh() {
    let mut e = Engine::new(Manifest::parse(M).unwrap(), Store::open_memory().unwrap());
    let versions: Arc<Mutex<HashMap<String, String>>> = Arc::default();
    let v = versions.clone();
    let r = FnRunner(move |t: &StepTask| -> Result<StepOutput, StepFailure> {
        let hash = match t.asset.as_str() {
            "source_version" => v
                .lock()
                .unwrap()
                .get(&t.partition)
                .cloned()
                .unwrap_or_else(|| "1".into()),
            other => format!("{other}:{}", t.fingerprint),
        };
        Ok(StepOutput {
            output_uri: format!("mem://{}/{}", t.asset, t.partition),
            output_hash: hash,
            rows: 0,
            cost_units: 0,
            ..Default::default()
        })
    });
    assert_eq!(e.run_once(&r).unwrap().ok, 3 + 3 + 1);
    // no minimum gain, so the idle pass spends its capacity on
    // re-checking the three observed versions; nothing changed, nothing rebuilds.
    let idle = e.run_once(&r).unwrap();
    assert_eq!((idle.planned, idle.changed), (3, 0));

    // "weather" publishes version 2: only its conversion and the catalog rerun.
    versions
        .lock()
        .unwrap()
        .insert("weather".into(), "2".into());
    e.store
        .backfill("source_version", Some("weather"), Some("weather"))
        .unwrap();
    let s = e.run_once(&r).unwrap();
    // 2 other re-checks fill the pass beside the 3 forced builds.
    assert_eq!((s.ok, s.changed), (5, 3));
    let changes = e.store.outbox_read("mirror", 100).unwrap();
    assert_eq!(changes.iter().filter(|c| c.kind == "updated").count(), 3);
}
