// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! Synthetic scale benchmark (offline): `cargo run --release --example bench -- DIR [N]`.
//! 50,000 dynamic partitions in one asset, a fan-in asset behind it, in-process steps.

use sporewright_reconcile::engine::Engine;
use sporewright_reconcile::manifest::Manifest;
use sporewright_reconcile::runner::{FnRunner, StepTask};
use sporewright_reconcile::store::{StepOutput, Store};
use std::collections::HashSet;
use std::time::Instant;

fn rss() -> String {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let f = |k: &str| {
        s.lines()
            .find(|l| l.starts_with(k))
            .unwrap_or("")
            .split_whitespace()
            .nth(1)
            .unwrap_or("?")
            .to_string()
    };
    format!("VmRSS={} kB VmHWM={} kB", f("VmRSS:"), f("VmHWM:"))
}

fn main() {
    let mut a = std::env::args().skip(1);
    let dir = std::path::PathBuf::from(a.next().expect("dir"));
    let n: usize = a.next().map(|x| x.parse().unwrap()).unwrap_or(50_000);
    if a.next().as_deref() == Some("synthetic") {
        std::fs::create_dir_all(&dir).unwrap();
        synthetic(&dir, n);
        return;
    }
    std::fs::create_dir_all(&dir).unwrap();
    let db = dir.join("bench.db");
    let _ = std::fs::remove_file(&db);
    let m = Manifest::parse(
        r#"[settings]
max_concurrency = 1
batch_size = 1000
max_runs_per_pass = 1000000
[[asset]]
name = "entity"
partition = { kind = "dynamic", key = "entity_id" }
observes = true
step = { command = "true" }
[[asset]]
name = "roles"
deps = [{ asset = "entity", mode = "all" }]
partition = { kind = "time", window = "daily", start = "2026-01-01" }
step = { command = "true" }
"#,
    )
    .unwrap();
    let mut e = Engine::new(m, Store::open(&db).unwrap());
    println!("start            {}", rss());
    let t = Instant::now();
    e.store
        .add_partitions("entity", (0..n).map(|i| format!("c{i:07}")), e.now())
        .unwrap();
    e.sync().unwrap();
    println!("insert {n} keys  {:?}  {}", t.elapsed(), rss());
    let t = Instant::now();
    let p = e.plan(e.now(), 1000, &HashSet::new()).unwrap();
    println!(
        "plan (all stale) {:?} runnable={} listed={}  {}",
        t.elapsed(),
        p.runnable_total,
        p.items.len(),
        rss()
    );
    let r = FnRunner(|t: &StepTask| {
        Ok(StepOutput {
            output_uri: format!("mem://{}", t.partition),
            output_hash: format!("h{}", t.partition),
            rows: 1,
            cost_units: 0,
            ..Default::default()
        })
    });
    let t = Instant::now();
    let s = e.run_once(&r).unwrap();
    println!(
        "full pass        {:?} ok={} batches={}  {}",
        t.elapsed(),
        s.ok,
        s.batches,
        rss()
    );
    let t = Instant::now();
    let p = e.plan(e.now(), 1000, &HashSet::new()).unwrap();
    println!(
        "plan (all fresh) {:?} runnable={}  {}",
        t.elapsed(),
        p.runnable_total,
        rss()
    );
    let t = Instant::now();
    let st = e.status(e.now()).unwrap();
    println!(
        "status           {:?} {}",
        t.elapsed(),
        serde_json::to_string(&st).unwrap()
    );
    let sz = |p: &std::path::Path| std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
    println!("db {} B, wal {} B", sz(&db), sz(&dir.join("bench.db-wal")));
}

/// Scheduling at scale: `n` already built items of an observing asset with
/// varied ages and change counts, written straight into the store (no steps
/// run), then one ranked plan of the best 1000. Offline.
fn synthetic(dir: &std::path::Path, n: usize) {
    use sporewright_reconcile::util::sha_hex;
    let db = dir.join("synthetic.db");
    let _ = std::fs::remove_file(&db);
    let m = Manifest::parse(
        r#"[settings]
batch_size = 1000
max_runs_per_pass = 1000
[[asset]]
name = "ads"
partition = { kind = "dynamic", key = "ad_id" }
observes = true
step = { command = "true" }
discover = { command = "true" }
"#,
    )
    .unwrap();
    let mut e = Engine::new(m, Store::open(&db).unwrap());
    let now = e.now();
    let keys: Vec<String> = (0..n).map(|i| format!("a{i:08}")).collect();
    e.store.add_partitions("ads", &keys, now).unwrap();
    let base = sha_hex(&["ads", "1", "true", ""]);
    let mut x: u64 = 88172645463325252;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    e.store.conn().execute_batch("BEGIN").unwrap();
    {
        let mut st = e
            .store
            .conn()
            .prepare(
                "UPDATE partitions SET fingerprint=?2, output_hash='h', materialized_at=?3,
                   first_at=?4, obs=?5, chg=?6 WHERE asset='ads' AND key=?1",
            )
            .unwrap();
        for k in &keys {
            let fp = sha_hex(&[&base, k]);
            let age = (rnd() % (30 * 86_400)) as i64;
            let hist = (rnd() % (60 * 86_400)) as i64;
            st.execute(rusqlite::params![
                k,
                fp,
                now - age,
                now - age - hist,
                (rnd() % 20) as i64,
                (rnd() % 4) as i64
            ])
            .unwrap();
        }
    }
    e.store.conn().execute_batch("COMMIT").unwrap();
    println!("synthetic {n} items stored      {}", rss());
    // Baseline: everything but the index. Then the cold start builds it.
    let kb = |k: &str| -> i64 {
        let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        s.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|x| x.parse().ok())
            .unwrap_or(0)
    };
    let base_rss = kb("VmRSS:");
    let t = Instant::now();
    e.warm_index().unwrap();
    let cold = t.elapsed();
    println!(
        "COLD START (index build) {cold:?}  peak above baseline {:.1} MiB, steady {:.1} MiB, index records {:.1} MiB",
        (kb("VmHWM:") - base_rss) as f64 / 1024.0,
        (kb("VmRSS:") - base_rss) as f64 / 1024.0,
        e.index_bytes() as f64 / 1_048_576.0
    );
    let base_rss = kb("VmRSS:");
    let mut times = Vec::new();
    let mut items = 0;
    let mut horizon = 0.0;
    for _ in 0..7 {
        let t = Instant::now();
        let p = e.plan(now, 1000, &HashSet::new()).unwrap();
        times.push(t.elapsed().as_secs_f64() * 1e3);
        items = p.items.len();
        horizon = p.horizon_days;
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "PLAN n={n}: min {:.1} ms, median {:.1} ms, max {:.1} ms; items={items} horizon={horizon:.2}d; RSS above baseline {:.1} MiB",
        times[0],
        times[times.len() / 2],
        times[times.len() - 1],
        (kb("VmRSS:") - base_rss) as f64 / 1024.0
    );
    // A tick of the loop: commit a batch of results, then plan again.
    let r = FnRunner(|t: &StepTask| {
        Ok(StepOutput {
            output_uri: format!("mem://{}", t.partition),
            output_hash: "h".into(),
            rows: 1,
            ..Default::default()
        })
    });
    let t = Instant::now();
    let s = e.run_once(&r).unwrap();
    println!(
        "one 1000-item batch (plan + run + commit) {:?} ok={}",
        t.elapsed(),
        s.ok
    );
    let t = Instant::now();
    let p = e.plan(e.now(), 1000, &HashSet::new()).unwrap();
    println!(
        "plan after the batch {:?} items={}  {}",
        t.elapsed(),
        p.items.len(),
        rss()
    );
}
