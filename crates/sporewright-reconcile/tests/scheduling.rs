// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! Scheduling behaviour : gain per cost, capacity, discovery,
//! slack jobs. Fixtures only: in-memory SQLite, closure steps, a fixed clock.

use rusqlite::params;
use sporewright::planner::{Gamma, MeanSampler, Sampler};
use sporewright::slack::{FixedPressure, Psi};
use sporewright_reconcile::engine::{Action, Engine};
use sporewright_reconcile::manifest::Manifest;
use sporewright_reconcile::runner::{FnRunner, StepFailure, StepTask};
use sporewright_reconcile::store::{StepOutput, Store};
use sporewright_reconcile::util::days_from_civil;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, Ordering};

const DAY: i64 = 86_400;

fn t0() -> i64 {
    days_from_civil(2026, 11, 19) * DAY + 43_200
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

fn runner() -> FnRunner<impl Fn(&StepTask) -> Result<StepOutput, StepFailure> + Send + Sync> {
    FnRunner(|t: &StepTask| {
        Ok(StepOutput {
            output_uri: format!("mem://{}", t.partition),
            output_hash: "same".into(),
            rows: 1,
            ..Default::default()
        })
    })
}

fn keys(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("k{i:03}")).collect()
}

const OBSERVED: &str = r#"
[settings]
batch_size = 1000
max_runs_per_pass = 100000
[[asset]]
name = "o"
partition = { kind = "dynamic", key = "id" }
observes = true
step = { command = "true" }
"#;

fn plan_order(e: &Engine, limit: usize) -> Vec<(String, String, Action)> {
    e.plan(e.now(), limit, &HashSet::new())
        .unwrap()
        .items
        .into_iter()
        .map(|p| (p.asset, p.key, p.action))
        .collect()
}

#[test]
fn ranking_prefers_larger_expected_gain_and_lower_cost() {
    let (mut e, clock) = engine(
        r#"[settings]
batch_size = 1000
[capacity]
items_per_day = 1
[[asset]]
name = "cheap"
partition = { kind = "dynamic", key = "id" }
observes = true
step = { command = "true" }
[[asset]]
name = "dear"
partition = { kind = "dynamic", key = "id" }
observes = true
step = { command = "true" }"#,
    );
    for a in ["cheap", "dear"] {
        e.store.add_partitions(a, ["calm", "busy"], t0()).unwrap();
    }
    e.run_once(&runner()).unwrap();
    // History: item `busy` changed 6 times in 60 days of observation, `calm` never.
    for a in ["cheap", "dear"] {
        e.store
            .conn()
            .execute(
                "UPDATE partitions SET first_at=?3, obs=20, chg=?4 WHERE asset=?1 AND key=?2",
                params![a, "busy", t0() - 60 * DAY, 6],
            )
            .unwrap();
        e.store
            .conn()
            .execute(
                "UPDATE partitions SET first_at=?3, obs=20, chg=0 WHERE asset=?1 AND key=?2",
                params![a, "calm", t0() - 60 * DAY],
            )
            .unwrap();
    }
    // Measured cost: `dear` takes 50 times longer per action.
    let cfg = e.manifest.scheduler.clone();
    e.store
        .record_action(&cfg, "cheap", "run", 1.0, 0.0, None, 0, t0())
        .unwrap();
    e.store
        .record_action(&cfg, "dear", "run", 50.0, 0.0, None, 0, t0())
        .unwrap();
    clock.store(t0() + 3 * DAY, Ordering::SeqCst);
    let order = plan_order(&e, 10);
    let pos = |a: &str, k: &str| {
        order
            .iter()
            .position(|(x, y, _)| x == a && y == k)
            .unwrap_or_else(|| panic!("{a}/{k} not planned: {order:?}"))
    };
    assert!(order.iter().all(|(_, _, act)| *act == Action::Recheck));
    assert!(
        pos("cheap", "busy") < pos("cheap", "calm"),
        "higher rate first"
    );
    assert!(
        pos("cheap", "calm") < pos("dear", "busy") || pos("cheap", "busy") < pos("dear", "busy")
    );
    assert!(
        pos("cheap", "busy") < pos("dear", "busy"),
        "same gain, lower cost first"
    );
    assert!(
        pos("cheap", "calm") < pos("dear", "calm"),
        "same gain, lower cost first"
    );
}

#[test]
fn older_confirmation_ranks_first() {
    let (mut e, clock) = engine(OBSERVED);
    e.store.add_partitions("o", ["old", "new"], t0()).unwrap();
    e.run_once(&runner()).unwrap();
    clock.store(t0() + 10 * DAY, Ordering::SeqCst);
    e.store
        .conn()
        .execute(
            "UPDATE partitions SET materialized_at=?1 WHERE key='new'",
            [t0() + 9 * DAY],
        )
        .unwrap();
    let order = plan_order(&e, 10);
    assert_eq!(order[0].1, "old");
}

#[test]
fn more_capacity_processes_strictly_more_never_fewer() {
    let mut prev = 0;
    for cap in [5usize, 10, 20, 40, 80] {
        let (mut e, clock) = engine(OBSERVED);
        e.store.add_partitions("o", keys(100), t0()).unwrap();
        e.run_once(&runner()).unwrap();
        clock.store(t0() + 30 * DAY, Ordering::SeqCst);
        // The same declarations; only the capacity of the pass differs.
        e.manifest.settings.max_runs_per_pass = cap;
        let s = e.run_once(&runner()).unwrap();
        assert_eq!(s.rechecks, cap, "capacity {cap}");
        assert!(s.ok > prev, "{} > {prev}", s.ok);
        prev = s.ok;
    }
}

#[test]
fn tiny_gains_still_use_the_whole_pass() {
    let (mut e, clock) = engine(OBSERVED);
    e.store.add_partitions("o", keys(10), t0()).unwrap();
    e.run_once(&runner()).unwrap();
    clock.store(t0() + 60, Ordering::SeqCst);
    // no minimum gain; the pass spends its capacity even
    // when a minute-old observation has almost nothing to gain.
    assert_eq!(e.run_once(&runner()).unwrap().planned, 10, "a minute later");
}

const WITH_DISCOVERY: &str = r#"
[settings]
batch_size = 1000
max_runs_per_pass = 100000
[capacity]
items_per_day = 200
[[asset]]
name = "o"
partition = { kind = "dynamic", key = "id" }
observes = true
step = { command = "true" }
discover = { command = "true" }
"#;

/// A hopeful Thompson draw: the posterior mean plus `sds` standard deviations.
struct Hopeful(f64);
impl Sampler for Hopeful {
    fn uniform(&mut self) -> f64 {
        0.5
    }
    fn draw(&mut self, g: Gamma) -> f64 {
        g.mean() + self.0 * g.sd()
    }
}

fn discovery_setup(sampler: impl Sampler + 'static) -> Engine {
    let (e, clock) = engine(WITH_DISCOVERY);
    let mut e = e.with_sampler(sampler);
    e.store.add_partitions("o", keys(200), t0()).unwrap();
    e.run_once(&runner()).unwrap();
    clock.store(t0() + DAY, Ordering::SeqCst);
    // Every item: 60 days of history with 2 changes (a well-known rate).
    e.store
        .conn()
        .execute(
            "UPDATE partitions SET first_at=?1, obs=10, chg=2 WHERE asset='o'",
            [t0() - 60 * DAY],
        )
        .unwrap();
    // 30 days of discovery that found nothing; the last one 0.9 day ago.
    e.store
        .conn()
        .execute(
            "INSERT OR REPLACE INTO action_stats(asset,kind,n,ema_secs,ema_units,found,first_at,last_at)
             VALUES('o','discover',10,1.0,0.0,0,?1,?2)",
            params![t0() - 30 * DAY, t0() + DAY - DAY * 9 / 10],
        )
        .unwrap();
    // Measured run cost equal to the discovery's.
    e.store
        .conn()
        .execute(
            "INSERT OR REPLACE INTO action_stats(asset,kind,n,ema_secs,ema_units,found,first_at,last_at)
             VALUES('o','run',10,1.0,0.0,0,?1,?1)",
            params![t0()],
        )
        .unwrap();
    e
}

#[test]
fn thompson_sampling_keeps_discovery_from_starving() {
    // 200 equally promising re-checks and one discovery with a poor record.
    let greedy = discovery_setup(MeanSampler);
    let top = plan_order(&greedy, 1);
    assert_eq!(
        top[0].2,
        Action::Recheck,
        "pure exploitation starves discovery"
    );
    let explore = discovery_setup(Hopeful(3.0));
    let top = plan_order(&explore, 1);
    assert_eq!(top[0].2, Action::Discover, "a hopeful draw lifts it");
}

#[test]
fn discovery_adds_keys_and_they_are_built() {
    let (mut e, _) = engine(
        r#"[settings]
batch_size = 1000
[[asset]]
name = "o"
partition = { kind = "dynamic", key = "id" }
step = { command = "true" }
discover = { command = "true" }"#,
    );
    let r = FnRunner(|t: &StepTask| {
        if t.discover {
            Ok(StepOutput {
                new_keys: vec!["n1".into(), "n2".into(), "n3".into()],
                ..Default::default()
            })
        } else {
            Ok(StepOutput {
                output_hash: format!("h-{}", t.partition),
                ..Default::default()
            })
        }
    });
    let s = e.run_once(&r).unwrap();
    assert_eq!((s.discoveries, s.new_keys), (1, 3));
    // The new keys are built in the next pass of the same run, then nothing is left.
    assert_eq!(s.ok, 1 + 3);
    assert_eq!(
        e.store
            .conn()
            .query_row("SELECT count(*) FROM outbox", [], |r| r.get::<_, i64>(0))
            .unwrap(),
        3
    );
    let st = e.store.action_stat("o", "discover").unwrap().unwrap();
    assert_eq!(st.found, 3);
}

#[test]
fn early_cutoff_still_skips_downstream_and_rechecks_feed_the_rate() {
    let (mut e, clock) = engine(
        r#"[settings]
batch_size = 1000
[[asset]]
name = "o"
partition = { kind = "dynamic", key = "id" }
observes = true
step = { command = "true" }
[[asset]]
name = "d"
deps = ["o"]
partition = { kind = "dynamic", key = "id" }
step = { command = "true" }"#,
    );
    e.store.add_partitions("o", keys(3), t0()).unwrap();
    e.store.add_partitions("d", keys(3), t0()).unwrap();
    let r = runner();
    assert_eq!(e.run_once(&r).unwrap().ok, 6);
    clock.store(t0() + 30 * DAY, Ordering::SeqCst);
    // Re-checks find the same hash: no outbox row, downstream not touched.
    let s = e.run_once(&r).unwrap();
    assert_eq!((s.rechecks, s.changed, s.unchanged), (3, 0, 3));
    assert_eq!(
        e.store
            .conn()
            .query_row("SELECT count(*) FROM runs WHERE asset='d'", [], |r| r
                .get::<_, i64>(0))
            .unwrap(),
        3
    );
    // They counted as observations without changes.
    let (obs, chg): (i64, i64) = e
        .store
        .conn()
        .query_row(
            "SELECT sum(obs), sum(chg) FROM partitions WHERE asset='o'",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert_eq!((obs, chg), (3, 0));
    // A changed output is a change event and rebuilds downstream.
    clock.store(t0() + 60 * DAY, Ordering::SeqCst);
    let r2 = FnRunner(|t: &StepTask| {
        Ok(StepOutput {
            output_hash: format!("new-{}", t.asset),
            ..Default::default()
        })
    });
    let s = e.run_once(&r2).unwrap();
    assert_eq!(s.changed, 6, "3 world changes + 3 downstream rebuilds");
    let chg: i64 = e
        .store
        .conn()
        .query_row("SELECT sum(chg) FROM partitions WHERE asset='o'", [], |r| {
            r.get(0)
        })
        .unwrap();
    assert_eq!(chg, 3);
}

#[test]
fn unit_limits_are_measured_and_probe_first() {
    // A capped resource: the first run of an unmeasured action is a probe.
    let (mut e, _) = engine(
        r#"[settings]
batch_size = 1000
[capacity.units_per_day]
neurons = 100
[[asset]]
name = "n"
partition = { kind = "dynamic", key = "id" }
step = { command = "true" }"#,
    );
    e.store.add_partitions("n", keys(50), t0()).unwrap();
    let r = FnRunner(|t: &StepTask| {
        Ok(StepOutput {
            output_hash: format!("h-{}", t.partition),
            cost_units: 30,
            resource: Some("neurons".into()),
            ..Default::default()
        })
    });
    let s = e.run_once(&r).unwrap();
    assert_eq!(s.ok, 3, "30 + 30 + 30 fits 100, a fourth does not");
    assert!(s.capacity_held > 0);
}

// ---- slack jobs ------------------------------------------------------

const JOB: &str = r#"
[settings]
batch_size = 100
[[asset]]
name = "data"
step = { command = "true" }
[[job]]
name = "compact"
deps = ["data"]
need = "cpu"
step = { command = "true" }
"#;

fn pressure(cpu: f64) -> FixedPressure {
    FixedPressure {
        cpu: Some(Psi {
            some_avg10: cpu,
            full_avg10: 0.0,
        }),
        memory: None,
        io: None,
    }
}

#[test]
fn a_job_waits_for_slack_and_ages_in() {
    let (e, clock) = engine(JOB);
    let mut e = e.with_pressure(pressure(60.0));
    let s = e.run_once(&runner()).unwrap();
    assert_eq!(s.ok, 1, "only the data asset ran");
    assert_eq!(s.slack_held, 1, "the job is held while the cpu is busy");
    // Still busy half an hour later: the wait has started but is not long enough.
    clock.store(t0() + 1800, Ordering::SeqCst);
    assert_eq!(e.run_once(&runner()).unwrap().ok, 0);
    // limit(w) = 20 * (1 + w / 3600) passes 60 for w > 7200 s: it cannot starve.
    clock.store(t0() + 7300, Ordering::SeqCst);
    let s = e.run_once(&runner()).unwrap();
    assert_eq!((s.ok, s.slack_held), (1, 0));
    // Done: the job does not run again until its inputs change.
    clock.store(t0() + 9000, Ordering::SeqCst);
    assert_eq!(e.run_once(&runner()).unwrap().planned, 0);
}

#[test]
fn a_job_starts_at_once_when_idle() {
    let (e, _) = engine(JOB);
    let mut e = e.with_pressure(pressure(1.0));
    let s = e.run_once(&runner()).unwrap();
    assert_eq!((s.ok, s.slack_held), (2, 0));
}
