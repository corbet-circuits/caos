// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! The simulation port: a quick smoke run always; the full scenarios of
//! an offline scheduling study (fleets of 3, 7, 15, 50 and the capacity drop) with
//! `cargo run --release --example simbench`.

mod sim;

use sim::*;

#[test]
fn a_small_world_is_reached_politely() {
    let sc = Scenario {
        name: "smoke".into(),
        n_src: 40,
        scale: 0.04,
        pre: 3.0,
        days: 5.0,
        windows: vec![(2.0, 5.0)],
        fleet: Box::new(|_| 7),
        max_egress: 7,
        seed: 42,
    };
    let o = run(&sc);
    let r = &o.rows[0];
    eprintln!("{r:?} viol={} fetches={}", o.violations, o.fetches);
    assert_eq!(o.violations, 0, "politeness never violated");
    assert!(o.fetches > 500);
    assert!(r.cov > 90.0, "reach: {r:?}");
    assert!(r.fresh > 60.0, "freshness: {r:?}");
    assert!(
        r.disc_found > 90.0 && r.disc_mean < 12.0,
        "discovery: {r:?}"
    );
}
