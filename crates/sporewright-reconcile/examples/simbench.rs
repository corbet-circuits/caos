// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! An offline scheduling simulation against this scheduler:
//! `cargo run --release --example simbench -- [fleet|drop|all] [PRE_DAYS]`.
//! Prints markdown tables (see README, "Matching the simulation").

#[path = "../tests/sim/mod.rs"]
mod sim;

use sim::*;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let what = a.get(1).map(String::as_str).unwrap_or("all");
    let pre: f64 = a.get(2).and_then(|x| x.parse().ok()).unwrap_or(10.0);
    if what == "quick" {
        let sc = Scenario {
            name: "quick 7".into(),
            n_src: 200,
            scale: 0.2,
            pre,
            days: 5.0,
            windows: vec![(2.0, 5.0)],
            fleet: Box::new(|_| 7),
            max_egress: 7,
            seed: 42,
        };
        print_header();
        print_rows(&sc.name, &run(&sc));
        return;
    }
    print_header();
    if what == "fleet" || what == "all" {
        for f in [3usize, 7, 15, 50] {
            let sc = Scenario {
                name: format!("fleet {f}"),
                n_src: 200,
                scale: 0.2,
                pre,
                days: 14.0,
                windows: vec![(3.0, 14.0)],
                fleet: Box::new(move |_| f),
                max_egress: f,
                seed: 42,
            };
            let t = std::time::Instant::now();
            let o = run(&sc);
            print_rows(&sc.name, &o);
            eprintln!(
                "{}: {:?}, {} fetches, plan mean {:.2} ms max {:.2} ms",
                sc.name,
                t.elapsed(),
                o.fetches,
                o.plan_ms_mean,
                o.plan_ms_max
            );
        }
    }
    if what == "drop" || what == "all" {
        let sc = Scenario {
            name: "drop 15-3-15".into(),
            n_src: 200,
            scale: 0.2,
            pre,
            days: 14.0,
            windows: vec![(2.0, 5.0), (5.0, 8.0), (8.0, 11.0), (11.0, 14.0)],
            fleet: Box::new(|t| if (5.0..8.0).contains(&t) { 3 } else { 15 }),
            max_egress: 15,
            seed: 42,
        };
        let t = std::time::Instant::now();
        let o = run(&sc);
        print_rows(&sc.name, &o);
        eprintln!("{}: {:?}, {} fetches", sc.name, t.elapsed(), o.fetches);
    }
}
