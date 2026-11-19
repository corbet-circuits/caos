// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! sporewright-reconcile CLI.

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use sporewright_reconcile::engine::{Engine, Plan};
use sporewright_reconcile::lineage::Lineage;
use sporewright_reconcile::manifest::Manifest;
use sporewright_reconcile::runner::SubprocessRunner;
use sporewright_reconcile::store::Store;
use sporewright_reconcile::util::parse_duration;
use std::collections::HashSet;
use std::io::{BufRead, Write};
use std::path::PathBuf;

#[derive(Parser)]
#[command(version, about = "Lean declarative asset reconciler")]
struct Cli {
    /// SQLite state file.
    #[arg(long, global = true, default_value = "sporewright-reconcile.db")]
    db: PathBuf,
    /// Asset manifest (TOML).
    #[arg(long, global = true, default_value = "assets.toml")]
    manifest: PathBuf,
    /// Append OpenLineage run events (JSONL) to this file.
    #[arg(long, global = true)]
    lineage: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Show what would run now (dry).
    Plan {
        #[arg(long, default_value_t = 50)]
        limit: usize,
        #[arg(long)]
        json: bool,
    },
    /// One reconcile pass.
    RunOnce,
    /// Reconcile in a loop, sleeping between passes. No external polling.
    Serve {
        #[arg(long, default_value = "60s")]
        interval: String,
    },
    /// Fresh/stale counts per asset.
    Status {
        #[arg(long)]
        json: bool,
    },
    /// Manage dynamic partitions.
    Partitions {
        #[command(subcommand)]
        cmd: PartCmd,
    },
    /// Mark a partition range stale (inclusive string range).
    Backfill {
        #[arg(long)]
        asset: String,
        #[arg(long)]
        from: Option<String>,
        #[arg(long)]
        to: Option<String>,
    },
    /// Read and acknowledge the change log.
    Outbox {
        #[command(subcommand)]
        cmd: OutboxCmd,
    },
    /// Consistent copy of the state file (VACUUM INTO).
    Snapshot {
        #[arg(long)]
        to: PathBuf,
    },
}

#[derive(Subcommand)]
enum PartCmd {
    /// Add one key (--key) or many from stdin (one per line).
    Add {
        #[arg(long)]
        asset: String,
        #[arg(long)]
        key: Option<String>,
    },
}

#[derive(Subcommand)]
enum OutboxCmd {
    /// Print changes after the output's cursor as JSON lines.
    Read {
        #[arg(long)]
        output: String,
        #[arg(long, default_value_t = 100)]
        limit: usize,
    },
    /// Advance the output's cursor.
    Ack {
        #[arg(long)]
        output: String,
        #[arg(long)]
        seq: i64,
    },
}

fn engine(cli: &Cli) -> Result<Engine> {
    let m = Manifest::load(&cli.manifest)?;
    let store = Store::open(&cli.db)?;
    let mut e = Engine::new(m, store);
    if let Some(p) = &cli.lineage {
        let ns = e.manifest.settings.namespace.clone();
        e = e.with_lineage(Lineage::open(p, &ns)?);
    }
    Ok(e)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match &cli.cmd {
        Cmd::Plan { limit, json } => {
            let mut e = engine(&cli)?;
            e.sync()?;
            let plan = e.plan(e.now(), *limit, &HashSet::new())?;
            print_plan(&plan, *json);
        }
        Cmd::RunOnce => {
            let mut e = engine(&cli)?;
            let s = e.run_once(&SubprocessRunner)?;
            println!("{}", serde_json::to_string(&s)?);
        }
        Cmd::Serve { interval } => {
            // Each pass runs in a child process (`run-once`): its heap dies with it,
            // so the long-lived parent idles at a few MiB however large the state is.
            let every = parse_duration(interval)?.max(1) as u64;
            let exe = std::env::current_exe()?;
            loop {
                let mut c = std::process::Command::new(&exe);
                c.arg("--db")
                    .arg(&cli.db)
                    .arg("--manifest")
                    .arg(&cli.manifest);
                if let Some(l) = &cli.lineage {
                    c.arg("--lineage").arg(l);
                }
                match c
                    .arg("run-once")
                    .stderr(std::process::Stdio::inherit())
                    .output()
                {
                    Ok(o) if o.status.success() => {
                        let s = String::from_utf8_lossy(&o.stdout);
                        if !s.contains("\"planned\":0,") {
                            eprintln!("pass: {}", s.trim());
                        }
                    }
                    Ok(o) => eprintln!("pass failed: {}", o.status),
                    Err(err) => eprintln!("pass failed to start: {err}"),
                }
                std::thread::sleep(std::time::Duration::from_secs(every));
            }
        }
        Cmd::Status { json } => {
            let mut e = engine(&cli)?;
            e.sync()?;
            let st = e.status(e.now())?;
            if *json {
                println!(
                    "{}",
                    serde_json::to_string(&serde_json::json!({ "assets": st }))?
                );
            } else {
                for s in st {
                    println!(
                        "{:<24} partitions={} fresh={} stale={} never={} backoff={} failed={} blocked={}",
                        s.asset,
                        s.partitions,
                        s.fresh,
                        s.stale,
                        s.never,
                        s.backoff,
                        s.failed,
                        s.blocked
                    );
                }
            }
        }
        Cmd::Partitions {
            cmd: PartCmd::Add { asset, key },
        } => {
            let mut e = engine(&cli)?;
            if e.manifest.asset(asset).is_none() {
                bail!("unknown asset {asset}");
            }
            let now = e.now();
            let keys: Vec<String> = match key {
                Some(k) => vec![k.clone()],
                None => std::io::stdin()
                    .lock()
                    .lines()
                    .collect::<std::io::Result<Vec<_>>>()?
                    .into_iter()
                    .map(|l| l.trim().to_string())
                    .filter(|l| !l.is_empty())
                    .collect(),
            };
            let n = e.store.add_partitions(asset, keys, now)?;
            println!("{n} new");
        }
        Cmd::Backfill { asset, from, to } => {
            let e = engine(&cli)?;
            let n = e.store.backfill(asset, from.as_deref(), to.as_deref())?;
            println!("{n} marked stale");
        }
        Cmd::Outbox {
            cmd: OutboxCmd::Read { output, limit },
        } => {
            let e = engine(&cli)?;
            let mut out = std::io::stdout().lock();
            for r in e.store.outbox_read(output, *limit)? {
                writeln!(out, "{}", serde_json::to_string(&r)?)?;
            }
        }
        Cmd::Outbox {
            cmd: OutboxCmd::Ack { output, seq },
        } => {
            let e = engine(&cli)?;
            let c = e.store.outbox_ack(output, *seq)?;
            println!("cursor {output} = {c}");
        }
        Cmd::Snapshot { to } => {
            let e = engine(&cli)?;
            e.store
                .snapshot(to)
                .with_context(|| format!("snapshot to {}", to.display()))?;
            println!("snapshot written to {}", to.display());
        }
    }
    Ok(())
}

fn print_plan(plan: &Plan, json: bool) {
    if json {
        let items: Vec<_> = plan
            .items
            .iter()
            .map(|p| serde_json::json!({"asset": p.asset, "partition": p.key, "reason": p.reason, "action": p.action, "score": p.score, "attempt": p.attempt}))
            .collect();
        println!(
            "{}",
            serde_json::json!({"runnable": plan.runnable_total, "capacity_held": plan.capacity_held, "slack_held": plan.slack_held, "horizon_days": plan.horizon_days, "items": items})
        );
        return;
    }
    for p in &plan.items {
        println!(
            "{}/{}  {:?}  {:?}  score={:.3e}",
            p.asset, p.key, p.action, p.reason, p.score
        );
    }
    println!(
        "{} to build, {} listed, {} held by unit limits, {} held for slack, horizon {:.2} d",
        plan.runnable_total,
        plan.items.len(),
        plan.capacity_held,
        plan.slack_held,
        plan.horizon_days
    );
}
