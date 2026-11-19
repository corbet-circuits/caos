// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! Step execution: the `StepRunner` seam, the subprocess runner (the
//! production one) and a closure runner (tests, embedding).
//!
//! Step contract. stdin: one JSON object
//! `{asset, partition, inputs_fingerprint, attempt, action}`. stdout: one JSON object
//! `{status, output_uri, output_hash, rows, cost_units, resource?, new_keys?}`;
//! `resource` names the external resource the cost units were spent against;
//! `new_keys` is the answer of a discovery action; `cost_secs` (optional)
//! overrides the measured wall time as the action's cost; `born_at` (optional,
//! Unix seconds) is the item's birth in the world when the step knows it. `status` is `"ok"`
//! for success, `"gone"` when the item no longer exists in the world (it stops
//! being scheduled and keeps its history), anything else (plus optional `error`) is a failure.

use crate::store::StepOutput;
use serde::Deserialize;
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct StepTask {
    pub asset: String,
    pub partition: String,
    pub fingerprint: String,
    pub attempt: u32,
    pub command: String,
    pub args: Vec<String>,
    pub timeout_secs: i64,
    /// A discovery action: the reply lists `new_keys` and needs no output hash.
    pub discover: bool,
}

/// Failure of a step, with the cost it still consumed (if it said so).
#[derive(Debug, Clone)]
pub struct StepFailure {
    pub error: String,
    pub cost_units: i64,
    pub resource: Option<String>,
}

impl StepFailure {
    pub fn new(error: impl Into<String>) -> Self {
        StepFailure {
            error: error.into(),
            cost_units: 0,
            resource: None,
        }
    }
}

pub trait StepRunner: Send + Sync {
    fn run(&self, task: &StepTask) -> Result<StepOutput, StepFailure>;
}

/// Run a closure in-process instead of a subprocess.
pub struct FnRunner<F>(pub F);

impl<F> StepRunner for FnRunner<F>
where
    F: Fn(&StepTask) -> Result<StepOutput, StepFailure> + Send + Sync,
{
    fn run(&self, task: &StepTask) -> Result<StepOutput, StepFailure> {
        (self.0)(task)
    }
}

#[derive(Deserialize)]
struct Reply {
    status: String,
    #[serde(default)]
    output_uri: String,
    #[serde(default)]
    output_hash: String,
    #[serde(default)]
    rows: i64,
    #[serde(default)]
    cost_units: i64,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    resource: Option<String>,
    #[serde(default)]
    new_keys: Vec<String>,
    #[serde(default)]
    cost_secs: Option<f64>,
    #[serde(default)]
    born_at: Option<i64>,
}

const MAX_STDOUT: usize = 1 << 20;

pub struct SubprocessRunner;

impl StepRunner for SubprocessRunner {
    fn run(&self, t: &StepTask) -> Result<StepOutput, StepFailure> {
        let input = serde_json::json!({
            "asset": t.asset, "partition": t.partition,
            "inputs_fingerprint": t.fingerprint, "attempt": t.attempt,
            "action": if t.discover { "discover" } else { "build" },
        })
        .to_string();
        let mut child = Command::new(&t.command)
            .args(&t.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| StepFailure::new(format!("spawn {}: {e}", t.command)))?;
        // Feed stdin and drain stdout on threads so a chatty step cannot deadlock.
        let mut stdin = child.stdin.take();
        let writer = std::thread::spawn(move || {
            if let Some(s) = stdin.as_mut() {
                let _ = s.write_all(input.as_bytes());
            }
        });
        let mut stdout = child.stdout.take();
        let reader = std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(s) = stdout.as_mut() {
                let _ = s.take(MAX_STDOUT as u64).read_to_end(&mut buf);
            }
            buf
        });
        let deadline = Instant::now() + Duration::from_secs(t.timeout_secs.max(1) as u64);
        let status = loop {
            match child.try_wait() {
                Ok(Some(s)) => break Ok(s),
                Ok(None) if Instant::now() >= deadline => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Err(format!("timeout after {}s", t.timeout_secs));
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(5)),
                Err(e) => break Err(format!("wait: {e}")),
            }
        };
        let _ = writer.join();
        let out = reader.join().unwrap_or_default();
        let status = status.map_err(StepFailure::new)?;
        let reply: Reply = serde_json::from_slice(&out)
            .map_err(|e| StepFailure::new(format!("bad step reply (exit {status}): {e}")))?;
        if reply.status == "gone" {
            // The world no longer has this item. Not a failure: the engine
            // marks it gone and stops scheduling it.
            return Ok(StepOutput {
                cost_units: reply.cost_units,
                resource: reply.resource,
                gone: true,
                cost_secs: reply.cost_secs,
                ..Default::default()
            });
        }
        if reply.status != "ok" {
            return Err(StepFailure {
                error: reply
                    .error
                    .unwrap_or_else(|| format!("step status {}", reply.status)),
                cost_units: reply.cost_units,
                resource: reply.resource,
            });
        }
        if !status.success() {
            return Err(StepFailure {
                error: format!("exit {status}"),
                cost_units: reply.cost_units,
                resource: reply.resource,
            });
        }
        if t.discover {
            return Ok(StepOutput {
                cost_units: reply.cost_units,
                resource: reply.resource,
                new_keys: reply.new_keys,
                cost_secs: reply.cost_secs,
                ..Default::default()
            });
        }
        // A step without an output hash is identified by its output URI.
        let output_hash = if reply.output_hash.is_empty() {
            if reply.output_uri.is_empty() {
                return Err(StepFailure::new(
                    "reply has neither output_hash nor output_uri",
                ));
            }
            crate::util::sha_hex(&[&reply.output_uri])
        } else {
            reply.output_hash
        };
        Ok(StepOutput {
            output_uri: reply.output_uri,
            output_hash,
            rows: reply.rows,
            cost_units: reply.cost_units,
            resource: reply.resource,
            new_keys: Vec::new(),
            gone: false,
            cost_secs: reply.cost_secs,
            born_at: reply.born_at,
        })
    }
}
