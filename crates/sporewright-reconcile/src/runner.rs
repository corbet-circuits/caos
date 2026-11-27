// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! Step execution: the `StepRunner` seam, the subprocess runner (the
//! production one) and closure runners (tests, embedding).
//!
//! Step contract. stdin: one JSON object
//! `{asset, partition, inputs_fingerprint, attempt, action}`. stdout: one JSON object
//! `{status, output_uri, output_hash, rows, cost_units, resource?, new_keys?}`;
//! `resource` names the external resource the cost units were spent against;
//! `new_keys` is the answer of a discovery action; `cost_secs` (optional)
//! overrides the measured wall time as the action's cost; `born_at` (optional,
//! Unix seconds) is the item's birth in the world when the step knows it;
//! `group` (optional) names the group the item belongs to (see `same_group`).
//! `status` is `"ok"` for success, `"gone"` when the item no longer exists in
//! the world (it stops being scheduled and keeps its history), `"refused"`
//! (with `reason`, a code matching `[a-z0-9_.:-]{1,64}`) when the step declines
//! to build the item for its current inputs (recorded, not retried until the
//! inputs change), anything else (plus optional `error`) is a failure.
//!
//! Batch contract (an asset whose step sets `batch = true`). One child process
//! per call. stdin: `{asset, action:"build", items:[{partition,
//! inputs_fingerprint, attempt}...]}`. stdout: `{results:[{partition, status,
//! ...single-reply fields, reason?, group?}...], cost_units?, resource?,
//! cost_secs?}`. Every result is judged exactly like a single reply. A task
//! absent from `results` fails ("missing from batch reply"), a partition listed
//! twice fails, unknown partitions are ignored. Call-level `cost_units` are
//! divided evenly over the items (remainder to the first), call-level
//! `resource` applies to items that state none, call-level `cost_secs` is
//! divided evenly over items that state no `cost_secs`. A timeout, a spawn
//! error or an unparsable reply fails the whole call; an item on a retry is
//! then sent in a call of its own, so one bad item cannot park the others.
//! A reply may hold 1 MiB per item of the call; a longer one is cut and fails
//! as "reply larger than ... (cut)".

use crate::store::StepOutput;
use serde::Deserialize;
use std::io::{Read, Write};
use std::process::{Command, ExitStatus, Stdio};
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

/// The outcomes of one batch call, one per task in task order.
pub type BatchResults = Vec<Result<StepOutput, StepFailure>>;

pub trait StepRunner: Send + Sync {
    fn run(&self, task: &StepTask) -> Result<StepOutput, StepFailure>;

    /// Build several items of one asset in one call. On `Ok` the vector has
    /// exactly one entry per task, in task order; `Err` means the whole call
    /// failed. The default runs the tasks one by one.
    fn run_batch(&self, tasks: &[StepTask]) -> Result<BatchResults, StepFailure> {
        Ok(tasks.iter().map(|t| self.run(t)).collect())
    }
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

/// Run a closure over a whole batch in-process; `run` passes a batch of one.
pub struct BatchFnRunner<F>(pub F);

impl<F> StepRunner for BatchFnRunner<F>
where
    F: Fn(&[StepTask]) -> Result<BatchResults, StepFailure> + Send + Sync,
{
    fn run(&self, task: &StepTask) -> Result<StepOutput, StepFailure> {
        match (self.0)(std::slice::from_ref(task)) {
            Ok(mut v) if v.len() == 1 => v.remove(0),
            Ok(v) => Err(StepFailure::new(format!(
                "batch closure returned {} results for 1 task",
                v.len()
            ))),
            Err(e) => Err(e),
        }
    }

    fn run_batch(&self, tasks: &[StepTask]) -> Result<BatchResults, StepFailure> {
        (self.0)(tasks)
    }
}

#[derive(Deserialize)]
struct Reply {
    #[serde(default)]
    partition: String,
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
    #[serde(default)]
    reason: Option<String>,
    #[serde(default)]
    group: Option<String>,
}

#[derive(Deserialize)]
struct BatchReply {
    results: Vec<Reply>,
    #[serde(default)]
    cost_units: i64,
    #[serde(default)]
    resource: Option<String>,
    #[serde(default)]
    cost_secs: Option<f64>,
}

/// A refusal code: `[a-z0-9_.:-]{1,64}`.
pub fn valid_reason(r: &str) -> bool {
    (1..=64).contains(&r.len())
        && r.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"_.:-".contains(&b))
}

/// The reply cap: per item, so a batch call may answer with `n` times this.
const MAX_STDOUT: usize = 1 << 20;

pub struct SubprocessRunner;

/// Spawn the command, feed `input`, drain stdout (capped) and wait with a
/// timeout. Feeding and draining run on threads so a chatty step cannot deadlock.
fn exec(t: &StepTask, input: String, cap: usize) -> Result<(Vec<u8>, ExitStatus), StepFailure> {
    let mut child = Command::new(&t.command)
        .args(&t.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| StepFailure::new(format!("spawn {}: {e}", t.command)))?;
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
            // One byte past the cap tells a cut reply from one that fits.
            let _ = s.take(cap as u64 + 1).read_to_end(&mut buf);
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
    if out.len() > cap {
        return Err(StepFailure::new(format!(
            "reply larger than {cap} bytes (cut)"
        )));
    }
    Ok((out, status))
}

/// Judge one reply (single or one batch result): the one place that decides
/// what a status means.
fn judge(reply: Reply, status: ExitStatus, discover: bool) -> Result<StepOutput, StepFailure> {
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
    if reply.status == "refused" {
        let reason = reply.reason.unwrap_or_default();
        if !valid_reason(&reason) {
            return Err(StepFailure {
                error: "invalid refusal reason".into(),
                cost_units: reply.cost_units,
                resource: reply.resource,
            });
        }
        return Ok(StepOutput {
            cost_units: reply.cost_units,
            resource: reply.resource,
            cost_secs: reply.cost_secs,
            refused: Some(reason),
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
    if discover {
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
        refused: None,
        group: reply.group,
    })
}

impl StepRunner for SubprocessRunner {
    fn run(&self, t: &StepTask) -> Result<StepOutput, StepFailure> {
        let input = serde_json::json!({
            "asset": t.asset, "partition": t.partition,
            "inputs_fingerprint": t.fingerprint, "attempt": t.attempt,
            "action": if t.discover { "discover" } else { "build" },
        })
        .to_string();
        let (out, status) = exec(t, input, MAX_STDOUT)?;
        let reply: Reply = serde_json::from_slice(&out)
            .map_err(|e| StepFailure::new(format!("bad step reply (exit {status}): {e}")))?;
        judge(reply, status, t.discover)
    }

    fn run_batch(&self, tasks: &[StepTask]) -> Result<BatchResults, StepFailure> {
        let Some(first) = tasks.first() else {
            return Ok(Vec::new());
        };
        let items: Vec<_> = tasks
            .iter()
            .map(|t| {
                serde_json::json!({
                    "partition": t.partition,
                    "inputs_fingerprint": t.fingerprint,
                    "attempt": t.attempt,
                })
            })
            .collect();
        let input = serde_json::json!({
            "asset": first.asset, "action": "build", "items": items,
        })
        .to_string();
        let (out, status) = exec(first, input, MAX_STDOUT.saturating_mul(tasks.len()))?;
        let reply: BatchReply = serde_json::from_slice(&out)
            .map_err(|e| StepFailure::new(format!("bad batch reply (exit {status}): {e}")))?;
        let n = tasks.len() as i64;
        let mut by_key: std::collections::HashMap<String, Vec<Reply>> =
            std::collections::HashMap::new();
        for r in reply.results {
            by_key.entry(r.partition.clone()).or_default().push(r);
        }
        let mut res: BatchResults = tasks
            .iter()
            .map(|t| match by_key.remove(&t.partition) {
                None => Err(StepFailure::new("missing from batch reply")),
                Some(mut v) if v.len() == 1 => judge(v.remove(0), status, false),
                Some(_) => Err(StepFailure::new("duplicate in batch reply")),
            })
            .collect();
        // Call-level cost: units split evenly (remainder to the first item),
        // seconds split over the items that state none, resource as default.
        let (each, rem) = (reply.cost_units / n, reply.cost_units % n);
        let secs_each = reply.cost_secs.map(|c| c / n as f64);
        for (i, r) in res.iter_mut().enumerate() {
            let units = each + if i == 0 { rem } else { 0 };
            match r {
                Ok(o) => {
                    o.cost_units += units;
                    if o.resource.is_none() {
                        o.resource = reply.resource.clone();
                    }
                    if o.cost_secs.is_none() {
                        o.cost_secs = secs_each;
                    }
                }
                Err(f) => {
                    f.cost_units += units;
                    if f.resource.is_none() {
                        f.resource = reply.resource.clone();
                    }
                }
            }
        }
        Ok(res)
    }
}
