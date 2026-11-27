# sporewright-reconcile

A lean declarative asset reconciler: a TOML manifest of assets, SQLite state,
a transactional outbox of changes, a blocking scheduler that runs steps as
subprocesses. No UI, no network, no async runtime.

**Scheduling philosophy.** Nothing declares a deadline, a TTL or a worth. The
next action is the one with the highest expected gain per measured cost, and a
pass always spends its whole capacity (there is no minimum gain). Costs and
rates are measured from what the store observed, never declared.

```
sporewright-reconcile --db state.db --manifest assets.toml plan | run-once | serve | status [--json]
sporewright-reconcile partitions add --asset A --key K        # or keys on stdin
sporewright-reconcile backfill --asset A [--from K] [--to K]  # inclusive string range
sporewright-reconcile outbox read --output NAME --limit N     # JSON lines after the cursor
sporewright-reconcile outbox ack  --output NAME --seq N
sporewright-reconcile snapshot --to PATH                      # VACUUM INTO
sporewright-reconcile --lineage events.jsonl run-once         # OpenLineage JSONL
```

## Vocabulary (Dagster/Rivers compatible)

Declarations state STRUCTURE ONLY: what exists, what depends
on what, which actions are possible. No deadline, TTL, "fresh within X",
worth, cost or class can be declared; the manifest parser refuses them with an
error. The scheduler estimates gain and cost itself.

| Here | Dagster / Rivers |
|---|---|
| `[[asset]] name` | asset key |
| `partition` none / static / dynamic / time(daily) | partitions definition |
| `observes = true` (re-checking is a possible action) | (none; sensors) |
| `discover = {step}` (a dynamic asset can be asked for new keys) | dynamic partitions sensor |
| `deps` (`same_key`, `same_group`, `all`, `order_only`) | deps + partition mapping |
| `step = { batch = true }` (one call for all items of a plan batch) | a multi-asset op |
| `[[job]]` + `need = cpu|memory|uplink` | a plain job, started when the machine has idle capacity |
| `safety_floor` (optional, off by default; a bug guard, not a schedule) | (none) |
| `[capacity.units_per_day]` (machine-level, not per asset) | (none; a resource pool) |

## Step contract

stdin: `{asset, partition, inputs_fingerprint, attempt, action}` (`action` is
`build` or `discover`). stdout: `{status, output_uri, output_hash, rows,
cost_units, resource?, new_keys?, cost_secs?, born_at?}`.

- `status:"ok"`: success. `"gone"`: the item no longer exists in the world; it
  is marked gone (one `gone` outbox row), keeps its row and history, feeds the
  lifetime fit as an observed death, and is never scheduled again (a backfill
  does not revive it). `"refused"` with `reason` (a code matching
  `[a-z0-9_.:-]{1,64}`; anything else fails): the step declines to build the
  item for its current inputs. This is no failure and no output: the reason is
  stored against the fingerprint (one `refused` outbox row), the item is not
  retried until its fingerprint changes (input or version change) or it is
  backfilled, and it is not pending. A refusal is no observation of the world:
  the first and last confirmation and the lifetime evidence stay as the last
  real build left them. A `same_key`/`same_group` dependent of a
  refused item is `upstream_refused` (not runnable, not pending); an `all`
  dependent proceeds, the refused item contributes no hash. A refused item of
  an observing asset is not re-checked either; if the world may lift the
  reason, the embedding program backfills it. Any other status
  (optional `error`) fails.
- `group` (optional string): the group the item belongs to. A reported value
  replaces the stored one, none keeps it; `Store::set_groups` sets groups from
  the embedding program. A `same_group` dependency (same partition kind only,
  never the default) fingerprints item `k` with its own upstream item and the
  aggregate of its whole upstream group; the dependent is blocked while any
  item of the group is pending. An item without a group is its own group.
  One changed item rebuilds every dependent item of its group, so the cost of
  a change grows with the size of the group: `same_group` is meant for small
  groups.
- `resource` names the external resource the `cost_units` were spent against;
  `new_keys` is the answer of a discovery. A missing `output_hash` falls back to
  the hash of `output_uri`. Timeout kills the child.
- `cost_secs` (optional) replaces the measured wall time as the action's cost
  (a step that hands the work to a remote worker, a simulated step).
- `born_at` (optional, Unix seconds): the item's birth in the world when the
  step knows it (a posted date). The lifetime model counts age from it and
  puts the item at risk only from the age it had when first seen (delayed
  entry). Without it, age counts from the first confirmation.

### Batch steps

An asset or job whose `step` sets `batch = true` is called once per plan batch
with all its planned items (builds and re-checks; a `discover` step cannot be
a batch step). Items are settled one by one afterwards; other assets keep one
call per item. One child process per call, under the asset's usual timeout.
An item on a retry (its `attempt` above 1) is sent in a call of its own, still
in the batch protocol, so one item that breaks a whole call (a crash, a
timeout, an unreadable reply) is isolated and the others are built. The reply
may hold 1 MiB per item of the call; a longer one is cut and fails the call as
"reply larger than ... (cut)".

stdin: `{asset, action:"build", items:[{partition, inputs_fingerprint,
attempt}, ...]}`. stdout: `{results:[{partition, status, ...the single-reply
fields, reason?, group?}, ...], cost_units?, resource?, cost_secs?}`. Each
result is judged exactly like a single reply. A task missing from `results`
fails ("missing from batch reply"), a partition listed twice fails, unknown
partitions are ignored. Call-level `cost_units` are shared evenly (remainder to
the first item) on top of each item's own, call-level `resource` applies to
items that state none, call-level `cost_secs` is shared over items that state
none; otherwise the measured wall time of the call is divided evenly. A timeout,
a spawn error or an unreadable reply fails every item of the call. In-process,
implement `StepRunner::run_batch` or use `BatchFnRunner`.

## Scheduling (pure maths in `sporewright::planner`, index in `src/index.rs`)

Every possible next action has an expected gain (correct item-days) and a
measured cost (fraction of daily capacity); the pass does the best gain per
cost first, under the capacity it has: build a missing/stale item, re-check a
valid item of an observing asset, or discover new keys. There is no minimum
gain (`min_gain` was removed): a pass always uses ALL its
capacity; a manifest that sets it is refused.

Model (the simulation's model D, but learned, not given):

- horizon `H = known live items / capacity per day` (clamped);
- change rate `lambda` of an item: Gamma(`k lambda_g + changes`, `k + exposure`),
  `lambda_g` a Thompson draw from the group's Gamma posterior;
- lifetime of a group: a piecewise-constant hazard `h_g(a)` over 45 log-spaced
  age bins, `(deaths + k parent) / (item-days + k)`, parent = pool of all
  groups = neutral lognormal prior. Deaths are items seen gone (death age =
  midpoint between last confirmation and sighting); survivors count as
  exposure up to their last confirmation only (right censoring) and from the
  age at first sighting (delayed entry);
- re-check gain `(1-c)(1-exp(-hH))/h`, `c = exp(-lambda dt) S(a+dt)/S(a)`,
  `h = lambda + h_g(a+dt)`; build gain and discovery gain use
  `integral_0^H S(a) exp(-lambda a) da`; discovery finds
  `min(rate_draw * dt, best yield seen + 1)` items, `rate_draw` a Thompson draw;
- cost: EMA of measured seconds (or `cost_secs`) and reported units.

Exploration is Thompson sampling with a seeded, injectable sampler
(`[scheduler] seed`, `Engine::with_sampler`); the old `exploration` weight is
gone and a manifest that sets it is refused. More capacity shortens the horizon
and plans strictly more items. Selection is monotone in capacity (property
test): per unit-capped resource, the first candidate that does not fit closes
the resource for the batch (a skip-and-continue walk is not monotone, a larger
limit can admit one big item that crowds out two small ones); less than one
action's units stay unspent per resource and batch. Unmeasured actions keep the
one-probe-per-batch rule.

The index (`src/index.rs`): for each asset that is a plain pool (no
dependencies, nothing depends on it) the engine keeps one 20-byte record per
item in memory (first/last confirmation, birth, hold time, change count,
attempts, class), built once from the store (cold start) and updated from
every commit. A plan scans the dense arrays and keeps only the best `limit`
candidates per resource class in a bounded heap. Anything written through
another connection (the CLI), a backfill or raw `Store::conn()` access makes
the next plan rebuild it. `serve` runs each pass in a child process, so it
pays the cold start (about 0.2 s per 300,000 items) once per pass; an embedding
that keeps the `Engine` alive pays it once.

## Matching the simulation

`tests/sim/mod.rs` ports the world of an offline scheduling study (same generator and
seed: 200 sources, Zipf sizes, lognormal lifetimes, edits, births, scale 0.2)
and drives this scheduler through its public API (`plan`, `execute_plan`). The
dispatcher is the test's: it starts what the politeness constraint allows (a
gap per (egress, host), a gap per egress device) and every start is logged and
verified afterwards: 0 violations in every run. Unlike the simulation, the
engine is given nothing: lifetimes, change rates and yields are learned, after
a 10-day run-in before the measured window. Discovery returns keys, a build
fetch follows (the simulation fetches at discovery).
`cargo run --release --example simbench -- all` (about 6 minutes).

Mine / simulation model D (fresh%, coverage%, gone p50/p90 h, gone found%,
discovery mean h / found%):

| Scenario | fresh | cov | gone p50/p90 | gone found | disc h / found |
|---|---|---|---|---|---|
| fleet 3 | 77.9 / 85.5 | 99.9 / 99.9 | 79/180 / 71/161 | 37 / 53 | 1.04 / 99.6 vs 0.8 / 99.7 |
| fleet 7 | 93.0 / 93.8 | 100 / 100 | 37/97 / 33/82 | 83 / 86 | 0.47 / 99.8 vs 0.5 / 99.8 |
| fleet 15 | 97.2 / 97.3 | 100 / 100 | 16/44 / 15/38 | 95 / 96 | 0.27 / 99.9 vs 0.3 / 99.8 |
| fleet 50 | 99.2 / 99.3 | 100 / 100 | 4.3/12.4 / 4.2/10.7 | 99.8 / 99.8 | 0.16 / 99.9 vs 0.2 / 99.9 |
| drop 2-5 | 97.1 / 97.0 | 100 / 100 | 21/112 / 18/102 | 99.9 / 100 | 0.26 / 100 vs 0.3 / 100 |
| drop 5-8 (3 egresses) | 93.4 / 93.3 | 100 / 100 | 48/82 / 43/77 | 100 / 100 | 0.50 / 100 vs 0.5 / 100 |
| drop 8-11 | 95.2 / 95.5 | 100 / 100 | 18/44 / 16/38 | 98.9 / 99.5 | 0.35 / 100 vs 0.4 / 100 |
| drop 11-14 | 97.1 / 97.4 | 100 / 100 | 14/34 / 13/32 | 80.5 / 83.0 | 0.27 / 99.5 vs 0.3 / 99.4 |

Within 1 point of freshness and 0.1 of coverage everywhere except fleet 3
(-7.6 points freshness, gone detection 10% slower): with 3 egresses there is
too little evidence per source to learn lifetimes within the run-in.

Idle jobs (`sporewright::idle`, reader in `src/pressure.rs`): no schedule; they become eligible when their deps
change (or the version is bumped, or a backfill) and START when
`/proc/pressure/{cpu,memory,io}` are under the thresholds in `[idle]`, which
relax with waiting time so no job starves (limit = base * (1 + wait/aging)).
An unreadable or unparsable pressure file counts as BUSY (the conservative reading);
aging still starts the job. The reader is the cargo feature `psi` (default on,
compiled only on Linux); without it, or on another OS, the gate has no source and
every reading is unknown, which counts as busy, so heavy work never runs blind
(aging still admits it). Supply your own signal with `Engine::with_pressure`
(a `sporewright::idle::PressureReader`). `io` pressure is a stand-in for uplink until a
network counter exists. The hard memory ceiling is the
caller's (systemd `MemoryMax=`).

## Semantics worth knowing

- Fingerprint = hash(asset, version, command, args, partition key, upstream output hashes).
  A partition is stale when it never ran, its fingerprint changed, its optional
  safety floor passed, or a backfill forced it. Downstream waits while an input
  is pending. Re-checking a valid item is gain-driven, not due-date-driven.
- Early cutoff: a run whose output hash equals the previous one updates the
  partition and writes a materialization row but **no outbox row**; its
  downstream fingerprints do not change. A different output under the same
  fingerprint is a world change (rate evidence); a changed fingerprint is not.
- Materialization, outbox row, run close and unit charge commit in ONE
  transaction. A crash before it leaves only a `running` run row, closed as
  `aborted` by the next pass.
- Change key = hash(asset, partition, fingerprint, output hash), UNIQUE:
  re-delivery is idempotent. Cursors are per output and only move forward.
- Units: steps report spending against a named resource; the planner skips
  what the measured mean cost would not fit into the day's remaining limit.
  An unmeasured action runs as a single probe per batch while limits exist.
- `serve` runs each pass in a child `run-once` process, so the parent idles at
  a few MiB and pass memory returns to the OS.
- Single writer: run one `serve` per state file.

## Layout and the core boundary

The pure mathematics (no I/O, no clock, no new dependencies) live in the
`sporewright` crate; this crate is the effectful, domain-neutral machinery
around them, each seam a trait.

| Module | Role | Where |
|---|---|---|
| `sporewright::planner` | pure estimators (gain, life table, Thompson sampler), capacity-aware batch selection | pure crate |
| `sporewright::idle` | PSI parsing, `PressureReader` trait, idle gate | pure crate |
| `manifest` | structure-only declarations, validation, topological order | this crate |
| `index` | persistent in-memory item index, evidence for the model | this crate |
| `engine` | fingerprints, classification, ranked plan, bounded execution | this crate |
| `store` | SQLite schema, atomic commit, outbox, cursors, measured stats, snapshot | this crate |
| `runner` | `StepRunner` seam, subprocess runner, closure runner | this crate |
| `pressure` | the `/proc/pressure` reader (feature `psi`, Linux) | this crate |
| `lineage` | OpenLineage events | this crate |
| `util` | durations, dates, hashing | this crate |
| `sporewright-reconcile-cli` | the `sporewright-reconcile` command | separate crate |

No product names appear in the library; `tests/generality.rs` keeps a set of
dataset versions fresh with the unchanged core. `examples/assets.toml` is a
neutral sample manifest.
