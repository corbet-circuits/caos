// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! The scheduler: expected gain per measured cost, pure (no I/O, no clock).
//!
//! Design principle: declarations state structure only. Nothing here reads a
//! deadline, a TTL, a declared worth or a declared cost. Every number below is
//! ESTIMATED from what the store observed (ages, change counts, discovery
//! yield, step durations, reported cost units) or is one of the internal
//! tunables in [`SchedConfig`] (neutral priors and the sampler seed). The model: one unit
//! (expected correct item-days gained), one queue, an index policy
//! (gain / cost), capacity enters only through the horizon `H` and the batch
//! limits.
//!
//! Units: time in days, rates per day, gain in "correct item-days", cost as a
//! fraction of the daily capacity the action consumes.
//!
//! Estimators (all documented at the function):
//!
//! * change rate `lambda` of an item: Gamma posterior (group prior, item
//!   evidence), the group's rate drawn by Thompson sampling, [`item_posterior`]
//! * lifetime of a group: age-dependent hazard `h_g(a)`, a piecewise-constant
//!   fit over log-spaced age bins from observed gone events and censored
//!   survivors (actuarial life table), shrunk towards the pool of all groups
//!   and a neutral prior, [`LifeStats`] and [`LifeTable`]
//! * horizon: `H = known items / capacity per day`, [`horizon_days`]
//! * gain of a re-check: `(1 - c) (1 - exp(-h H)) / h` with
//!   `c = exp(-lambda dt) S(a + dt) / S(a)`, `h = lambda + h_g(a + dt)`, [`recheck_gain_aged`]
//! * gain of building a missing/stale item: expected correct days within `H`
//!   of a fresh item, [`LifeTable::build_value`]
//! * gain of a discovery action: `k_hat` x that value, `k_hat` from a Thompson
//!   draw of the group's yield, capped by the best yield seen, [`expected_new`]
//! * cost: EMA of seconds and reported units, priced by capacity, [`cost_of`]

use serde::Deserialize;

pub const SECS_PER_DAY: f64 = 86_400.0;

/// Internal tunables. None of these is a per-asset promise: they are neutral
/// priors (replaced by measurements as soon as there are any) and the seed of
/// the exploration sampler. Exploration itself needs no weight: it is Thompson
/// sampling (draw a plausible value from each uncertain estimate, act as if it
/// were true).
#[derive(Debug, Clone, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SchedConfig {
    /// Seed of the default sampler (tests inject their own).
    pub seed: u64,
    /// Neutral prior for the change rate of a group, per day.
    pub prior_rate_per_day: f64,
    /// Pseudo-exposure (days) behind the group prior.
    pub prior_strength_days: f64,
    /// Pseudo-exposure (days) with which an item trusts its group's rate.
    pub item_strength_days: f64,
    /// Neutral prior for new items found per day by a discovery action.
    pub prior_discover_per_day: f64,
    /// Pseudo-exposure (days) behind the discovery prior.
    pub prior_discover_strength_days: f64,
    /// Most new keys one discovery may return before one has been measured.
    pub prior_discover_cap: f64,
    /// Neutral prior lifetime (lognormal): median in days and sigma.
    pub prior_life_median_days: f64,
    pub prior_life_sigma: f64,
    /// Pseudo-exposure (item-days per age bin) behind the pooled lifetime
    /// estimate (prior -> pool of all groups).
    pub life_prior_strength_days: f64,
    /// Pseudo-exposure (item-days per age bin) with which a group trusts the
    /// pool (pool -> group).
    pub life_pool_strength_days: f64,
    /// Cost prior for an action never measured, in seconds.
    pub prior_cost_secs: f64,
    /// Cost prior for an action never measured, in reported units.
    pub prior_cost_units: f64,
    /// Smoothing floor of the cost EMA; the first measurement replaces the prior.
    pub ema_alpha: f64,
    /// Clamp of the horizon, in days.
    pub horizon_min_days: f64,
    pub horizon_max_days: f64,
}

impl Default for SchedConfig {
    fn default() -> Self {
        SchedConfig {
            seed: 0x05EE_D0FA_55E7,
            prior_rate_per_day: 1.0 / 30.0,
            prior_strength_days: 30.0,
            item_strength_days: 7.0,
            prior_discover_per_day: 1.0,
            prior_discover_strength_days: 1.0,
            prior_discover_cap: 10.0,
            prior_life_median_days: 30.0,
            prior_life_sigma: 1.0,
            life_prior_strength_days: 30.0,
            life_pool_strength_days: 30.0,
            prior_cost_secs: 1.0,
            prior_cost_units: 0.0,
            ema_alpha: 0.2,
            horizon_min_days: 1.0 / 24.0,
            horizon_max_days: 365.0,
        }
    }
}

/// Gamma(alpha, beta) posterior of a rate per day.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gamma {
    pub alpha: f64,
    pub beta: f64,
}

impl Gamma {
    pub fn mean(self) -> f64 {
        self.alpha / self.beta
    }
    pub fn sd(self) -> f64 {
        self.alpha.sqrt() / self.beta
    }
}

/// Sufficient statistics of a group: observed change events and observation
/// exposure (days between the first and the last confirmation, per item).
#[derive(Debug, Clone, Copy, Default)]
pub struct GroupRate {
    pub changes: f64,
    pub exposure_days: f64,
}

/// Group rate: Gamma(a0 + changes, b0 + exposure) with a0 = prior_rate * b0,
/// so with no data the mean is the neutral prior.
pub fn group_posterior(cfg: &SchedConfig, g: &GroupRate) -> Gamma {
    let b0 = cfg.prior_strength_days.max(1e-9);
    Gamma {
        alpha: cfg.prior_rate_per_day * b0 + g.changes,
        beta: b0 + g.exposure_days,
    }
}

/// Item rate: the group's mean as a prior worth `item_strength_days` of
/// exposure, then the item's own change count and exposure. A young item
/// therefore follows its group, an old one its own history.
pub fn item_posterior(cfg: &SchedConfig, group: Gamma, changes: f64, exposure_days: f64) -> Gamma {
    let k = cfg.item_strength_days.max(1e-9);
    Gamma {
        alpha: k * group.mean() + changes,
        beta: k + exposure_days.max(0.0),
    }
}

/// Horizon `H = known / capacity_per_day`: how long the system needs to get
/// round all known items once. More capacity shortens it, which lowers the
/// gain of far-future correctness and moves effort to precision; less
/// capacity lengthens it. Clamped.
pub fn horizon_days(cfg: &SchedConfig, known_items: usize, capacity_per_day: f64) -> f64 {
    (known_items as f64 / capacity_per_day.max(1.0))
        .clamp(cfg.horizon_min_days, cfg.horizon_max_days)
}

/// `(1 - exp(-h H)) / h`: the expected number of days within the horizon in
/// which an item that is correct now stays correct (saturates for hopeless
/// items, the "abandonment" effect). Stable for small `h H`.
pub fn effective_horizon(h: f64, horizon: f64) -> f64 {
    let x = h * horizon;
    if x < 1e-9 {
        horizon
    } else {
        -(-x).exp_m1() / h
    }
}

/// Gain of re-checking an item last confirmed `dt` days ago:
/// `(1 - c) * (1 - exp(-h H)) / h`, with `c = exp(-h dt)` the probability that
/// the stored state still holds. Zero just after a confirmation, saturating
/// for old items.
pub fn recheck_gain(h: f64, dt_days: f64, horizon: f64) -> f64 {
    let one_minus_c = -(-(h * dt_days.max(0.0))).exp_m1();
    one_minus_c * effective_horizon(h, horizon)
}

/// Gain of building an item that is missing or known stale (`c = 0`).
pub fn build_gain(h: f64, horizon: f64) -> f64 {
    effective_horizon(h, horizon)
}

/// Discovery yield: Gamma(a0 + found, b0 + days observed); the mean is the
/// measured new-items-per-day.
pub fn discover_posterior(cfg: &SchedConfig, found: f64, observed_days: f64) -> Gamma {
    let b0 = cfg.prior_discover_strength_days.max(1e-9);
    Gamma {
        alpha: cfg.prior_discover_per_day * b0 + found,
        beta: b0 + observed_days.max(0.0),
    }
}

/// Expected number of new items a discovery action finds now: a draw `rate`
/// of the group's yield per day (Thompson), times the days since the last
/// action, capped by the most one action ever returned (a source lists a
/// bounded number of ads per look).
pub fn expected_new(rate_per_day: f64, dt_days: f64, cap: f64) -> f64 {
    (rate_per_day * dt_days.max(0.0)).min(cap.max(1.0))
}

// ---------------------------------------------------------------------------
// Exploration: Thompson sampling with an injectable source of randomness.
// ---------------------------------------------------------------------------

/// Source of randomness for Thompson sampling. The engine owns one; tests
/// inject a deterministic one (for example always the posterior mean).
pub trait Sampler: Send {
    /// Uniform in (0, 1).
    fn uniform(&mut self) -> f64;

    /// A standard normal draw.
    fn normal(&mut self) -> f64 {
        let a = self.uniform();
        let b = self.uniform();
        (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
    }

    /// A draw of `Gamma(shape, 1)` (Marsaglia-Tsang).
    fn gamma1(&mut self, shape: f64) -> f64 {
        if shape < 1.0 {
            let u = self.uniform();
            return self.gamma1(shape + 1.0) * u.powf(1.0 / shape.max(1e-9));
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = (1.0 + c * x).powi(3);
            if v <= 0.0 {
                continue;
            }
            if self.uniform().ln() < 0.5 * x * x + d - d * v + d * v.ln() {
                return d * v;
            }
        }
    }

    /// A plausible rate from its posterior.
    fn draw(&mut self, g: Gamma) -> f64 {
        self.gamma1(g.alpha.max(1e-9)) / g.beta.max(1e-12)
    }
}

/// The default sampler: a seeded xorshift64*.
#[derive(Debug, Clone)]
pub struct SeededRng(pub u64);

impl SeededRng {
    pub fn new(seed: u64) -> Self {
        SeededRng(seed | 1)
    }
}

impl Sampler for SeededRng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}

/// Always the posterior mean: pure exploitation (tests, comparisons).
#[derive(Debug, Clone, Copy, Default)]
pub struct MeanSampler;

impl Sampler for MeanSampler {
    fn uniform(&mut self) -> f64 {
        0.5
    }
    fn draw(&mut self, g: Gamma) -> f64 {
        g.mean()
    }
}

// ---------------------------------------------------------------------------
// Age-dependent lifetime (model D): an actuarial life table per group.
// ---------------------------------------------------------------------------

/// Number of age bins; bin `b >= 1` starts at `AGE0 * 2^(b / BINS_PER_OCTAVE)`
/// days on a piecewise-linear log2 scale (so the bin of an age costs a few
/// bit operations, no logarithm).
pub const NBINS: usize = 45;
pub const BINS_PER_OCTAVE: f64 = 3.0;
pub const AGE0_DAYS: f64 = 0.04;

fn edges() -> &'static [f64; NBINS + 1] {
    static EDGES: std::sync::OnceLock<[f64; NBINS + 1]> = std::sync::OnceLock::new();
    EDGES.get_or_init(|| {
        let mut e = [0.0; NBINS + 1];
        for (b, slot) in e.iter_mut().enumerate().take(NBINS).skip(1) {
            let v = b as f64 / BINS_PER_OCTAVE;
            let ex = v.floor();
            *slot = AGE0_DAYS * ex.exp2() * (1.0 + (v - ex));
        }
        e[NBINS] = f64::INFINITY;
        e
    })
}

/// Bin of an age in days.
#[inline]
pub fn bin_of(age_days: f64) -> usize {
    if age_days < AGE0_DAYS {
        return 0;
    }
    let bits = (age_days / AGE0_DAYS).to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let m = (bits & ((1u64 << 52) - 1)) as f64 * (1.0 / (1u64 << 52) as f64);
    (((e as f64 + m) * BINS_PER_OCTAVE) as usize).min(NBINS - 1)
}

/// Sufficient statistics of a group's lifetime: for each age bin, the number
/// of observed deaths (an item seen gone) and the item-days lived in it.
/// Items still alive contribute exposure only up to their last confirmation:
/// that is how censoring is handled (a survivor is never counted as a death
/// and never as lifetime it has not shown).
#[derive(Debug, Clone, PartialEq)]
pub struct LifeStats {
    pub dead: [f64; NBINS],
    pub expo: [f64; NBINS],
}

impl Default for LifeStats {
    fn default() -> Self {
        LifeStats {
            dead: [0.0; NBINS],
            expo: [0.0; NBINS],
        }
    }
}

impl LifeStats {
    /// An item was known alive from age `from` to age `to` (days).
    pub fn add_exposure(&mut self, from: f64, to: f64) {
        if to <= from {
            return;
        }
        let e = edges();
        let (b0, b1) = (bin_of(from), bin_of(to));
        if b0 == b1 {
            self.expo[b0] += to - from;
            return;
        }
        self.expo[b0] += e[b0 + 1] - from;
        for b in b0 + 1..b1 {
            self.expo[b] += e[b + 1] - e[b];
        }
        self.expo[b1] += to - e[b1];
    }

    /// An item was seen gone, dying at age `age` (days).
    pub fn add_death(&mut self, age: f64) {
        self.dead[bin_of(age.max(0.0))] += 1.0;
    }

    pub fn total_deaths(&self) -> f64 {
        self.dead.iter().sum()
    }
}

fn erfc(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let a = t
        * (-z * z - 1.265_512_23
            + t * (1.000_023_68
                + t * (0.374_091_96
                    + t * (0.096_784_18
                        + t * (-0.186_288_06
                            + t * (0.278_868_07
                                + t * (-1.135_203_98
                                    + t * (1.488_515_87
                                        + t * (-0.822_152_23 + t * 0.170_872_77)))))))))
            .exp();
    if x >= 0.0 {
        a
    } else {
        2.0 - a
    }
}

/// Hazard per day, averaged over each bin, of the neutral lognormal prior.
pub fn prior_hazards(cfg: &SchedConfig) -> [f64; NBINS] {
    let e = edges();
    let mu = cfg.prior_life_median_days.max(1e-3).ln();
    let sg = cfg.prior_life_sigma.max(0.05);
    let cum = |x: f64| -> f64 {
        if x <= 0.0 {
            return 0.0;
        }
        let z = (x.ln() - mu) / sg;
        -(0.5 * erfc(z / std::f64::consts::SQRT_2)).max(1e-12).ln()
    };
    let mut h = [0.0; NBINS];
    for b in 0..NBINS {
        h[b] = if b + 1 < NBINS {
            (cum(e[b + 1]) - cum(e[b])) / (e[b + 1] - e[b])
        } else {
            let x = e[b] * 1.5;
            let z = (x.ln() - mu) / sg;
            let s = (0.5 * erfc(z / std::f64::consts::SQRT_2)).max(1e-12);
            (-0.5 * z * z).exp() / (x * sg * 2.506_628_274_6) / s
        };
    }
    h
}

/// The fitted lifetime of one group: a hazard per age bin, and the cumulative
/// hazard at each bin start.
#[derive(Debug, Clone)]
pub struct LifeTable {
    pub haz: [f64; NBINS],
    pub cum: [f64; NBINS],
}

impl LifeTable {
    /// Fit a group: a bin's hazard is the Gamma-posterior mean
    /// `(deaths + k * parent) / (item-days + k)`, where the parent is the pool
    /// of all groups, itself fitted the same way on the neutral prior.
    pub fn fit(
        cfg: &SchedConfig,
        prior: &[f64; NBINS],
        pooled: &LifeStats,
        group: &LifeStats,
    ) -> LifeTable {
        let e = edges();
        let (kp, kg) = (
            cfg.life_prior_strength_days.max(1e-6),
            cfg.life_pool_strength_days.max(1e-6),
        );
        let mut t = LifeTable {
            haz: [0.0; NBINS],
            cum: [0.0; NBINS],
        };
        let mut acc = 0.0;
        for b in 0..NBINS {
            let pool = (pooled.dead[b] + kp * prior[b]) / (pooled.expo[b] + kp);
            let g = (group.dead[b] + kg * pool) / (group.expo[b] + kg);
            t.haz[b] = g.max(1e-7);
            t.cum[b] = acc;
            if b + 1 < NBINS {
                acc += t.haz[b] * (e[b + 1] - e[b]);
            }
        }
        t
    }

    /// Cumulative hazard `H(a)` and hazard `h(a)` at age `a` days.
    #[inline]
    pub fn at(&self, age: f64) -> (f64, f64) {
        let b = bin_of(age);
        (self.cum[b] + self.haz[b] * (age - edges()[b]), self.haz[b])
    }

    /// Survival probability `S(a)`.
    pub fn survival(&self, age: f64) -> f64 {
        (-self.at(age).0).exp()
    }

    /// Expected days within `horizon` that an item born now is alive and
    /// unchanged: `integral_0^H exp(-(H(a) + lambda a)) da`. This is what
    /// building or discovering an item is worth.
    pub fn build_value(&self, horizon: f64, lambda: f64) -> f64 {
        let e = edges();
        let mut total = 0.0;
        for b in 0..NBINS {
            let lo = e[b];
            if lo >= horizon {
                break;
            }
            let hi = e[b + 1].min(horizon);
            let w = hi - lo;
            let r = self.haz[b] + lambda;
            let s0 = (-(self.cum[b] + lambda * lo)).exp();
            total += s0
                * if r * w < 1e-9 {
                    w
                } else {
                    -(-r * w).exp_m1() / r
                };
        }
        total
    }
}

/// Gain of re-checking an item last confirmed `dt` days ago at age `a0`:
/// `(1 - c) (1 - exp(-h H)) / h`, with `c = exp(-lambda dt) S(a0 + dt) / S(a0)`
/// the probability that the stored state still holds (neither edited nor
/// gone) and `h = lambda + h_g(a0 + dt)` the current hazard.
#[inline]
pub fn recheck_gain_aged(t: &LifeTable, lambda: f64, age0: f64, dt: f64, horizon: f64) -> f64 {
    let dt = dt.max(0.0);
    let (c0, _) = t.at(age0);
    let (c1, h1) = t.at(age0 + dt);
    let h = (lambda + h1).max(1e-6);
    let one_minus_c = -(-(lambda * dt + (c1 - c0).max(0.0))).exp_m1();
    one_minus_c * effective_horizon(h, horizon)
}

/// EMA update; the first observation replaces the prior (alpha = 1/(n+1)
/// until it drops under the configured floor).
pub fn ema(cfg: &SchedConfig, prev: f64, n: u32, obs: f64) -> f64 {
    let a = (1.0 / (n as f64 + 1.0)).max(cfg.ema_alpha);
    prev + a * (obs - prev)
}

/// Cost of an action as a fraction of the daily capacity it consumes:
/// `secs / time_capacity + units / units_capacity(resource)`. A scarce
/// resource is thereby priced by its scarcity; the caps are measured
/// capacity limits from `[capacity]`, not per-asset promises.
pub fn cost_of(
    secs: f64,
    units: f64,
    time_capacity_secs_per_day: f64,
    units_cap: Option<f64>,
) -> f64 {
    let t = secs.max(0.0) / time_capacity_secs_per_day.max(1.0);
    let u = match units_cap {
        Some(c) if c > 0.0 => units.max(0.0) / c,
        _ => 0.0,
    };
    (t + u).max(1e-12)
}

/// One scored candidate. `id` is the caller's handle; the scheduler never
/// looks inside.
#[derive(Debug, Clone, Copy)]
pub struct Scored {
    pub id: u64,
    /// Expected gain, in correct item-days.
    pub gain: f64,
    /// Measured cost, fraction of daily capacity.
    pub cost: f64,
    /// Required work (build, floor guard); informational, selection ranks all alike.
    pub required: bool,
    /// Group (asset) index, for probing.
    pub group: u16,
    /// Resource index + 1 (0 = none) and mean units, for the capacity check.
    pub resource: u16,
    pub units: f32,
}

impl Scored {
    pub fn score(&self) -> f64 {
        self.gain / self.cost
    }
}

/// What one batch may spend.
#[derive(Debug, Clone)]
pub struct BatchCapacity {
    pub max_items: usize,
    /// Remaining units per resource (index = resource id - 1).
    pub units_left: Vec<f64>,
    /// Groups whose cost was never measured while capped resources exist:
    /// at most one probe each per batch, so that an unmeasured action cannot
    /// overspend a cap before its first cost is known.
    pub unmeasured: Vec<bool>,
}

fn better(a: &Scored, b: &Scored) -> std::cmp::Ordering {
    b.score()
        .total_cmp(&a.score())
        .then_with(|| a.id.cmp(&b.id))
}

/// The picked candidate ids in rank order, and how many candidates were
/// skipped because a unit limit did not fit them.
#[derive(Debug, Default)]
pub struct Selection {
    pub ids: Vec<u64>,
    /// Gain per cost of each picked candidate, parallel to `ids`.
    pub scores: Vec<f64>,
    pub held: usize,
}

/// Greedy batch selection by gain per cost under `cap`. There is no minimum
/// gain: a pass uses all its capacity. The result is in rank
/// order.
///
/// Monotone in capacity (a property test pins it): a larger item limit or
/// larger unit limits never plan fewer items. The unit limits use the
/// fractional-knapsack prefix rule per resource: the first candidate of a
/// resource that does not fit CLOSES that resource for the rest of the batch
/// (skip-and-continue is not monotone: a bigger limit can admit one large
/// item that then crowds out two small ones). The price is that less than one
/// action's units stay unspent per resource and batch.
pub fn select(_cfg: &SchedConfig, mut c: Vec<Scored>, cap: &mut BatchCapacity) -> Selection {
    let mut out: Vec<(u64, f64)> = Vec::new();
    let mut held = 0usize;
    if c.is_empty() || cap.max_items == 0 {
        return finish(out, held);
    }
    // Partial selection: rank only a window first, enlarge it only when the
    // capacity checks skipped too many.
    let window = (cap.max_items.saturating_mul(8) + 256).min(c.len());
    if window < c.len() {
        c.select_nth_unstable_by(window - 1, better);
    }
    let (head, tail) = c.split_at_mut(window);
    head.sort_unstable_by(better);
    let mut probed = vec![false; cap.unmeasured.len()];
    let mut closed = vec![false; cap.units_left.len()];
    let mut take =
        |s: &Scored, out: &mut Vec<(u64, f64)>, held: &mut usize, cap: &mut BatchCapacity| {
            if out.len() >= cap.max_items {
                return;
            }
            let g = s.group as usize;
            if cap.unmeasured.get(g).copied().unwrap_or(false) && probed[g] {
                return;
            }
            if s.resource > 0 {
                let r = s.resource as usize - 1;
                if closed[r] || cap.units_left[r] < s.units as f64 {
                    closed[r] = true;
                    *held += 1;
                    return;
                }
                cap.units_left[r] -= s.units as f64;
            }
            if cap.unmeasured.get(g).copied().unwrap_or(false) {
                probed[g] = true;
            }
            out.push((s.id, s.score()));
        };
    for s in head.iter() {
        take(s, &mut out, &mut held, cap);
        if out.len() >= cap.max_items {
            return finish(out, held);
        }
    }
    if !tail.is_empty() {
        tail.sort_unstable_by(better);
        for s in tail.iter() {
            take(s, &mut out, &mut held, cap);
            if out.len() >= cap.max_items {
                break;
            }
        }
    }
    finish(out, held)
}

fn finish(out: Vec<(u64, f64)>, held: usize) -> Selection {
    let (ids, scores) = out.into_iter().unzip();
    Selection { ids, scores, held }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> SchedConfig {
        SchedConfig::default()
    }

    #[test]
    fn effective_horizon_limits() {
        assert!((effective_horizon(0.0, 10.0) - 10.0).abs() < 1e-12);
        // Hopeless items saturate at 1/h.
        assert!((effective_horizon(100.0, 10.0) - 0.01).abs() < 1e-9);
        // Small h: close to H.
        assert!((effective_horizon(1e-4, 10.0) - 10.0).abs() < 0.01);
    }

    #[test]
    fn recheck_gain_grows_with_age_and_rate() {
        let h = 0.05;
        assert_eq!(recheck_gain(h, 0.0, 10.0), 0.0);
        assert!(recheck_gain(h, 5.0, 10.0) > recheck_gain(h, 1.0, 10.0));
        assert!(recheck_gain(0.2, 1.0, 10.0) > recheck_gain(0.02, 1.0, 10.0));
    }

    #[test]
    fn posteriors_follow_the_data() {
        let c = cfg();
        let g = group_posterior(&c, &GroupRate::default());
        assert!((g.mean() - c.prior_rate_per_day).abs() < 1e-12);
        let busy = item_posterior(&c, g, 10.0, 20.0);
        let calm = item_posterior(&c, g, 0.0, 20.0);
        assert!(busy.mean() > g.mean() && g.mean() > calm.mean());
        // More exposure, less uncertainty.
        assert!(item_posterior(&c, g, 0.0, 200.0).sd() < calm.sd());
    }

    fn sc(id: u64, gain: f64, cost: f64) -> Scored {
        Scored {
            id,
            gain,
            cost,
            required: false,
            group: 0,
            resource: 0,
            units: 0.0,
        }
    }

    fn cap(n: usize) -> BatchCapacity {
        BatchCapacity {
            max_items: n,
            units_left: vec![],
            unmeasured: vec![false],
        }
    }

    #[test]
    fn select_ranks_by_gain_per_cost() {
        let c = vec![
            sc(0, 1.0, 1.0),
            sc(1, 3.0, 1.0),
            sc(2, 3.0, 4.0),
            sc(3, 0.5, 0.05),
        ];
        // scores: 1, 3, 0.75, 10
        assert_eq!(select(&cfg(), c, &mut cap(3)).ids, vec![3, 1, 0]);
    }

    #[test]
    fn select_is_monotone_in_the_limit() {
        let all: Vec<Scored> = (0..500u64)
            .map(|i| {
                sc(
                    i,
                    0.02 + ((i * 7919) % 1000) as f64 / 100.0,
                    1.0 + (i % 5) as f64,
                )
            })
            .collect();
        let mut prev: Vec<u64> = vec![];
        for n in [1usize, 5, 20, 100, 400, 600] {
            let got = select(&cfg(), all.clone(), &mut cap(n)).ids;
            assert_eq!(got.len(), n.min(500));
            assert_eq!(
                &got[..prev.len()],
                &prev[..],
                "a larger limit extends the ranking"
            );
            prev = got;
        }
    }

    #[test]
    fn tiny_gains_still_fill_the_whole_capacity() {
        // Gains far below any former floor: the pass still takes its 3 slots.
        let c: Vec<Scored> = (0..5).map(|i| sc(i, 1e-9, 1.0)).collect();
        let got = select(&cfg(), c, &mut cap(3)).ids;
        assert_eq!(got.len(), 3);
    }

    #[test]
    fn a_misfit_closes_its_resource_for_the_batch() {
        let mut a = sc(0, 10.0, 1.0);
        a.resource = 1;
        a.units = 6.0;
        let mut b = sc(1, 9.0, 1.0);
        b.resource = 1;
        b.units = 6.0;
        let mut c = sc(2, 1.0, 1.0);
        c.resource = 1;
        c.units = 3.0;
        let free = sc(3, 0.5, 1.0);
        let mut k = BatchCapacity {
            max_items: 10,
            units_left: vec![10.0],
            unmeasured: vec![false],
        };
        // b does not fit: the resource closes, c is not taken after it;
        // an item that needs no units is unaffected.
        let got = select(&cfg(), vec![a, b, c, free], &mut k);
        assert_eq!(got.ids, vec![0, 3]);
        assert_eq!(got.held, 2);
    }

    /// Seeded xorshift for the property tests.
    fn xs(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    fn more_capacity_never_plans_fewer_items() {
        // The contrived case that broke skip-and-continue: limit 10 planned
        // three items (3 + 3 + 3), limit 11 only two (3 + 8).
        let mk = |u: [f32; 4]| -> Vec<Scored> {
            u.iter()
                .enumerate()
                .map(|(i, &u)| {
                    let mut s = sc(i as u64, 100.0 - i as f64, 1.0);
                    s.resource = 1;
                    s.units = u;
                    s
                })
                .collect()
        };
        let n = |limit: f64| {
            let mut k = BatchCapacity {
                max_items: 99,
                units_left: vec![limit],
                unmeasured: vec![false],
            };
            select(&cfg(), mk([3.0, 8.0, 3.0, 3.0]), &mut k).ids.len()
        };
        assert!(n(11.0) >= n(10.0));

        // Property: random candidates, two resources, random group probing;
        // growing any limit never shrinks the plan and never overspends.
        let mut st = 0x9E37_79B9_7F4A_7C15u64;
        for _case in 0..3000 {
            let len = 1 + (xs(&mut st) % 40) as usize;
            let cands: Vec<Scored> = (0..len)
                .map(|i| {
                    let mut s = sc(
                        i as u64,
                        1.0 + (xs(&mut st) % 1000) as f64 / 10.0,
                        0.5 + (xs(&mut st) % 50) as f64 / 10.0,
                    );
                    s.group = (xs(&mut st) % 3) as u16;
                    s.resource = (xs(&mut st) % 3) as u16;
                    s.units = if s.resource == 0 {
                        0.0
                    } else {
                        (1 + xs(&mut st) % 9) as f32
                    };
                    s
                })
                .collect();
            let unmeasured: Vec<bool> = (0..3).map(|_| xs(&mut st).is_multiple_of(4)).collect();
            let base = BatchCapacity {
                max_items: 1 + (xs(&mut st) % 20) as usize,
                units_left: vec![(xs(&mut st) % 30) as f64, (xs(&mut st) % 30) as f64],
                unmeasured,
            };
            let mut bigger = base.clone();
            bigger.max_items += (xs(&mut st) % 5) as usize;
            for u in bigger.units_left.iter_mut() {
                *u += (xs(&mut st) % 15) as f64;
            }
            let (mut a, mut b) = (base.clone(), bigger.clone());
            let small = select(&cfg(), cands.clone(), &mut a);
            let large = select(&cfg(), cands.clone(), &mut b);
            assert!(
                large.ids.len() >= small.ids.len(),
                "limits {:?} -> {} items, {:?} -> {} items",
                base,
                small.ids.len(),
                bigger,
                large.ids.len()
            );
            // Never overspends.
            for (r, left) in a.units_left.iter().enumerate() {
                assert!(*left >= 0.0 && *left <= base.units_left[r], "resource {r}");
            }
            assert!(small.ids.len() <= base.max_items);
        }
    }

    /// A sampler that answers every draw with the posterior mean plus two sd.
    struct Optimist;
    impl Sampler for Optimist {
        fn uniform(&mut self) -> f64 {
            0.5
        }
        fn draw(&mut self, g: Gamma) -> f64 {
            g.mean() + 2.0 * g.sd()
        }
    }

    #[test]
    fn thompson_sampling_keeps_discovery_from_starving() {
        // Many equal re-checks vs one discovery with a measured poor yield.
        let c1 = cfg();
        let horizon = 10.0;
        let table = LifeTable::fit(
            &c1,
            &prior_hazards(&c1),
            &LifeStats::default(),
            &LifeStats::default(),
        );
        let value = table.build_value(horizon, 0.03);
        let recheck = recheck_gain_aged(&table, 0.03, 5.0, 0.3, horizon);
        let dt = 0.2;
        // 3 empty discoveries in 30 days: found = 0.
        let post = discover_posterior(&c1, 0.0, 30.0);
        let exploit = expected_new(MeanSampler.draw(post), dt, 10.0) * value;
        let explore = expected_new(Optimist.draw(post), dt, 10.0) * value;
        assert!(explore > exploit);
        assert!(
            exploit < recheck,
            "pure exploitation ranks the discovery below the re-checks"
        );
        assert!(explore > recheck, "a hopeful draw lifts it above them");
    }

    #[test]
    fn the_seeded_sampler_is_deterministic_and_centred() {
        let g = Gamma {
            alpha: 6.0,
            beta: 2.0,
        };
        let mut a = SeededRng::new(7);
        let mut b = SeededRng::new(7);
        let xs: Vec<f64> = (0..20_000).map(|_| a.draw(g)).collect();
        assert!(xs
            .iter()
            .zip((0..20_000).map(|_| b.draw(g)))
            .all(|(x, y)| *x == y));
        let m = xs.iter().sum::<f64>() / xs.len() as f64;
        assert!((m - g.mean()).abs() < 0.05, "mean {m} vs {}", g.mean());
        // Shape below one works too.
        let small = Gamma {
            alpha: 0.4,
            beta: 1.0,
        };
        let m2 = (0..20_000).map(|_| a.draw(small)).sum::<f64>() / 20_000.0;
        assert!((m2 - 0.4).abs() < 0.03);
    }

    #[test]
    fn bins_and_edges_agree() {
        let e = edges();
        for (b, edge) in e.iter().enumerate().take(NBINS).skip(1) {
            assert_eq!(bin_of(edge * 1.0000001), b, "just above edge {b}");
            assert_eq!(bin_of(edge * 0.9999999), b - 1, "just below edge {b}");
        }
        assert_eq!(bin_of(0.0), 0);
        assert_eq!(bin_of(1e9), NBINS - 1);
        let mut st = LifeStats::default();
        st.add_exposure(0.3, 20.0);
        st.add_exposure(20.0, 20.5);
        let total: f64 = st.expo.iter().sum();
        assert!((total - 20.2).abs() < 1e-9, "{total}");
    }

    #[test]
    fn the_life_table_learns_a_lifetime_from_deaths_and_survivors() {
        // Lifetimes lognormal(median 8 d, sigma 0.5), observed for 20 days;
        // whoever is still alive at the end is censored, not counted dead.
        let c = cfg();
        let prior = prior_hazards(&c);
        let mut rng = SeededRng::new(11);
        let mut g = LifeStats::default();
        for _ in 0..4000 {
            let life = (8.0f64.ln() + 0.5 * rng.normal()).exp();
            let start = rng.uniform() * 20.0;
            let seen = 20.0 - start;
            if life <= seen {
                g.add_exposure(0.0, life);
                g.add_death(life);
            } else {
                g.add_exposure(0.0, seen);
            }
        }
        let t = LifeTable::fit(&c, &prior, &g, &g);
        let none = LifeTable::fit(&c, &prior, &LifeStats::default(), &LifeStats::default());
        // True survival at 8 d is 0.5, at 16 d about 0.083; the prior (median
        // 30 d) says 0.8 and 0.65.
        assert!((t.survival(8.0) - 0.5).abs() < 0.07, "{}", t.survival(8.0));
        assert!(
            (t.survival(16.0) - 0.083).abs() < 0.06,
            "{}",
            t.survival(16.0)
        );
        assert!(none.survival(8.0) > 0.7);
        // The hazard depends on age: it rises from a fresh item to a middle-aged one.
        assert!(t.at(8.0).1 > 5.0 * t.at(0.5).1);
        // A group without data of its own follows the pool.
        let follower = LifeTable::fit(&c, &prior, &g, &LifeStats::default());
        assert!((follower.survival(8.0) - t.survival(8.0)).abs() < 0.1);
    }

    #[test]
    fn old_items_of_a_short_lived_group_are_worth_a_look_sooner() {
        let c = cfg();
        let prior = prior_hazards(&c);
        let mut g = LifeStats::default();
        for _ in 0..3000 {
            g.add_exposure(0.0, 6.0);
            g.add_death(6.0);
        }
        let t = LifeTable::fit(&c, &prior, &g, &g);
        let young = recheck_gain_aged(&t, 0.01, 1.0, 1.0, 20.0);
        let ripe = recheck_gain_aged(&t, 0.01, 5.5, 1.0, 20.0);
        assert!(ripe > young * 2.0, "ripe {ripe} young {young}");
        // And a fresh item is worth fewer days in this group than in a long-lived one.
        let calm = LifeTable::fit(&c, &prior, &LifeStats::default(), &LifeStats::default());
        assert!(t.build_value(20.0, 0.01) < calm.build_value(20.0, 0.01));
    }
}
