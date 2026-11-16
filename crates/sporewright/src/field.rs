// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! Sparse addressed residual fields with cached Gaussian message passing.
//!
//! This module is the v2 mathematical core. An address is an exact path through
//! product-declared layers. Numeric priors add along that path. Observations are
//! retained as Gaussian natural sufficient statistics and update cached subtree
//! messages on the leaf-to-root path only.
//!
//! # Memory and cost
//!
//! * Cells are stored once per address path (sorted `(option, dimension)`
//!   vectors under one path-keyed map) with interned strings: about 1.1 KB per
//!   leaf address in the orchestrator's six-layer layout, instead of 5.4 KB when
//!   every prefix of every cell cloned its own path, option and dimension.
//! * [`AddressedField::decide_compact`] / [`AddressedField::decide_among_compact`]
//!   return a [`CompactDecision`] whose traces refer to the decision path by
//!   depth, so no [`Address`] map is built per depth, option or dimension (a
//!   200-candidate decision peaks at about 0.17 MB instead of 1.7 MB).
//!   [`AddressedField::decide`], [`AddressedField::decide_among`] and
//!   [`AddressedField::receipt`] keep their signatures and results; they expand
//!   the compact form with [`CompactDecision::into_decision`]. Callers that only
//!   read numbers (`resolve`, volatility lenses) should use the compact form, and
//!   receipts can expand only the selected option with
//!   [`CompactDecision::expand_option`].
//! * `to_json` streams cells and `from_json` reads addresses as pairs; the JSON
//!   format is unchanged byte for byte.

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::Bound;
use std::sync::Arc;

/// The shared option slot used by dimension weights.
pub const SHARED: &str = "";
const MAX_SAFE_OBSERVATIONS: u64 = 9_007_199_254_740_991;

/// A named path through a product-declared address schema.
pub type Address = BTreeMap<String, String>;

/// Build an address while omitting empty coordinates.
pub fn address<const N: usize>(coordinates: [(&str, &str); N]) -> Address {
    coordinates
        .into_iter()
        .filter(|(_, value)| !value.is_empty())
        .map(|(layer, value)| (layer.to_owned(), value.to_owned()))
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FieldError {
    UnknownLayer,
    UnknownCoordinate,
    AddressGap,
    AddressTooShallow,
    WriteUp,
    InvalidVariance,
    InvalidObservation,
    InvalidDiscount,
    NoEvidence,
    RootCompaction,
    FrozenProcessVariance,
    InvalidSchema,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Natural {
    pub precision: f64,
    pub information: f64,
}

impl Natural {
    fn add(self, other: Self) -> Self {
        Self {
            precision: self.precision + other.precision,
            information: self.information + other.information,
        }
    }

    fn sub(self, other: Self) -> Self {
        Self {
            precision: (self.precision - other.precision).max(0.0),
            information: self.information - other.information,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Evidence {
    pub precision: f64,
    pub information: f64,
    pub observations: u64,
}

impl Evidence {
    pub fn from_observation(value: f64, variance: f64) -> Result<Self, FieldError> {
        if !value.is_finite() {
            return Err(FieldError::InvalidObservation);
        }
        if !variance.is_finite() || variance <= 0.0 {
            return Err(FieldError::InvalidVariance);
        }
        let precision = variance.recip();
        Ok(Self {
            precision,
            information: value * precision,
            observations: 1,
        })
    }

    fn natural(self) -> Natural {
        Natural {
            precision: self.precision,
            information: self.information,
        }
    }

    fn merge(&mut self, other: Self) {
        self.precision += other.precision;
        self.information += other.information;
        self.observations = self
            .observations
            .saturating_add(other.observations)
            .min(MAX_SAFE_OBSERVATIONS);
    }

    fn discount(&mut self, factor: f64) {
        self.precision *= factor;
        self.information *= factor;
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Cell {
    prior: Option<f64>,
    weight: Option<f64>,
    gate: Option<bool>,
    /// Explicitly declared (prior, weight, gate or evidence), as opposed to a
    /// zero-state prefix created only for message passing.
    indexed: bool,
    evidence: Evidence,
    child_messages: Natural,
    message_to_parent: Natural,
}

/// One serialized sparse field cell. Cached messages are deliberately omitted.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct JsonFieldCell {
    pub address: Address,
    pub option: String,
    pub dimension: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prior: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gate: Option<bool>,
    #[serde(default, skip_serializing_if = "is_empty_evidence")]
    pub evidence: Evidence,
}

fn is_empty_evidence(value: &Evidence) -> bool {
    value.observations == 0 && value.precision == 0.0 && value.information == 0.0
}

fn default_root_process_variance() -> f64 {
    1.0
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResidualTrace {
    pub address: Address,
    pub posterior_mean: f64,
    pub posterior_variance: f64,
    pub residual_mean: f64,
    pub declared_prior: f64,
    pub observations: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldDimensionTrace {
    pub dimension: String,
    pub mean: f64,
    pub variance: f64,
    pub weight: f64,
    pub contribution: f64,
    pub contributions: Vec<ResidualTrace>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldResolvedOption {
    pub option: String,
    pub viable: bool,
    pub expected_score: f64,
    pub score_variance: f64,
    pub decision_score: f64,
    pub dimensions: Vec<FieldDimensionTrace>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DecisionPolicy {
    /// Zero exploits the posterior mean. Positive values reward uncertainty.
    pub temperature: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolveWork {
    pub address_nodes: usize,
    pub stored_cells_visited: usize,
    pub parameter_lookups: usize,
    pub ranked_options: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldDecision {
    pub address: Address,
    pub policy: DecisionPolicy,
    pub alternatives: Vec<FieldResolvedOption>,
    pub work: ResolveWork,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoutingReceipt {
    pub tensor_revision: String,
    pub decision: FieldDecision,
    pub selected: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FeedbackTrace {
    pub address: Address,
    pub option: String,
    pub dimension: String,
    pub observed: f64,
    pub observation_variance: f64,
    pub updated_nodes: usize,
    pub posterior_before: Option<(f64, f64)>,
    pub posterior_after: (f64, f64),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiscountTrace {
    pub address: Address,
    pub option: String,
    pub dimension: String,
    pub factor: f64,
    pub precision_before: f64,
    pub precision_after: f64,
    pub updated_nodes: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompactionTrace {
    pub address: Address,
    pub compacted_into: Address,
    pub option: String,
    pub dimension: String,
    pub observations: u64,
    pub removed_cells: usize,
    pub updated_nodes: usize,
}

#[derive(Clone, Copy, Debug)]
struct Gaussian {
    mean: f64,
    variance: f64,
}

fn gaussian_from_natural(natural: Natural) -> Option<Gaussian> {
    if natural.precision <= 0.0 || !natural.precision.is_finite() {
        return None;
    }
    Some(Gaussian {
        mean: natural.information / natural.precision,
        variance: natural.precision.recip(),
    })
}

fn natural_from_gaussian(gaussian: Gaussian) -> Natural {
    let precision = gaussian.variance.recip();
    Natural {
        precision,
        information: gaussian.mean * precision,
    }
}

fn combine(prior: Gaussian, likelihood: Natural) -> Gaussian {
    let combined = natural_from_gaussian(prior).add(likelihood);
    gaussian_from_natural(combined).unwrap_or(prior)
}

fn fcmp(left: f64, right: f64) -> Ordering {
    left.partial_cmp(&right)
        .unwrap_or(match (left.is_nan(), right.is_nan()) {
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            _ => Ordering::Equal,
        })
}

fn process_variance_of(
    defaults: &[f64],
    per_dimension: &BTreeMap<String, Vec<f64>>,
    dimension: &str,
    depth: usize,
) -> f64 {
    per_dimension
        .get(dimension)
        .map(Vec::as_slice)
        .unwrap_or(defaults)[depth]
}

/// The message a cell at `path_len` sends upward (zero for the root).
fn message_of(
    cell: &Cell,
    path_len: usize,
    dimension: &str,
    defaults: &[f64],
    per_dimension: &BTreeMap<String, Vec<f64>>,
) -> Natural {
    if path_len == 0 {
        return Natural::default();
    }
    let likelihood = AddressedField::subtree(cell);
    let Some(like) = gaussian_from_natural(likelihood) else {
        return Natural::default();
    };
    let transition = process_variance_of(defaults, per_dimension, dimension, path_len - 1);
    let prior = cell.prior.unwrap_or(0.0);
    natural_from_gaussian(Gaussian {
        mean: like.mean - prior,
        variance: like.variance + transition,
    })
}

/// Interned string handle. Path segments, option names and dimension names
/// repeat across thousands of cells; one shared allocation serves them all.
type Seg = Arc<str>;

/// Deduplicates strings stored by the field. It carries no state of its own, so
/// two fields are equal regardless of how their interners were populated.
#[derive(Clone, Debug, Default)]
struct Interner {
    set: HashSet<Seg>,
    /// Strings of compacted paths that something outside the field (a held
    /// [`CompactDecision`], a cloned field) still pinned at release time.
    pending: Vec<Seg>,
    retry_at: usize,
}

impl PartialEq for Interner {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Interner {
    fn intern(&mut self, value: &str) -> Seg {
        if let Some(found) = self.set.get(value) {
            return found.clone();
        }
        let seg: Seg = Arc::from(value);
        self.set.insert(seg.clone());
        seg
    }

    /// Drop interned strings that nothing references any more. `fresh` holds
    /// the strings of just-removed paths; the caller must have dropped every
    /// other temporary clone first. Strings still pinned from outside are kept
    /// on a pending list and retried: always while it is short, and each time it
    /// doubles after that, so the retries cost O(1) amortised per release.
    fn release(&mut self, mut fresh: Vec<Seg>) {
        fresh.sort_unstable();
        fresh.dedup_by(|a, b| Arc::ptr_eq(a, b));
        // references: the set, `fresh`, and a duplicate on `pending` if any
        for segment in fresh {
            if Arc::strong_count(&segment) == 2 {
                self.set.remove(&segment);
            } else {
                self.pending.push(segment);
            }
        }
        if self.pending.len() <= 64 || self.pending.len() >= self.retry_at {
            self.pending.sort_unstable();
            self.pending.dedup_by(|a, b| Arc::ptr_eq(a, b));
            let set = &mut self.set;
            // references: the set and this list entry
            self.pending.retain(|segment| {
                if Arc::strong_count(segment) == 2 {
                    set.remove(segment);
                    false
                } else {
                    true
                }
            });
            self.retry_at = (self.pending.len() * 2).max(128);
        }
    }

    /// The interned handle when one exists, else a fresh unregistered one.
    fn lookup(&self, value: &str) -> Seg {
        self.set
            .get(value)
            .cloned()
            .unwrap_or_else(|| Arc::from(value))
    }
}

/// A parent path with the summed child messages per (option, dimension).
type ChildSums = (Vec<Seg>, HashMap<(Seg, Seg), Natural>);

/// One stored parameter at a path, ordered by (option, dimension).
#[derive(Clone, Debug, PartialEq)]
struct Entry {
    option: Seg,
    dimension: Seg,
    cell: Cell,
}

/// A cell under an option key inside a large node.
#[derive(Clone, Debug, PartialEq)]
struct DimCell {
    dimension: Seg,
    cell: Cell,
}

/// A borrowed (option, dimension, cell) triple.
#[derive(Clone, Copy)]
struct EntryRef<'a> {
    option: &'a Seg,
    dimension: &'a Seg,
    cell: &'a Cell,
}

/// Nodes with more cells than this switch from one sorted vector (compact, a
/// handful of cells per path) to a map by option, so that a path holding
/// thousands of options keeps O(log n) inserts instead of O(n) vector shifts.
const LARGE_NODE: usize = 32;

#[derive(Clone, Debug)]
#[allow(clippy::box_collection)] // boxed on purpose: keeps Node at 32 bytes
enum Store {
    Small(Vec<Entry>),
    Large(Box<BTreeMap<Seg, Vec<DimCell>>>),
}

/// All cells at one address path, ordered by (option, dimension).
#[derive(Clone, Debug)]
struct Node {
    /// Number of cells with `Cell::indexed` set (the old `path_index` bucket).
    indexed: u32,
    store: Store,
}

impl Default for Node {
    fn default() -> Self {
        Self {
            indexed: 0,
            store: Store::Small(Vec::new()),
        }
    }
}

impl PartialEq for Node {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len()
            && self.iter().zip(other.iter()).all(|(left, right)| {
                left.option == right.option
                    && left.dimension == right.dimension
                    && left.cell == right.cell
            })
    }
}

enum Iter<'a> {
    Small(std::slice::Iter<'a, Entry>),
    Large {
        outer: std::collections::btree_map::Iter<'a, Seg, Vec<DimCell>>,
        current: Option<(&'a Seg, std::slice::Iter<'a, DimCell>)>,
    },
    One(&'a Seg, std::slice::Iter<'a, DimCell>),
}

impl<'a> Iterator for Iter<'a> {
    type Item = EntryRef<'a>;

    fn next(&mut self) -> Option<EntryRef<'a>> {
        match self {
            Iter::Small(entries) => entries.next().map(|entry| EntryRef {
                option: &entry.option,
                dimension: &entry.dimension,
                cell: &entry.cell,
            }),
            Iter::One(option, cells) => cells.next().map(|cell| EntryRef {
                option,
                dimension: &cell.dimension,
                cell: &cell.cell,
            }),
            Iter::Large { outer, current } => loop {
                if let Some((option, cells)) = current {
                    if let Some(cell) = cells.next() {
                        return Some(EntryRef {
                            option,
                            dimension: &cell.dimension,
                            cell: &cell.cell,
                        });
                    }
                }
                let (option, cells) = outer.next()?;
                *current = Some((option, cells.iter()));
            },
        }
    }
}

fn find_small(entries: &[Entry], option: &str, dimension: &str) -> Result<usize, usize> {
    entries.binary_search_by(|entry| (&*entry.option, &*entry.dimension).cmp(&(option, dimension)))
}

fn find_dim(cells: &[DimCell], dimension: &str) -> Result<usize, usize> {
    cells.binary_search_by(|cell| (*cell.dimension).cmp(dimension))
}

impl Node {
    fn len(&self) -> usize {
        match &self.store {
            Store::Small(entries) => entries.len(),
            Store::Large(map) => map.values().map(Vec::len).sum(),
        }
    }

    fn is_empty(&self) -> bool {
        match &self.store {
            Store::Small(entries) => entries.is_empty(),
            Store::Large(map) => map.is_empty(),
        }
    }

    fn has_indexed(&self) -> bool {
        self.indexed > 0
    }

    fn iter(&self) -> Iter<'_> {
        match &self.store {
            Store::Small(entries) => Iter::Small(entries.iter()),
            Store::Large(map) => Iter::Large {
                outer: map.iter(),
                current: None,
            },
        }
    }

    /// The entries of one option, in dimension order.
    fn run<'a>(&'a self, option: &str) -> Iter<'a> {
        match &self.store {
            Store::Small(entries) => {
                let low = entries.partition_point(|entry| &*entry.option < option);
                let high = low + entries[low..].partition_point(|entry| &*entry.option == option);
                Iter::Small(entries[low..high].iter())
            }
            Store::Large(map) => match map.get_key_value(option) {
                Some((key, cells)) => Iter::One(key, cells.iter()),
                None => Iter::Small([].iter()),
            },
        }
    }

    fn get(&self, option: &str, dimension: &str) -> Option<&Cell> {
        match &self.store {
            Store::Small(entries) => find_small(entries, option, dimension)
                .ok()
                .map(|at| &entries[at].cell),
            Store::Large(map) => {
                let cells = map.get(option)?;
                find_dim(cells, dimension).ok().map(|at| &cells[at].cell)
            }
        }
    }

    fn get_mut(&mut self, option: &str, dimension: &str) -> Option<&mut Cell> {
        match &mut self.store {
            Store::Small(entries) => find_small(entries, option, dimension)
                .ok()
                .map(move |at| &mut entries[at].cell),
            Store::Large(map) => {
                let cells = map.get_mut(option)?;
                find_dim(cells, dimension)
                    .ok()
                    .map(move |at| &mut cells[at].cell)
            }
        }
    }

    /// Make sure a (default) cell exists for the coordinate.
    fn ensure(&mut self, option: &Seg, dimension: &Seg) {
        match &mut self.store {
            Store::Small(entries) => {
                if let Err(at) = find_small(entries, option, dimension) {
                    // At most LARGE_NODE entries: exact growth wastes no slack and
                    // the reallocation copy stays tiny.
                    entries.reserve_exact(1);
                    entries.insert(
                        at,
                        Entry {
                            option: option.clone(),
                            dimension: dimension.clone(),
                            cell: Cell::default(),
                        },
                    );
                    if entries.len() > LARGE_NODE {
                        let mut map: BTreeMap<Seg, Vec<DimCell>> = BTreeMap::new();
                        for entry in std::mem::take(entries) {
                            map.entry(entry.option).or_default().push(DimCell {
                                dimension: entry.dimension,
                                cell: entry.cell,
                            });
                        }
                        self.store = Store::Large(Box::new(map));
                    }
                }
            }
            Store::Large(map) => {
                let cells = map.entry(option.clone()).or_default();
                if let Err(at) = find_dim(cells, dimension) {
                    cells.insert(
                        at,
                        DimCell {
                            dimension: dimension.clone(),
                            cell: Cell::default(),
                        },
                    );
                }
            }
        }
    }

    fn mark_indexed(&mut self, option: &str, dimension: &str) {
        let newly = match self.get_mut(option, dimension) {
            Some(cell) if !cell.indexed => {
                cell.indexed = true;
                true
            }
            _ => false,
        };
        if newly {
            self.indexed += 1;
        }
    }

    fn remove(&mut self, option: &str, dimension: &str) {
        let removed = match &mut self.store {
            Store::Small(entries) => find_small(entries, option, dimension)
                .ok()
                .map(|at| entries.remove(at).cell),
            Store::Large(map) => {
                let Some(cells) = map.get_mut(option) else {
                    return;
                };
                let removed = find_dim(cells, dimension)
                    .ok()
                    .map(|at| cells.remove(at).cell);
                if cells.is_empty() {
                    map.remove(option);
                }
                removed
            }
        };
        if removed.is_some_and(|cell| cell.indexed) {
            self.indexed -= 1;
        }
    }

    fn for_each_mut(&mut self, mut f: impl FnMut(&Seg, &Seg, &mut Cell)) {
        match &mut self.store {
            Store::Small(entries) => {
                for entry in entries {
                    f(&entry.option, &entry.dimension, &mut entry.cell);
                }
            }
            Store::Large(map) => {
                for (option, cells) in map.iter_mut() {
                    for cell in cells {
                        f(option, &cell.dimension, &mut cell.cell);
                    }
                }
            }
        }
    }
}

fn is_explicit(cell: &Cell) -> bool {
    cell.prior.is_some()
        || cell.weight.is_some()
        || cell.gate.is_some()
        || !is_empty_evidence(&cell.evidence)
}

/// One residual along a decision path. The depth is the sample's index in
/// [`DimensionSample::contributions`]: index 0 is the implicit root, index `i`
/// the first `i` coordinates of the decision path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidualSample {
    pub posterior_mean: f64,
    pub posterior_variance: f64,
    pub residual_mean: f64,
    pub declared_prior: f64,
    pub observations: u64,
}

/// One dimension of a [`OptionSample`]. Read-only: the contributions line up
/// with the decision path, which expansion relies on.
#[derive(Clone, Debug, PartialEq)]
pub struct DimensionSample {
    dimension: Arc<str>,
    mean: f64,
    variance: f64,
    weight: f64,
    contribution: f64,
    contributions: Vec<ResidualSample>,
}

impl DimensionSample {
    pub fn dimension(&self) -> &str {
        &self.dimension
    }
    pub fn mean(&self) -> f64 {
        self.mean
    }
    pub fn variance(&self) -> f64 {
        self.variance
    }
    pub fn weight(&self) -> f64 {
        self.weight
    }
    pub fn contribution(&self) -> f64 {
        self.contribution
    }
    /// Root first, then one sample per path coordinate; empty when the
    /// dimension holds no numeric state on the path.
    pub fn contributions(&self) -> &[ResidualSample] {
        &self.contributions
    }
}

/// One ranked option of a [`CompactDecision`] (read-only).
#[derive(Clone, Debug, PartialEq)]
pub struct OptionSample {
    option: Arc<str>,
    viable: bool,
    expected_score: f64,
    score_variance: f64,
    decision_score: f64,
    dimensions: Vec<DimensionSample>,
}

impl OptionSample {
    pub fn option(&self) -> &str {
        &self.option
    }
    pub fn viable(&self) -> bool {
        self.viable
    }
    pub fn expected_score(&self) -> f64 {
        self.expected_score
    }
    pub fn score_variance(&self) -> f64 {
        self.score_variance
    }
    pub fn decision_score(&self) -> f64 {
        self.decision_score
    }
    pub fn dimensions(&self) -> &[DimensionSample] {
        &self.dimensions
    }
}

/// A decision without materialised addresses: traces refer to the decision path
/// by depth and options and dimensions are shared strings. Numerically identical
/// to [`FieldDecision`]; call [`CompactDecision::into_decision`] to build the
/// address maps, or [`CompactDecision::expand_option`] for one option only.
///
/// The decision remembers a fingerprint of the layer names it was made under.
/// Expanding it against a field with a different schema returns
/// [`FieldError::InvalidSchema`] instead of producing wrong addresses.
#[derive(Clone, Debug, PartialEq)]
pub struct CompactDecision {
    path: Vec<Arc<str>>,
    schema: u64,
    pub policy: DecisionPolicy,
    alternatives: Vec<OptionSample>,
    pub work: ResolveWork,
}

/// FNV-1a over the length-prefixed layer names.
fn schema_fingerprint(layers: &[String]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut feed = |bytes: &[u8]| {
        for byte in bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    };
    feed(&(layers.len() as u64).to_le_bytes());
    for layer in layers {
        feed(&(layer.len() as u64).to_le_bytes());
        feed(layer.as_bytes());
    }
    hash
}

impl CompactDecision {
    /// The decision path, one value per leading layer of the field.
    pub fn path(&self) -> &[Arc<str>] {
        &self.path
    }

    /// The ranked options, best first.
    pub fn alternatives(&self) -> &[OptionSample] {
        &self.alternatives
    }

    fn check(&self, field: &AddressedField) -> Result<(), FieldError> {
        if self.schema == schema_fingerprint(&field.layers) && self.path.len() <= field.layers.len()
        {
            Ok(())
        } else {
            Err(FieldError::InvalidSchema)
        }
    }

    /// Materialise the full [`FieldDecision`] (the cost the compact form avoids).
    /// `Err(InvalidSchema)` when `field` has different layers than the field
    /// that made the decision.
    pub fn into_decision(self, field: &AddressedField) -> Result<FieldDecision, FieldError> {
        self.check(field)?;
        let address = field.address_for_path(&self.path);
        let path = self.path;
        Ok(FieldDecision {
            address,
            policy: self.policy,
            alternatives: self
                .alternatives
                .into_iter()
                .map(|option| expand_option(field, &path, option))
                .collect(),
            work: self.work,
        })
    }

    /// Materialise one alternative, e.g. only the selected option of a receipt.
    pub fn expand_option(
        &self,
        field: &AddressedField,
        option: &str,
    ) -> Result<Option<FieldResolvedOption>, FieldError> {
        self.check(field)?;
        Ok(self
            .alternatives
            .iter()
            .find(|candidate| &*candidate.option == option)
            .map(|candidate| expand_option(field, &self.path, candidate.clone())))
    }

    /// The decision address only.
    pub fn address(&self, field: &AddressedField) -> Result<Address, FieldError> {
        self.check(field)?;
        Ok(field.address_for_path(&self.path))
    }
}

/// Callers have checked the schema; samples are read-only, so every
/// contribution depth is within the path.
fn expand_option(
    field: &AddressedField,
    path: &[Seg],
    option: OptionSample,
) -> FieldResolvedOption {
    FieldResolvedOption {
        option: option.option.to_string(),
        viable: option.viable,
        expected_score: option.expected_score,
        score_variance: option.score_variance,
        decision_score: option.decision_score,
        dimensions: option
            .dimensions
            .into_iter()
            .map(|dimension| FieldDimensionTrace {
                dimension: dimension.dimension.to_string(),
                mean: dimension.mean,
                variance: dimension.variance,
                weight: dimension.weight,
                contribution: dimension.contribution,
                contributions: dimension
                    .contributions
                    .into_iter()
                    .enumerate()
                    .map(|(depth, sample)| ResidualTrace {
                        address: if depth == 0 {
                            Address::new()
                        } else {
                            field.address_for_path(&path[..depth])
                        },
                        posterior_mean: sample.posterior_mean,
                        posterior_variance: sample.posterior_variance,
                        residual_mean: sample.residual_mean,
                        declared_prior: sample.declared_prior,
                        observations: sample.observations,
                    })
                    .collect(),
            })
            .collect(),
    }
}

/// A sparse addressed field. Stored state grows only when a product declares a
/// parameter or supplies evidence for an address/option/dimension coordinate.
///
/// Cells live in one map keyed by address path (stored once per path) whose
/// nodes are sorted (option, dimension) vectors; strings are interned. The old
/// separate `path_index` and `state_dimensions` indexes are derived: an entry
/// exists in the node for every stored cell, and `Cell::indexed` marks the
/// explicitly declared ones.
#[derive(Clone, Debug, PartialEq)]
pub struct AddressedField {
    pub layers: Vec<String>,
    default_root_process_variance: f64,
    default_process_variance: Vec<f64>,
    dimension_root_process_variance: BTreeMap<String, f64>,
    dimension_process_variance: BTreeMap<String, Vec<f64>>,
    nodes: BTreeMap<Box<[Seg]>, Node>,
    interner: Interner,
    process_variance_frozen: bool,
}

impl AddressedField {
    pub fn try_new(
        layers: impl IntoIterator<Item = impl Into<String>>,
    ) -> Result<Self, FieldError> {
        let layers: Vec<String> = layers.into_iter().map(Into::into).collect();
        let unique: BTreeSet<_> = layers.iter().collect();
        if layers.iter().any(|layer| layer.is_empty()) || unique.len() != layers.len() {
            return Err(FieldError::InvalidSchema);
        }
        Ok(Self {
            default_root_process_variance: 1.0,
            default_process_variance: vec![1.0; layers.len()],
            layers,
            dimension_root_process_variance: BTreeMap::new(),
            dimension_process_variance: BTreeMap::new(),
            nodes: BTreeMap::new(),
            interner: Interner::default(),
            process_variance_frozen: false,
        })
    }

    /// Construct a field from a static product schema.
    ///
    /// # Panics
    ///
    /// Panics if the schema contains empty or duplicate layer names.
    /// Use [`AddressedField::try_new`] for runtime-supplied schemas.
    pub fn new(layers: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self::try_new(layers).expect("address schemas must contain unique non-empty layers")
    }

    fn layer_index(&self, layer: &str) -> Option<usize> {
        self.layers.iter().position(|candidate| candidate == layer)
    }

    fn path(&self, input: &Address) -> Result<Vec<Seg>, FieldError> {
        self.path_with(input.keys().map(String::as_str), |layer| {
            input.get(layer).map(String::as_str)
        })
    }

    fn path_with<'a>(
        &self,
        mut keys: impl Iterator<Item = &'a str>,
        get: impl Fn(&str) -> Option<&'a str>,
    ) -> Result<Vec<Seg>, FieldError> {
        if keys.any(|axis| self.layer_index(axis).is_none()) {
            return Err(FieldError::UnknownCoordinate);
        }
        let mut path = Vec::new();
        let mut gap = false;
        for layer in &self.layers {
            match get(layer).filter(|value| !value.is_empty()) {
                Some(value) if !gap => path.push(self.interner.lookup(value)),
                Some(_) => return Err(FieldError::AddressGap),
                None => gap = true,
            }
        }
        Ok(path)
    }

    fn address_for_path(&self, path: &[Seg]) -> Address {
        self.layers
            .iter()
            .zip(path)
            .map(|(layer, value)| (layer.clone(), value.to_string()))
            .collect()
    }

    fn cell(&self, path: &[Seg], option: &str, dimension: &str) -> Option<&Cell> {
        self.nodes.get(path)?.get(option, dimension)
    }

    fn cell_mut(&mut self, path: &[Seg], option: &str, dimension: &str) -> Option<&mut Cell> {
        self.nodes.get_mut(path)?.get_mut(option, dimension)
    }

    fn process_variance(&self, dimension: &str, depth: usize) -> f64 {
        process_variance_of(
            &self.default_process_variance,
            &self.dimension_process_variance,
            dimension,
            depth,
        )
    }

    fn root_process_variance(&self, dimension: &str) -> f64 {
        self.dimension_root_process_variance
            .get(dimension)
            .copied()
            .unwrap_or(self.default_root_process_variance)
    }

    pub fn set_default_root_process_variance(&mut self, variance: f64) -> Result<(), FieldError> {
        if self.process_variance_frozen {
            return Err(FieldError::FrozenProcessVariance);
        }
        if !variance.is_finite() || variance <= 0.0 {
            return Err(FieldError::InvalidVariance);
        }
        self.default_root_process_variance = variance;
        self.rebuild_messages();
        Ok(())
    }

    pub fn set_dimension_root_process_variance(
        &mut self,
        dimension: &str,
        variance: f64,
    ) -> Result<(), FieldError> {
        if self.process_variance_frozen {
            return Err(FieldError::FrozenProcessVariance);
        }
        if !variance.is_finite() || variance <= 0.0 {
            return Err(FieldError::InvalidVariance);
        }
        self.dimension_root_process_variance
            .insert(dimension.to_owned(), variance);
        self.rebuild_messages();
        Ok(())
    }

    pub fn set_default_process_variance(
        &mut self,
        layer: &str,
        variance: f64,
    ) -> Result<(), FieldError> {
        if self.process_variance_frozen {
            return Err(FieldError::FrozenProcessVariance);
        }
        if !variance.is_finite() || variance <= 0.0 {
            return Err(FieldError::InvalidVariance);
        }
        let index = self.layer_index(layer).ok_or(FieldError::UnknownLayer)?;
        self.default_process_variance[index] = variance;
        self.rebuild_messages();
        Ok(())
    }

    pub fn set_dimension_process_variance(
        &mut self,
        dimension: &str,
        layer: &str,
        variance: f64,
    ) -> Result<(), FieldError> {
        if self.process_variance_frozen {
            return Err(FieldError::FrozenProcessVariance);
        }
        if !variance.is_finite() || variance <= 0.0 {
            return Err(FieldError::InvalidVariance);
        }
        let index = self.layer_index(layer).ok_or(FieldError::UnknownLayer)?;
        let variances = self
            .dimension_process_variance
            .entry(dimension.to_owned())
            .or_insert_with(|| self.default_process_variance.clone());
        variances[index] = variance;
        self.rebuild_messages();
        Ok(())
    }

    pub fn writer(&mut self, floor: &str) -> Option<FieldWriter<'_>> {
        let floor = self.layer_index(floor)?;
        Some(FieldWriter {
            field: self,
            floor: Some(floor),
        })
    }

    /// A product-authority writer that can declare policy at the implicit root.
    pub fn root_writer(&mut self) -> FieldWriter<'_> {
        FieldWriter {
            field: self,
            floor: None,
        }
    }

    fn ensure_path(&mut self, path: &[Seg], option: &str, dimension: &str) {
        let option = self.interner.intern(option);
        let dimension = self.interner.intern(dimension);
        for depth in 0..=path.len() {
            let prefix = &path[..depth];
            if !self.nodes.contains_key(prefix) {
                let key: Box<[Seg]> = prefix
                    .iter()
                    .map(|segment| self.interner.intern(segment))
                    .collect();
                self.nodes.insert(key, Node::default());
            }
            self.nodes
                .get_mut(prefix)
                .expect("node just ensured")
                .ensure(&option, &dimension);
        }
    }

    fn index_coordinate(&mut self, path: &[Seg], option: &str, dimension: &str) {
        if let Some(node) = self.nodes.get_mut(path) {
            node.mark_indexed(option, dimension);
        }
    }

    fn subtree(cell: &Cell) -> Natural {
        cell.evidence.natural().add(cell.child_messages)
    }

    /// The message a cell at `path_len` sends upward (zero for the root).
    fn message_for(&self, cell: &Cell, path_len: usize, dimension: &str) -> Natural {
        message_of(
            cell,
            path_len,
            dimension,
            &self.default_process_variance,
            &self.dimension_process_variance,
        )
    }

    fn recompute_up(&mut self, path: &[Seg], option: &str, dimension: &str) -> usize {
        let mut updated = 0;
        for depth in (0..=path.len()).rev() {
            let prefix = &path[..depth];
            let (previous, next) = match self.cell(prefix, option, dimension) {
                Some(cell) => (
                    cell.message_to_parent,
                    self.message_for(cell, depth, dimension),
                ),
                None => (Natural::default(), Natural::default()),
            };
            if let Some(cell) = self.cell_mut(prefix, option, dimension) {
                cell.message_to_parent = next;
            }
            updated += 1;
            if depth > 0 {
                if let Some(parent) = self.cell_mut(&path[..depth - 1], option, dimension) {
                    parent.child_messages = parent.child_messages.sub(previous).add(next);
                }
            }
        }
        updated
    }

    fn rebuild_messages(&mut self) {
        for node in self.nodes.values_mut() {
            node.for_each_mut(|_, _, cell| {
                cell.child_messages = Natural::default();
                cell.message_to_parent = Natural::default();
            });
        }
        let max_len = self.nodes.keys().map(|key| key.len()).max().unwrap_or(0);
        // Deepest layer first; within a layer in path order, so each parent sums
        // its children in the same order as a sorted-key sweep.
        for len in (0..=max_len).rev() {
            let defaults = &self.default_process_variance;
            let per_dimension = &self.dimension_process_variance;
            let mut pending: Vec<ChildSums> = Vec::new();
            let mut group: Option<ChildSums> = None;
            for (path, node) in self.nodes.iter_mut().filter(|(path, _)| path.len() == len) {
                node.for_each_mut(|option, dimension, cell| {
                    let next = message_of(cell, len, dimension, defaults, per_dimension);
                    cell.message_to_parent = next;
                    if len == 0 {
                        return;
                    }
                    let parent = &path[..len - 1];
                    if !group
                        .as_ref()
                        .is_some_and(|(open, _)| open.as_slice() == parent)
                    {
                        if let Some(done) = group.take() {
                            pending.push(done);
                        }
                        group = Some((parent.to_vec(), HashMap::new()));
                    }
                    // Per (option, dimension) the children arrive in path order, so
                    // each sum adds in the same order as a sorted-key sweep.
                    let sums = &mut group.as_mut().expect("group opened").1;
                    let sum = sums.entry((option.clone(), dimension.clone())).or_default();
                    *sum = sum.add(next);
                });
            }
            pending.extend(group);
            for (parent, sums) in pending {
                for ((option, dimension), sum) in sums {
                    if let Some(cell) = self.cell_mut(&parent, &option, &dimension) {
                        cell.child_messages = cell.child_messages.add(sum);
                    }
                }
            }
        }
    }

    fn set_prior(
        &mut self,
        path: &[Seg],
        option: &str,
        dimension: &str,
        value: f64,
    ) -> Result<(), FieldError> {
        if !value.is_finite() {
            return Err(FieldError::InvalidObservation);
        }
        self.ensure_path(path, option, dimension);
        self.index_coordinate(path, option, dimension);
        self.cell_mut(path, option, dimension)
            .expect("ensured cell")
            .prior = Some(value);
        self.recompute_up(path, option, dimension);
        Ok(())
    }

    fn set_weight(
        &mut self,
        path: &[Seg],
        option: &str,
        dimension: &str,
        value: f64,
    ) -> Result<(), FieldError> {
        if !value.is_finite() {
            return Err(FieldError::InvalidObservation);
        }
        self.ensure_path(path, option, dimension);
        self.index_coordinate(path, option, dimension);
        self.cell_mut(path, option, dimension)
            .expect("ensured cell")
            .weight = Some(value);
        Ok(())
    }

    fn set_gate(
        &mut self,
        path: &[Seg],
        option: &str,
        dimension: &str,
        value: bool,
    ) -> Result<(), FieldError> {
        self.ensure_path(path, option, dimension);
        self.index_coordinate(path, option, dimension);
        self.cell_mut(path, option, dimension)
            .expect("ensured cell")
            .gate = Some(value);
        Ok(())
    }

    fn merge_evidence(
        &mut self,
        path: &[Seg],
        option: &str,
        dimension: &str,
        evidence: Evidence,
    ) -> Result<usize, FieldError> {
        if !evidence.precision.is_finite()
            || evidence.precision < 0.0
            || !evidence.information.is_finite()
            || (evidence.precision == 0.0 && evidence.information != 0.0)
            || evidence.observations > MAX_SAFE_OBSERVATIONS
        {
            return Err(FieldError::InvalidObservation);
        }
        let target = self
            .cell(path, option, dimension)
            .map(|cell| cell.evidence)
            .unwrap_or_default();
        if !(target.precision + evidence.precision).is_finite()
            || !(target.information + evidence.information).is_finite()
        {
            return Err(FieldError::InvalidObservation);
        }
        self.ensure_path(path, option, dimension);
        self.index_coordinate(path, option, dimension);
        self.cell_mut(path, option, dimension)
            .expect("ensured cell")
            .evidence
            .merge(evidence);
        Ok(self.recompute_up(path, option, dimension))
    }

    fn discount_evidence(
        &mut self,
        path: &[Seg],
        option: &str,
        dimension: &str,
        factor: f64,
    ) -> Result<DiscountTrace, FieldError> {
        if !factor.is_finite() || !(0.0..=1.0).contains(&factor) {
            return Err(FieldError::InvalidDiscount);
        }
        let precision_before = self
            .cell(path, option, dimension)
            .filter(|cell| cell.evidence.observations > 0)
            .map(|cell| cell.evidence.precision)
            .ok_or(FieldError::NoEvidence)?;
        let cell = self
            .cell_mut(path, option, dimension)
            .expect("checked evidence cell");
        cell.evidence.discount(factor);
        let precision_after = cell.evidence.precision;
        let updated_nodes = self.recompute_up(path, option, dimension);
        Ok(DiscountTrace {
            address: self.address_for_path(path),
            option: option.to_owned(),
            dimension: dimension.to_owned(),
            factor,
            precision_before,
            precision_after,
            updated_nodes,
        })
    }

    /// Collapse one retired non-root subtree into an exact Gaussian likelihood
    /// on its parent. This preserves ancestor and sibling posteriors for the
    /// current process-variance model while releasing descendant state.
    fn compact_subtree(
        &mut self,
        path: &[Seg],
        option: &str,
        dimension: &str,
    ) -> Result<(CompactionTrace, Vec<Seg>), FieldError> {
        if path.is_empty() {
            return Err(FieldError::RootCompaction);
        }
        let message = self
            .cell(path, option, dimension)
            .map(|cell| cell.message_to_parent)
            .filter(|message| message.precision > 0.0)
            .ok_or(FieldError::NoEvidence)?;

        let mut compacted: Vec<Box<[Seg]>> = Vec::new();
        let mut observations = 0_u64;
        for (indexed_path, node) in self
            .nodes
            .range::<[Seg], _>((Bound::Included(path), Bound::Unbounded))
        {
            if !indexed_path.starts_with(path) {
                break;
            }
            if let Some(cell) = node.get(option, dimension) {
                observations = observations
                    .saturating_add(cell.evidence.observations)
                    .min(MAX_SAFE_OBSERVATIONS);
                compacted.push(indexed_path.clone());
            }
        }

        let parent_path = &path[..path.len() - 1];
        let parent = self
            .cell_mut(parent_path, option, dimension)
            .expect("observed descendants have an ensured parent");
        if !(parent.evidence.precision + message.precision).is_finite()
            || !(parent.evidence.information + message.information).is_finite()
        {
            return Err(FieldError::InvalidObservation);
        }
        parent.child_messages = parent.child_messages.sub(message);
        parent.evidence.merge(Evidence {
            precision: message.precision,
            information: message.information,
            observations,
        });

        for indexed_path in &compacted {
            let node = self
                .nodes
                .get_mut(&**indexed_path)
                .expect("compacted node exists");
            node.remove(option, dimension);
            if node.is_empty() {
                self.nodes.remove(&**indexed_path);
            }
        }
        // Interned strings only the removed paths referenced are released by
        // the caller, once its own path clones are gone.
        let released: Vec<Seg> = compacted
            .iter()
            .flat_map(|indexed_path| indexed_path.iter().cloned())
            .collect();
        let removed_cells = compacted.len();
        drop(compacted);
        self.index_coordinate(parent_path, option, dimension);
        self.process_variance_frozen = true;
        let updated_nodes = self.recompute_up(parent_path, option, dimension);

        Ok((
            CompactionTrace {
                address: self.address_for_path(path),
                compacted_into: self.address_for_path(parent_path),
                option: option.to_owned(),
                dimension: dimension.to_owned(),
                observations,
                removed_cells,
                updated_nodes,
            },
            released,
        ))
    }

    fn posterior_path(
        &self,
        path: &[Seg],
        option: &str,
        dimension: &str,
        work: &mut ResolveWork,
    ) -> Vec<ResidualSample> {
        work.parameter_lookups += 1;
        let root_cell = self.cell(&[], option, dimension);
        let root_prior = root_cell.and_then(|cell| cell.prior).unwrap_or(0.0);
        let mut external = Gaussian {
            mean: root_prior,
            variance: self.root_process_variance(dimension),
        };
        let mut posterior = combine(external, root_cell.map(Self::subtree).unwrap_or_default());
        let mut traces = Vec::with_capacity(path.len() + 1);
        traces.push(ResidualSample {
            posterior_mean: posterior.mean,
            posterior_variance: posterior.variance,
            residual_mean: posterior.mean,
            declared_prior: root_prior,
            observations: root_cell
                .map(|cell| cell.evidence.observations)
                .unwrap_or(0),
        });

        for depth in 0..path.len() {
            work.parameter_lookups += 2;
            let parent_cell = self.cell(&path[..depth], option, dimension);
            let child_cell = self.cell(&path[..=depth], option, dimension);
            let selected_message = child_cell
                .map(|cell| cell.message_to_parent)
                .unwrap_or_default();
            let outside_child = parent_cell
                .map(|cell| Self::subtree(cell).sub(selected_message))
                .unwrap_or_default();
            let parent_cavity = combine(external, outside_child);
            let child_prior = child_cell.and_then(|cell| cell.prior).unwrap_or(0.0);
            external = Gaussian {
                mean: parent_cavity.mean + child_prior,
                variance: parent_cavity.variance + self.process_variance(dimension, depth),
            };
            let previous_mean = posterior.mean;
            posterior = combine(external, child_cell.map(Self::subtree).unwrap_or_default());
            traces.push(ResidualSample {
                posterior_mean: posterior.mean,
                posterior_variance: posterior.variance,
                residual_mean: posterior.mean - previous_mean,
                declared_prior: child_prior,
                observations: child_cell
                    .map(|cell| cell.evidence.observations)
                    .unwrap_or(0),
            });
        }
        traces
    }

    fn candidates_on_path(
        &self,
        path: &[Seg],
        work: &mut ResolveWork,
    ) -> BTreeMap<Seg, BTreeSet<Seg>> {
        let mut candidates: BTreeMap<Seg, BTreeSet<Seg>> = BTreeMap::new();
        for depth in 0..=path.len() {
            work.address_nodes += 1;
            let Some(node) = self.nodes.get(&path[..depth]) else {
                continue;
            };
            for entry in node.iter().filter(|entry| entry.cell.indexed) {
                work.stored_cells_visited += 1;
                if &**entry.option != SHARED {
                    candidates
                        .entry(entry.option.clone())
                        .or_default()
                        .insert(entry.dimension.clone());
                }
            }
        }
        self.extend_with_state(path, &mut candidates, work);
        candidates
    }

    /// Add every stored dimension of each candidate option along the path.
    fn extend_with_state(
        &self,
        path: &[Seg],
        candidates: &mut BTreeMap<Seg, BTreeSet<Seg>>,
        work: &mut ResolveWork,
    ) {
        for depth in 0..=path.len() {
            let node = self.nodes.get(&path[..depth]);
            for (option, target) in candidates.iter_mut() {
                work.parameter_lookups += 1;
                let Some(node) = node else { continue };
                let mut seen = 0;
                for entry in node.run(option) {
                    seen += 1;
                    target.insert(entry.dimension.clone());
                }
                work.stored_cells_visited += seen;
            }
        }
    }

    /// Discover only explicitly allowed candidates without scanning unrelated
    /// options stored at shared ancestors. The allow-list restricts an
    /// addressed decision; it does not manufacture an absent candidate.
    fn candidates_among(
        &self,
        path: &[Seg],
        options: &BTreeSet<String>,
        work: &mut ResolveWork,
    ) -> BTreeMap<Seg, BTreeSet<Seg>> {
        let mut candidates: BTreeMap<Seg, BTreeSet<Seg>> = BTreeMap::new();
        for depth in 0..=path.len() {
            work.address_nodes += 1;
            let Some(node) = self.nodes.get(&path[..depth]) else {
                continue;
            };
            if !node.has_indexed() {
                continue;
            }
            for option in options {
                work.parameter_lookups += 1;
                for entry in node.run(option) {
                    work.parameter_lookups += 1;
                    if !entry.cell.indexed {
                        continue;
                    }
                    work.stored_cells_visited += 1;
                    candidates
                        .entry(entry.option.clone())
                        .or_default()
                        .insert(entry.dimension.clone());
                }
            }
        }
        self.extend_with_state(path, &mut candidates, work);
        candidates
    }

    fn weight_on_path(
        &self,
        path: &[Seg],
        option: &str,
        dimension: &str,
        work: &mut ResolveWork,
    ) -> f64 {
        let mut sum = 0.0;
        let mut found = false;
        for depth in 0..=path.len() {
            for candidate in [SHARED, option] {
                work.parameter_lookups += 1;
                if let Some(weight) = self
                    .cell(&path[..depth], candidate, dimension)
                    .and_then(|cell| cell.weight)
                {
                    sum += weight;
                    found = true;
                }
            }
        }
        if found {
            sum
        } else {
            1.0
        }
    }

    fn gate_on_path(
        &self,
        path: &[Seg],
        option: &str,
        dimension: &str,
        work: &mut ResolveWork,
    ) -> bool {
        for depth in 0..=path.len() {
            work.parameter_lookups += 1;
            if self
                .cell(&path[..depth], option, dimension)
                .and_then(|cell| cell.gate)
                == Some(false)
            {
                return false;
            }
        }
        true
    }

    fn numeric_on_path(
        &self,
        path: &[Seg],
        option: &str,
        dimension: &str,
        work: &mut ResolveWork,
    ) -> bool {
        for depth in 0..=path.len() {
            work.parameter_lookups += 1;
            if self
                .cell(&path[..depth], option, dimension)
                .is_some_and(|cell| {
                    cell.prior.is_some()
                        || cell.evidence.precision > 0.0
                        || cell.evidence.observations > 0
                        || cell.child_messages.precision > 0.0
                })
            {
                return true;
            }
        }
        false
    }

    fn decide_candidates(
        &self,
        path: Vec<Seg>,
        policy: DecisionPolicy,
        candidates: BTreeMap<Seg, BTreeSet<Seg>>,
        mut work: ResolveWork,
    ) -> CompactDecision {
        let temperature = if policy.temperature.is_finite() {
            policy.temperature.max(0.0)
        } else {
            0.0
        };
        let policy = DecisionPolicy { temperature };
        let mut alternatives = Vec::with_capacity(candidates.len());
        for (option, dimensions) in candidates {
            let mut viable = true;
            let mut expected_score = 0.0;
            let mut score_variance = 0.0;
            let mut traces = Vec::with_capacity(dimensions.len());
            for dimension in dimensions {
                if !self.gate_on_path(&path, &option, &dimension, &mut work) {
                    viable = false;
                }
                let numeric = self.numeric_on_path(&path, &option, &dimension, &mut work);
                let contributions = if numeric {
                    self.posterior_path(&path, &option, &dimension, &mut work)
                } else {
                    Vec::new()
                };
                let (mean, variance) = contributions
                    .last()
                    .map(|trace| (trace.posterior_mean, trace.posterior_variance))
                    .unwrap_or((0.0, 0.0));
                let weight = if numeric {
                    self.weight_on_path(&path, &option, &dimension, &mut work)
                } else {
                    0.0
                };
                let contribution = mean * weight;
                expected_score += contribution;
                score_variance += variance * weight * weight;
                traces.push(DimensionSample {
                    dimension,
                    mean,
                    variance,
                    weight,
                    contribution,
                    contributions,
                });
            }
            let decision_score = expected_score - temperature * score_variance.sqrt();
            alternatives.push(OptionSample {
                option,
                viable,
                expected_score,
                score_variance,
                decision_score,
                dimensions: traces,
            });
        }
        alternatives.sort_by(|left, right| {
            right
                .viable
                .cmp(&left.viable)
                .then_with(|| fcmp(left.decision_score, right.decision_score))
                .then_with(|| left.option.cmp(&right.option))
        });
        work.ranked_options = alternatives.len();
        CompactDecision {
            path,
            schema: schema_fingerprint(&self.layers),
            policy,
            alternatives,
            work,
        }
    }

    /// Decide without materialising address maps; see [`CompactDecision`].
    pub fn decide_compact(
        &self,
        input: &Address,
        policy: DecisionPolicy,
    ) -> Result<CompactDecision, FieldError> {
        let path = self.path(input)?;
        let mut work = ResolveWork::default();
        let candidates = self.candidates_on_path(&path, &mut work);
        Ok(self.decide_candidates(path, policy, candidates, work))
    }

    /// Compact form of [`AddressedField::decide_among`].
    pub fn decide_among_compact<S: AsRef<str>>(
        &self,
        input: &Address,
        options: impl IntoIterator<Item = S>,
        policy: DecisionPolicy,
    ) -> Result<CompactDecision, FieldError> {
        let path = self.path(input)?;
        let options = options
            .into_iter()
            .map(|option| option.as_ref().to_owned())
            .collect::<BTreeSet<_>>();
        let mut work = ResolveWork::default();
        let candidates = self.candidates_among(&path, &options, &mut work);
        Ok(self.decide_candidates(path, policy, candidates, work))
    }

    pub fn decide(
        &self,
        input: &Address,
        policy: DecisionPolicy,
    ) -> Result<FieldDecision, FieldError> {
        self.decide_compact(input, policy)?.into_decision(self)
    }

    /// Resolve only options allowed by the current host/product configuration.
    pub fn decide_among<S: AsRef<str>>(
        &self,
        input: &Address,
        options: impl IntoIterator<Item = S>,
        policy: DecisionPolicy,
    ) -> Result<FieldDecision, FieldError> {
        self.decide_among_compact(input, options, policy)?
            .into_decision(self)
    }

    pub fn resolve(
        &self,
        input: &Address,
        policy: DecisionPolicy,
    ) -> Result<Vec<String>, FieldError> {
        Ok(self
            .decide_compact(input, policy)?
            .alternatives
            .into_iter()
            .filter(|candidate| candidate.viable)
            .map(|candidate| candidate.option.to_string())
            .collect())
    }

    pub fn receipt(
        decision: FieldDecision,
        tensor_revision: impl Into<String>,
        selected: impl IntoIterator<Item = impl Into<String>>,
    ) -> RoutingReceipt {
        RoutingReceipt {
            tensor_revision: tensor_revision.into(),
            decision,
            selected: selected.into_iter().map(Into::into).collect(),
        }
    }

    pub fn cells(&self) -> Vec<JsonFieldCell> {
        self.nodes
            .iter()
            .flat_map(|(path, node)| {
                node.iter()
                    .filter(|entry| is_explicit(entry.cell))
                    .map(move |entry| JsonFieldCell {
                        address: self.address_for_path(path),
                        option: entry.option.to_string(),
                        dimension: entry.dimension.to_string(),
                        prior: entry.cell.prior,
                        weight: entry.cell.weight,
                        gate: entry.cell.gate,
                        evidence: entry.cell.evidence,
                    })
            })
            .collect()
    }

    /// Drop every interned string no stored cell references (O(cells)). Compaction
    /// already releases the strings of the subtrees it removes, so this is only
    /// needed to reclaim strings that a held [`CompactDecision`] or a cloned
    /// field pinned at the time.
    pub fn sweep_interner(&mut self) {
        let mut used: HashSet<*const u8> = HashSet::new();
        for (path, node) in &self.nodes {
            used.extend(path.iter().map(|segment| segment.as_ptr()));
            for entry in node.iter() {
                used.insert(entry.option.as_ptr());
                used.insert(entry.dimension.as_ptr());
            }
        }
        self.interner
            .set
            .retain(|segment| used.contains(&segment.as_ptr()));
        self.interner.pending.clear();
        self.interner.retry_at = 0;
    }

    /// `(interned strings, interned strings no cell references)`; diagnostic,
    /// O(cells).
    #[doc(hidden)]
    pub fn interner_stats(&self) -> (usize, usize) {
        let mut used: HashSet<*const u8> = HashSet::new();
        for (path, node) in &self.nodes {
            used.extend(path.iter().map(|segment| segment.as_ptr()));
            for entry in node.iter() {
                used.insert(entry.option.as_ptr());
                used.insert(entry.dimension.as_ptr());
            }
        }
        let unused = self
            .interner
            .set
            .iter()
            .filter(|segment| !used.contains(&segment.as_ptr()))
            .count();
        (self.interner.set.len(), unused)
    }

    /// Number of materialized internal parameter nodes, including zero-state
    /// prefixes required by cached message passing.
    pub fn stored_cell_count(&self) -> usize {
        self.nodes.values().map(Node::len).sum()
    }

    /// Exact compressed Gaussian message this addressed subtree sends upward.
    pub fn message_to_parent(
        &self,
        input: &Address,
        option: &str,
        dimension: &str,
    ) -> Result<Natural, FieldError> {
        let path = self.path(input)?;
        if path.is_empty() {
            return Err(FieldError::AddressTooShallow);
        }
        Ok(self
            .cell(&path, option, dimension)
            .map(|cell| cell.message_to_parent)
            .unwrap_or_default())
    }

    /// Byte-identical to serialising [`AddressedField::cells`], but streams the
    /// cells instead of materialising an address map for every one.
    pub fn to_json(&self) -> String {
        struct AddressRef<'a> {
            layers: &'a [String],
            path: &'a [Seg],
        }
        impl Serialize for AddressRef<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                // `Address` is a BTreeMap: keys come out sorted by layer name.
                let mut pairs: Vec<(&str, &str)> = self
                    .layers
                    .iter()
                    .zip(self.path)
                    .map(|(layer, value)| (layer.as_str(), &**value))
                    .collect();
                pairs.sort_unstable_by(|left, right| left.0.cmp(right.0));
                serializer.collect_map(pairs)
            }
        }
        #[derive(Serialize)]
        struct CellRef<'a> {
            address: AddressRef<'a>,
            option: &'a str,
            dimension: &'a str,
            #[serde(skip_serializing_if = "Option::is_none")]
            prior: Option<f64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            weight: Option<f64>,
            #[serde(skip_serializing_if = "Option::is_none")]
            gate: Option<bool>,
            #[serde(skip_serializing_if = "is_empty_evidence")]
            evidence: Evidence,
        }
        struct CellsRef<'a>(&'a AddressedField);
        impl Serialize for CellsRef<'_> {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let field = self.0;
                serializer.collect_seq(field.nodes.iter().flat_map(|(path, node)| {
                    node.iter()
                        .filter(|entry| is_explicit(entry.cell))
                        .map(move |entry| CellRef {
                            address: AddressRef {
                                layers: &field.layers,
                                path,
                            },
                            option: entry.option,
                            dimension: entry.dimension,
                            prior: entry.cell.prior,
                            weight: entry.cell.weight,
                            gate: entry.cell.gate,
                            evidence: entry.cell.evidence,
                        })
                }))
            }
        }
        #[derive(Serialize)]
        struct Snapshot<'a> {
            layers: &'a [String],
            default_root_process_variance: f64,
            default_process_variance: &'a [f64],
            dimension_root_process_variance: &'a BTreeMap<String, f64>,
            dimension_process_variance: &'a BTreeMap<String, Vec<f64>>,
            process_variance_frozen: bool,
            cells: CellsRef<'a>,
        }
        serde_json::to_string(&Snapshot {
            layers: &self.layers,
            default_root_process_variance: self.default_root_process_variance,
            default_process_variance: &self.default_process_variance,
            dimension_root_process_variance: &self.dimension_root_process_variance,
            dimension_process_variance: &self.dimension_process_variance,
            process_variance_frozen: self.process_variance_frozen,
            cells: CellsRef(self),
        })
        .expect("field snapshots contain only serializable state")
    }

    pub fn from_json(snapshot: &str) -> Option<Self> {
        /// An address read as ordered pairs (no per-cell map); a repeated key
        /// keeps its last value, as the map form would.
        struct PairAddress(Vec<(String, String)>);
        impl<'de> Deserialize<'de> for PairAddress {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                struct Visitor;
                impl<'de> serde::de::Visitor<'de> for Visitor {
                    type Value = PairAddress;
                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str("an address map")
                    }
                    fn visit_map<A: serde::de::MapAccess<'de>>(
                        self,
                        mut map: A,
                    ) -> Result<PairAddress, A::Error> {
                        let mut pairs = Vec::with_capacity(map.size_hint().unwrap_or(0).min(16));
                        while let Some(pair) = map.next_entry::<String, String>()? {
                            pairs.push(pair);
                        }
                        Ok(PairAddress(pairs))
                    }
                }
                deserializer.deserialize_map(Visitor)
            }
        }
        #[derive(Deserialize)]
        struct LeanCell {
            address: PairAddress,
            option: String,
            dimension: String,
            #[serde(default)]
            prior: Option<f64>,
            #[serde(default)]
            weight: Option<f64>,
            #[serde(default)]
            gate: Option<bool>,
            #[serde(default)]
            evidence: Evidence,
        }
        #[derive(Deserialize)]
        struct Snapshot {
            layers: Vec<String>,
            #[serde(default = "default_root_process_variance")]
            default_root_process_variance: f64,
            default_process_variance: Vec<f64>,
            #[serde(default)]
            dimension_root_process_variance: BTreeMap<String, f64>,
            #[serde(default)]
            dimension_process_variance: BTreeMap<String, Vec<f64>>,
            #[serde(default)]
            process_variance_frozen: bool,
            cells: Vec<LeanCell>,
        }
        let snapshot: Snapshot = serde_json::from_str(snapshot).ok()?;
        let unique_layers: BTreeSet<_> = snapshot.layers.iter().collect();
        if snapshot.layers.iter().any(|layer| layer.is_empty())
            || unique_layers.len() != snapshot.layers.len()
            || !snapshot.default_root_process_variance.is_finite()
            || snapshot.default_root_process_variance <= 0.0
            || snapshot
                .dimension_root_process_variance
                .values()
                .any(|value| !value.is_finite() || *value <= 0.0)
            || snapshot.default_process_variance.len() != snapshot.layers.len()
            || snapshot
                .default_process_variance
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
            || snapshot.dimension_process_variance.values().any(|values| {
                values.len() != snapshot.layers.len()
                    || values
                        .iter()
                        .any(|value| !value.is_finite() || *value <= 0.0)
            })
        {
            return None;
        }
        let mut field = Self::new(snapshot.layers);
        field.default_root_process_variance = snapshot.default_root_process_variance;
        field.default_process_variance = snapshot.default_process_variance;
        field.dimension_root_process_variance = snapshot.dimension_root_process_variance;
        field.dimension_process_variance = snapshot.dimension_process_variance;
        field.process_variance_frozen = snapshot.process_variance_frozen;
        for cell in snapshot.cells {
            let pairs = &cell.address.0;
            let path = field
                .path_with(pairs.iter().map(|(key, _)| key.as_str()), |layer| {
                    pairs
                        .iter()
                        .rev()
                        .find(|(key, _)| key == layer)
                        .map(|(_, value)| value.as_str())
                })
                .ok()?;
            if cell.prior.is_some_and(|value| !value.is_finite())
                || cell.weight.is_some_and(|value| !value.is_finite())
                || !cell.evidence.precision.is_finite()
                || cell.evidence.precision < 0.0
                || !cell.evidence.information.is_finite()
                || (cell.evidence.precision == 0.0 && cell.evidence.information != 0.0)
                || cell.evidence.observations > MAX_SAFE_OBSERVATIONS
            {
                return None;
            }
            if field
                .cell(&path, &cell.option, &cell.dimension)
                .is_some_and(|existing| existing.indexed)
            {
                return None;
            }
            field.ensure_path(&path, &cell.option, &cell.dimension);
            field.index_coordinate(&path, &cell.option, &cell.dimension);
            let target = field.cell_mut(&path, &cell.option, &cell.dimension)?;
            target.prior = cell.prior;
            target.weight = cell.weight;
            target.gate = cell.gate;
            target.evidence = cell.evidence;
        }
        field.rebuild_messages();
        Some(field)
    }
}

/// A structurally attenuated write capability. Feedback may update derived
/// ancestor messages, but the supplied evidence remains attached at or below
/// the writer's authority floor.
pub struct FieldWriter<'a> {
    field: &'a mut AddressedField,
    floor: Option<usize>,
}

impl FieldWriter<'_> {
    fn checked_path(&self, input: &Address) -> Result<Vec<Seg>, FieldError> {
        let path = self.field.path(input)?;
        if let Some(floor) = self.floor {
            if path.is_empty() || path.len() - 1 < floor {
                return Err(FieldError::WriteUp);
            }
        }
        Ok(path)
    }

    pub fn set_prior(
        &mut self,
        input: &Address,
        option: &str,
        dimension: &str,
        value: f64,
    ) -> Result<(), FieldError> {
        let path = self.checked_path(input)?;
        self.field.set_prior(&path, option, dimension, value)
    }

    pub fn set_weight(
        &mut self,
        input: &Address,
        dimension: &str,
        value: f64,
    ) -> Result<(), FieldError> {
        let path = self.checked_path(input)?;
        self.field.set_weight(&path, SHARED, dimension, value)
    }

    pub fn set_option_weight(
        &mut self,
        input: &Address,
        option: &str,
        dimension: &str,
        value: f64,
    ) -> Result<(), FieldError> {
        let path = self.checked_path(input)?;
        self.field.set_weight(&path, option, dimension, value)
    }

    pub fn set_gate(
        &mut self,
        input: &Address,
        option: &str,
        dimension: &str,
        viable: bool,
    ) -> Result<(), FieldError> {
        let path = self.checked_path(input)?;
        self.field.set_gate(&path, option, dimension, viable)
    }

    pub fn observe(
        &mut self,
        input: &Address,
        option: &str,
        dimension: &str,
        value: f64,
        variance: f64,
    ) -> Result<FeedbackTrace, FieldError> {
        let path = self.checked_path(input)?;
        let before = self
            .field
            .posterior_path(&path, option, dimension, &mut ResolveWork::default())
            .last()
            .map(|trace| (trace.posterior_mean, trace.posterior_variance));
        let evidence = Evidence::from_observation(value, variance)?;
        let updated_nodes = self
            .field
            .merge_evidence(&path, option, dimension, evidence)?;
        let after = self
            .field
            .posterior_path(&path, option, dimension, &mut ResolveWork::default())
            .last()
            .map(|trace| (trace.posterior_mean, trace.posterior_variance))
            .expect("observed path has a posterior");
        Ok(FeedbackTrace {
            address: self.field.address_for_path(&path),
            option: option.to_owned(),
            dimension: dimension.to_owned(),
            observed: value,
            observation_variance: variance,
            updated_nodes,
            posterior_before: before,
            posterior_after: after,
        })
    }

    pub fn merge_evidence(
        &mut self,
        input: &Address,
        option: &str,
        dimension: &str,
        evidence: Evidence,
    ) -> Result<usize, FieldError> {
        let path = self.checked_path(input)?;
        self.field
            .merge_evidence(&path, option, dimension, evidence)
    }

    /// Reduce the effective precision of evidence at one exact address. The
    /// product supplies the clock-derived factor; Sporewright remains clock-free.
    pub fn discount_evidence(
        &mut self,
        input: &Address,
        option: &str,
        dimension: &str,
        factor: f64,
    ) -> Result<DiscountTrace, FieldError> {
        let path = self.checked_path(input)?;
        self.field
            .discount_evidence(&path, option, dimension, factor)
    }

    /// Compact a retired subtree into its parent's sufficient statistics. The
    /// writer must have authority over the parent because this is an explicit
    /// integrity upgrade, not ordinary participant feedback.
    pub fn compact_subtree(
        &mut self,
        input: &Address,
        option: &str,
        dimension: &str,
    ) -> Result<CompactionTrace, FieldError> {
        let path = self.field.path(input)?;
        if path.is_empty() {
            return Err(FieldError::RootCompaction);
        }
        if let Some(floor) = self.floor {
            if path.len() < 2 || path.len() - 2 < floor {
                return Err(FieldError::WriteUp);
            }
        }
        let result = self.field.compact_subtree(&path, option, dimension);
        drop(path);
        let (trace, released) = result?;
        self.field.interner.release(released);
        Ok(trace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_schemas_and_snapshots_reject_ambiguous_state() {
        assert_eq!(
            AddressedField::try_new(["root", "root"]).unwrap_err(),
            FieldError::InvalidSchema
        );
        assert!(AddressedField::from_json(
            r#"{"layers":["root"],"default_process_variance":[1.0],"cells":[{"address":{"root":"x"},"option":"o","dimension":"q","evidence":{"precision":0.0,"information":1.0,"observations":1}}]}"#
        )
        .is_none());
    }

    #[test]
    fn implicit_root_is_a_complete_field_and_layer_writers_cannot_write_up() {
        let mut field = AddressedField::new(Vec::<String>::new());
        field
            .root_writer()
            .set_prior(&Address::new(), "local", "cost", 2.0)
            .unwrap();
        let decision = field
            .decide(&Address::new(), DecisionPolicy::default())
            .unwrap();
        assert_eq!(decision.alternatives[0].option, "local");
        assert_eq!(
            decision.alternatives[0].dimensions[0].contributions[0].address,
            Address::new()
        );

        let mut layered = AddressedField::new(["workspace"]);
        assert_eq!(
            layered
                .writer("workspace")
                .unwrap()
                .set_prior(&Address::new(), "local", "cost", 0.0),
            Err(FieldError::WriteUp)
        );
    }

    #[test]
    fn path_residuals_add_instead_of_overriding() {
        let mut field = AddressedField::new(["b", "c"]);
        let root = Address::new();
        let b = address([("b", "B1")]);
        let c = address([("b", "B1"), ("c", "C11")]);
        let mut writer = field.root_writer();
        writer.set_prior(&root, "route", "q1", 1.0).unwrap();
        writer.set_prior(&b, "route", "q1", 2.0).unwrap();
        writer.set_prior(&c, "route", "q1", 3.0).unwrap();

        let decision = field.decide(&c, DecisionPolicy::default()).unwrap();
        let q1 = &decision.alternatives[0].dimensions[0];
        assert!((q1.mean - 6.0).abs() < 1e-12);
        assert_eq!(
            q1.contributions
                .iter()
                .map(|term| term.declared_prior)
                .collect::<Vec<_>>(),
            vec![1.0, 2.0, 3.0]
        );
    }

    #[test]
    fn feedback_updates_one_path_and_shared_ancestors() {
        let mut field = AddressedField::new(["source", "environment"]);
        field.set_default_root_process_variance(1.0).unwrap();
        for layer in ["source", "environment"] {
            field.set_default_process_variance(layer, 1.0).unwrap();
        }
        let root = Address::new();
        let a = address([("source", "a"), ("environment", "browser")]);
        let b = address([("source", "b"), ("environment", "browser")]);
        field
            .root_writer()
            .set_prior(&root, "browser", "failure", 0.0)
            .unwrap();
        field
            .writer("environment")
            .unwrap()
            .observe(&a, "browser", "failure", 1.0, 0.1)
            .unwrap();

        let a_mean = field
            .decide(&a, DecisionPolicy::default())
            .unwrap()
            .alternatives[0]
            .dimensions[0]
            .mean;
        let b_mean = field
            .decide(&b, DecisionPolicy::default())
            .unwrap()
            .alternatives[0]
            .dimensions[0]
            .mean;
        assert!(
            a_mean > b_mean,
            "the observed branch must specialize its sibling"
        );
        assert!(
            b_mean > 0.0,
            "the sibling must inherit bottom-up root learning"
        );
    }

    #[test]
    fn unrelated_population_does_not_change_resolution_work() {
        let mut field = AddressedField::new(["workspace", "task"]);
        let root = Address::new();
        field
            .root_writer()
            .set_prior(&root, "fast", "cost", 0.0)
            .unwrap();
        let target = address([("workspace", "target"), ("task", "one")]);
        let baseline = field
            .decide(&target, DecisionPolicy::default())
            .unwrap()
            .work;

        for index in 0..10_000 {
            let other = address([("workspace", &format!("w{index}")), ("task", "one")]);
            field
                .writer("task")
                .unwrap()
                .set_prior(&other, "slow", "cost", 1.0)
                .unwrap();
        }
        let populated = field
            .decide(&target, DecisionPolicy::default())
            .unwrap()
            .work;
        assert_eq!(baseline, populated);
    }

    #[test]
    fn decide_among_bounds_candidates_and_work_to_the_host_allow_list() {
        let mut field = AddressedField::new(["workspace", "task"]);
        let root = Address::new();
        let target = address([("workspace", "target"), ("task", "one")]);
        field
            .root_writer()
            .set_prior(&root, "allowed", "cost", 0.0)
            .unwrap();
        for index in 0..1_000 {
            field
                .root_writer()
                .set_prior(
                    &root,
                    &format!("historical-{index}"),
                    "cost",
                    index as f64 + 1.0,
                )
                .unwrap();
        }

        let decision = field
            .decide_among(&target, ["allowed", "absent"], DecisionPolicy::default())
            .unwrap();
        assert_eq!(
            decision
                .alternatives
                .iter()
                .map(|candidate| candidate.option.as_str())
                .collect::<Vec<_>>(),
            vec!["allowed"]
        );
        assert_eq!(decision.work.ranked_options, 1);
        assert!(decision.work.stored_cells_visited < 20);
    }

    #[test]
    fn hard_veto_cannot_be_cancelled_by_curiosity() {
        let mut field = AddressedField::new(["environment"]);
        let root = Address::new();
        let local = address([("environment", "browser")]);
        let mut writer = field.root_writer();
        writer.set_prior(&root, "browser", "cost", 0.0).unwrap();
        writer.set_prior(&root, "container", "cost", 1.0).unwrap();
        writer
            .set_gate(&local, "browser", "reachable", false)
            .unwrap();
        let resolved = field
            .resolve(
                &local,
                DecisionPolicy {
                    temperature: 1_000.0,
                },
            )
            .unwrap();
        assert_eq!(resolved, vec!["container"]);
    }

    #[test]
    fn snapshot_rebuilds_derived_messages() {
        let mut field = AddressedField::new(["leaf"]);
        let root = Address::new();
        let leaf = address([("leaf", "a")]);
        field
            .root_writer()
            .set_prior(&root, "route", "cost", 0.0)
            .unwrap();
        field
            .writer("leaf")
            .unwrap()
            .observe(&leaf, "route", "cost", 2.0, 0.5)
            .unwrap();
        let rebuilt = AddressedField::from_json(&field.to_json()).unwrap();
        assert_eq!(field, rebuilt);
        assert_eq!(field.to_json(), rebuilt.to_json());
    }

    #[test]
    fn retired_subtree_compacts_exactly_for_ancestors_and_siblings() {
        let mut field = AddressedField::new(["source", "task", "environment"]);
        let root = Address::new();
        let retired = address([("source", "portal"), ("task", "old")]);
        let observed = address([
            ("source", "portal"),
            ("task", "old"),
            ("environment", "browser"),
        ]);
        let sibling = address([
            ("source", "portal"),
            ("task", "new"),
            ("environment", "browser"),
        ]);
        {
            let mut writer = field.root_writer();
            writer.set_prior(&root, "browser", "failure", 0.0).unwrap();
            writer
                .observe(&observed, "browser", "failure", 8.0, 0.2)
                .unwrap();
        }
        let before = field
            .decide(&sibling, DecisionPolicy::default())
            .unwrap()
            .alternatives[0]
            .dimensions[0]
            .clone();
        let cells_before = field.stored_cell_count();

        let trace = field
            .root_writer()
            .compact_subtree(&retired, "browser", "failure")
            .unwrap();
        let after = field
            .decide(&sibling, DecisionPolicy::default())
            .unwrap()
            .alternatives[0]
            .dimensions[0]
            .clone();

        assert!((before.mean - after.mean).abs() < 1e-12);
        assert!((before.variance - after.variance).abs() < 1e-12);
        assert_eq!(trace.observations, 1);
        assert_eq!(trace.removed_cells, 2);
        assert!(field.stored_cell_count() < cells_before);
        assert_eq!(
            field.set_default_process_variance("task", 2.0),
            Err(FieldError::FrozenProcessVariance)
        );
        let mut rebuilt = AddressedField::from_json(&field.to_json()).unwrap();
        assert_eq!(
            rebuilt.set_default_process_variance("task", 2.0),
            Err(FieldError::FrozenProcessVariance)
        );
        let rebuilt_dimension = rebuilt
            .decide(&sibling, DecisionPolicy::default())
            .unwrap()
            .alternatives[0]
            .dimensions[0]
            .clone();
        assert!((after.mean - rebuilt_dimension.mean).abs() < 1e-12);
        assert!((after.variance - rebuilt_dimension.variance).abs() < 1e-12);
    }

    #[test]
    fn discount_reopens_uncertainty_without_a_clock_in_the_core() {
        let mut field = AddressedField::new(["leaf"]);
        let root = Address::new();
        let leaf = address([("leaf", "changing")]);
        {
            let mut writer = field.root_writer();
            writer.set_prior(&root, "route", "cost", 0.0).unwrap();
            writer.observe(&leaf, "route", "cost", 4.0, 0.01).unwrap();
        }
        let before = field
            .decide(&leaf, DecisionPolicy::default())
            .unwrap()
            .alternatives[0]
            .dimensions[0]
            .clone();
        let trace = field
            .root_writer()
            .discount_evidence(&leaf, "route", "cost", 0.0)
            .unwrap();
        let after = field
            .decide(&leaf, DecisionPolicy::default())
            .unwrap()
            .alternatives[0]
            .dimensions[0]
            .clone();
        assert!(after.variance > before.variance);
        assert!(after.mean.abs() < before.mean.abs());
        assert_eq!(trace.precision_after, 0.0);
        assert_eq!(
            field
                .root_writer()
                .discount_evidence(&leaf, "route", "cost", 1.1),
            Err(FieldError::InvalidDiscount)
        );
    }

    fn dense_inverse(mut matrix: Vec<Vec<f64>>) -> Vec<Vec<f64>> {
        let size = matrix.len();
        let mut inverse = vec![vec![0.0; size]; size];
        for (index, row) in inverse.iter_mut().enumerate() {
            row[index] = 1.0;
        }
        for column in 0..size {
            let pivot = (column..size)
                .max_by(|left, right| {
                    matrix[*left][column]
                        .abs()
                        .partial_cmp(&matrix[*right][column].abs())
                        .unwrap()
                })
                .unwrap();
            matrix.swap(column, pivot);
            inverse.swap(column, pivot);
            let scale = matrix[column][column];
            for entry in &mut matrix[column] {
                *entry /= scale;
            }
            for entry in &mut inverse[column] {
                *entry /= scale;
            }
            for row in 0..size {
                if row == column {
                    continue;
                }
                let factor = matrix[row][column];
                for inner in 0..size {
                    matrix[row][inner] -= factor * matrix[column][inner];
                    inverse[row][inner] -= factor * inverse[column][inner];
                }
            }
        }
        inverse
    }

    #[test]
    fn sparse_messages_match_a_dense_branched_gaussian_posterior() {
        // Nodes: A=0, B1=1, B2=2, C11=3, C21=4.
        let parents = [None, Some(0), Some(0), Some(1), Some(2)];
        let residuals: [f64; 5] = [1.0, 2.0, 2.0, 3.0, 3.0];
        let variances: [f64; 5] = [0.7, 1.1, 1.1, 0.5, 0.5];
        let observations: [(usize, f64, f64); 3] = [(1, 5.0, 1.0), (3, 10.0, 0.2), (4, -1.0, 0.4)];
        let size = parents.len();
        let mut precision = vec![vec![0.0; size]; size];
        let mut information = vec![0.0; size];
        for index in 0..size {
            let inverse_variance = variances[index].recip();
            if let Some(parent) = parents[index] {
                precision[index][index] += inverse_variance;
                precision[parent][parent] += inverse_variance;
                precision[index][parent] -= inverse_variance;
                precision[parent][index] -= inverse_variance;
                information[index] += residuals[index] * inverse_variance;
                information[parent] -= residuals[index] * inverse_variance;
            } else {
                precision[index][index] += inverse_variance;
                information[index] += residuals[index] * inverse_variance;
            }
        }
        for (node, observed, variance) in observations {
            let observation_precision = 1.0 / variance;
            precision[node][node] += observation_precision;
            information[node] += observed * observation_precision;
        }
        let covariance = dense_inverse(precision);
        let dense_mean: Vec<f64> = covariance
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&information)
                    .map(|(value, info)| value * info)
                    .sum()
            })
            .collect();

        let mut field = AddressedField::new(["b", "c"]);
        field
            .set_dimension_root_process_variance("q", variances[0])
            .unwrap();
        field
            .set_dimension_process_variance("q", "b", variances[1])
            .unwrap();
        field
            .set_dimension_process_variance("q", "c", variances[3])
            .unwrap();
        let root = Address::new();
        let b1 = address([("b", "B1")]);
        let b2 = address([("b", "B2")]);
        let c11 = address([("b", "B1"), ("c", "C11")]);
        let c21 = address([("b", "B2"), ("c", "C21")]);
        {
            let mut writer = field.root_writer();
            writer.set_prior(&root, "route", "q", residuals[0]).unwrap();
            writer.set_prior(&b1, "route", "q", residuals[1]).unwrap();
            writer.set_prior(&b2, "route", "q", residuals[2]).unwrap();
            writer.set_prior(&c11, "route", "q", residuals[3]).unwrap();
            writer.set_prior(&c21, "route", "q", residuals[4]).unwrap();
            writer.observe(&b1, "route", "q", 5.0, 1.0).unwrap();
            writer.observe(&c11, "route", "q", 10.0, 0.2).unwrap();
            writer.observe(&c21, "route", "q", -1.0, 0.4).unwrap();
        }
        for (query, node) in [(&c11, 3usize), (&c21, 4usize)] {
            let decision = field.decide(query, DecisionPolicy::default()).unwrap();
            let posterior = &decision.alternatives[0].dimensions[0];
            assert!(
                (posterior.mean - dense_mean[node]).abs() < 1e-10,
                "node {node}: sparse mean {} != dense mean {}",
                posterior.mean,
                dense_mean[node]
            );
            assert!(
                (posterior.variance - covariance[node][node]).abs() < 1e-10,
                "node {node}: sparse variance {} != dense variance {}",
                posterior.variance,
                covariance[node][node]
            );
        }
    }
}
