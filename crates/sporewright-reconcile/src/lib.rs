// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
//! sporewright-reconcile: a lean, domain-neutral declarative reconciler.
//!
//! The pure scheduling mathematics live in `sporewright::planner` and
//! `sporewright::idle`; this crate adds the effectful machinery around them
//! (manifest, store, runner, index, lineage, pressure reader), each behind a
//! trait where a product or a test may substitute it. It knows no product:
//! what an item is worth, which sources exist and which outputs exist stay in
//! the product's manifests and adapters.

pub mod engine;
pub mod index;
pub mod lineage;
pub mod manifest;
#[cfg(all(feature = "psi", target_os = "linux"))]
pub mod pressure;
pub mod runner;
pub mod store;
pub mod util;
