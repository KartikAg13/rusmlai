//! The in-memory chart cache.

use std::{
    path::PathBuf,
    sync::{Arc, RwLock},
};

use indexmap::IndexMap;

use crate::plot::{result::PlotResult, spec::PlotSpec};

/// The numbers behind each chart drawn so far. Clones share one map, so `select` sees the
/// charts its parent drew.
#[derive(Default, Debug, Clone)]
pub struct PlotCache {
    /// One result per chart spec, in the order they were drawn.
    pub entries: Arc<RwLock<IndexMap<PlotSpec, PlotResult>>>,
    /// The `.plots.jsonl` file a miss is appended to. Only `read_csv` sets it: a dataset made
    /// in memory must never write its charts into a CSV's cache.
    pub file: Option<PathBuf>,
    /// The CSV's size and mtime when it was read: a miss is appended only while `file` still
    /// starts with them, so a dataset read before the CSV changed never writes into the cache
    /// of the new one.
    pub(crate) fingerprint: (u64, u64),
}
