//! Seed, cancel flag and progress callback, shared by every long function.

use crate::error::{Error, Result};
use std::fmt;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// What every long function takes: the seed, an optional cancel flag and an optional progress callback.
///
/// The same input, parameters and seed give the same output bytes at any thread count on one machine.
/// The cancel flag is read between blocks, cells and rounds; the function then returns
/// [`Error::Cancelled`]. Progress is reported from the same points, at most once per block, and `done`
/// never decreases within a stage.
#[derive(Default, Clone, Copy)]
pub struct Control<'a> {
    /// Seed for every random choice.
    pub seed: u64,
    /// Set this flag from any thread to stop the running function.
    pub cancel: Option<&'a AtomicBool>,
    /// Called with the stage and how much of it is done.
    pub progress: Option<&'a (dyn Fn(Progress) + Sync)>,
}

impl fmt::Debug for Control<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Control")
            .field("seed", &self.seed)
            .field("cancel", &self.cancel.map(|c| c.load(Ordering::Relaxed)))
            .field("progress", &self.progress.is_some())
            .finish()
    }
}

/// One progress report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    /// The stage running.
    pub stage: Stage,
    /// Units done so far in this stage.
    pub done: u64,
    /// Units in this stage.
    pub total: u64,
}

/// The stages that report progress.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Input guards.
    Guard,
    /// Dimension reduction.
    Reduce,
    /// K-means.
    KMeans,
    /// Partitioning rows into cells for the kNN graph.
    Partition,
    /// Neighbour search.
    Neighbors,
    /// The fuzzy graph of the layout.
    FuzzyGraph,
    /// The layout's start position.
    LayoutInit,
    /// Layout optimisation.
    Layout,
    /// HDBSCAN spanning tree.
    SpanningTree,
    /// HDBSCAN condensed tree.
    Condense,
    /// Placing new rows.
    Place,
    /// Refinement of an approximate kNN graph through neighbours of neighbours.
    Refine,
    /// Choosing representative rows.
    Describe,
    /// Searching again the neighbour lists that lost an entry when near duplicates were collapsed.
    Repair,
    /// Compressing the rows into the codes the neighbour search compares (1-bit or int8, S20).
    Encode,
}

impl Stage {
    /// A fixed number per stage, used to derive random streams.
    pub(crate) fn id(self) -> u64 {
        match self {
            Stage::Guard => 1,
            Stage::Reduce => 2,
            Stage::KMeans => 3,
            Stage::Partition => 4,
            Stage::Neighbors => 5,
            Stage::FuzzyGraph => 6,
            Stage::LayoutInit => 7,
            Stage::Layout => 8,
            Stage::SpanningTree => 9,
            Stage::Condense => 10,
            Stage::Place => 11,
            Stage::Refine => 12,
            Stage::Describe => 13,
            Stage::Repair => 14,
            Stage::Encode => 15,
        }
    }
}

impl Control<'_> {
    /// Returns [`Error::Cancelled`] if the flag is set.
    pub(crate) fn check(&self) -> Result<()> {
        match self.cancel {
            Some(flag) if flag.load(Ordering::Relaxed) => Err(Error::Cancelled),
            _ => Ok(()),
        }
    }

    /// Starts progress reporting for one stage of `total` units.
    pub(crate) fn tracker(&self, stage: Stage, total: u64) -> Tracker<'_> {
        let t = Tracker { control: *self, stage, total, done: Mutex::new(0) };
        t.emit(0);
        t
    }
}

/// Counts units done for one stage and reports them in order, from any thread.
pub(crate) struct Tracker<'a> {
    control: Control<'a>,
    stage: Stage,
    total: u64,
    done: Mutex<u64>,
}

impl Tracker<'_> {
    fn emit(&self, done: u64) {
        if let Some(f) = self.control.progress {
            f(Progress { stage: self.stage, done, total: self.total });
        }
    }

    /// Adds `units` done, reports, then checks the cancel flag.
    pub(crate) fn step(&self, units: u64) -> Result<()> {
        if self.control.progress.is_some() {
            // The lock keeps reports in order, so `done` never decreases.
            let mut done = match self.done.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            *done = (*done + units).min(self.total);
            self.emit(*done);
        }
        self.control.check()
    }

    /// Reports the stage as complete.
    pub(crate) fn finish(&self) {
        if self.control.progress.is_some() {
            let mut done = match self.done.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if *done < self.total {
                *done = self.total;
                self.emit(*done);
            }
        }
    }
}
