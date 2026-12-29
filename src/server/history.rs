//! The dashboard's kept history (#1198): the last ten minutes of snapshots, so a page that
//! reloads pulls its charts back from the server instead of drawing an empty dashboard until the
//! engine's counters move again.
//!
//! What is kept is plain [`Snapshot`]s, not finished chart rows: the snapshot's counters are
//! cumulative, so the client rebuilds the backfilled seconds with the same per-second estimator
//! the live stream feeds. One copy of the arithmetic, one number per second, whether a row was
//! watched as it ran or read back after a reload.
//!
//! The ring is only written while someone reads the stats routes (every snapshot a route takes
//! passes through [`History::record`]), and only every [`EVERY_SECS`] of server time, so it
//! costs one snapshot clone twice a second and a few megabytes: 1200 entries of the ~10 KiB
//! `GET /v1/stats` body.

use std::collections::VecDeque;
use std::sync::Mutex;

use serde::Serialize;

use crate::dashboard::snapshot::{Snapshot, VERSION};

/// How far back the ring reaches: the dashboard's widest chart window, ten minutes.
pub const KEEP_SECS: f64 = 600.0;
/// Snapshots closer together than this are not kept. The stream ticks faster than that (100-5000
/// ms, 500 ms for the web dashboard), and the charts draw one point per finished second, so
/// keeping every tick would only multiply the bytes behind the same rows.
pub const EVERY_SECS: f64 = 0.5;
/// The ring's entry cap, whatever the tick spacing: [`KEEP_SECS`] at [`EVERY_SECS`] apart, plus
/// the entry in flight. A defensive bound on the bytes, not a second window.
pub const MAX_ENTRIES: usize = (KEEP_SECS / EVERY_SECS) as usize + 2;

/// The body of `GET /v1/stats/history`: the kept snapshots, oldest first, with the span they
/// cover so a client can tell an empty ring from a server that has only just started.
#[derive(Debug, Clone, Serialize)]
pub struct HistoryBody {
    /// The [`Snapshot`] schema version the entries carry.
    pub version: u32,
    /// Seconds of server time the entries span; 0 with fewer than two of them.
    pub seconds: f64,
    pub count: usize,
    pub snapshots: Vec<Snapshot>,
}

/// The ring itself.
#[derive(Default)]
pub struct History {
    inner: Mutex<VecDeque<Snapshot>>,
}

impl History {
    /// Keeps `snap` when the last kept snapshot is at least [`EVERY_SECS`] of server time older,
    /// then drops what has fallen out of the window.
    ///
    /// A snapshot older than the newest kept one is a race, not a restart, and is dropped. Every
    /// stats route samples inside a blocking task and records once it is awaited, so two readers
    /// can land in the opposite order to the one they sampled in. `uptime_s` cannot go back
    /// inside one process -- `Stats` owns the ring and stamps both from the same `Instant`, so a
    /// restarted server is a fresh, empty ring -- which leaves this race as the only way a
    /// backwards stamp happens. Clearing here would empty a live server's charts over one
    /// half-second slot.
    pub fn record(&self, snap: &Snapshot) {
        let mut ring = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if ring
            .back()
            .is_some_and(|last| snap.uptime_s < last.uptime_s)
        {
            return; // the tail of an out-of-order pair: this capture has nothing new to add
        }
        if ring
            .back()
            .is_some_and(|last| snap.uptime_s - last.uptime_s < EVERY_SECS)
        {
            return;
        }
        ring.push_back(snap.clone());
        while ring.len() > 1 {
            let (first, last) = (
                ring.front().unwrap().uptime_s,
                ring.back().unwrap().uptime_s,
            );
            if ring.len() > MAX_ENTRIES || last - first > KEEP_SECS + EVERY_SECS {
                ring.pop_front();
            } else {
                break;
            }
        }
    }

    /// The kept snapshots, oldest first, and the seconds of server time they span.
    pub fn body(&self) -> HistoryBody {
        let ring = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let seconds = match (ring.front(), ring.back()) {
            (Some(first), Some(last)) => last.uptime_s - first.uptime_s,
            _ => 0.0,
        };
        HistoryBody {
            version: VERSION,
            seconds,
            count: ring.len(),
            snapshots: ring.iter().cloned().collect(),
        }
    }

    /// Entries kept now.
    pub fn len(&self) -> usize {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Nothing kept yet: no one has read the stats routes since the server started.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests;
