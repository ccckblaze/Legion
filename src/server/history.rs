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
    /// then drops what has fallen out of the window. A restart (uptime going back) empties the
    /// ring first: the counters start over, so old snapshots cannot be replayed against new ones.
    pub fn record(&self, snap: &Snapshot) {
        let mut ring = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if ring
            .back()
            .is_some_and(|last| snap.uptime_s < last.uptime_s)
        {
            ring.clear();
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
mod tests {
    use super::*;

    /// A snapshot `s` seconds into a server's life.
    fn snap(s: f64) -> Snapshot {
        Snapshot {
            uptime_s: s,
            time_ms: 1_700_000_000_000 + (s * 1e3) as u64,
            ..Default::default()
        }
    }

    #[test]
    fn ticks_closer_than_the_spacing_are_not_kept() {
        let h = History::default();
        for i in 0..8 {
            h.record(&snap(i as f64 * 0.1)); // a 100 ms stream
        }
        assert_eq!(h.len(), 2, "0.0 and 0.5 kept, the rest too close");
        let body = h.body();
        assert_eq!(body.count, 2);
        assert!((body.seconds - 0.5).abs() < 1e-9);
    }

    #[test]
    fn the_ring_holds_the_window_and_drops_what_falls_out() {
        let h = History::default();
        for i in 0..1400 {
            h.record(&snap(i as f64)); // one per second, far past the window
        }
        let body = h.body();
        assert!(body.count <= MAX_ENTRIES);
        assert!(body.seconds <= KEEP_SECS + EVERY_SECS + 1e-6);
        let newest = body.snapshots.last().unwrap().uptime_s;
        assert!(body
            .snapshots
            .iter()
            .all(|s| newest - s.uptime_s <= KEEP_SECS + EVERY_SECS + 1e-6));
    }

    #[test]
    fn a_restart_empties_the_ring() {
        let h = History::default();
        h.record(&snap(500.0));
        h.record(&snap(501.0));
        h.record(&snap(0.0)); // the server started again: the counters start over
        assert_eq!(h.len(), 1);
        assert_eq!(h.body().snapshots[0].uptime_s, 0.0);
    }

    #[test]
    fn an_empty_ring_is_reported_as_an_empty_body() {
        let h = History::default();
        assert!(h.is_empty());
        let body = h.body();
        assert_eq!((body.count, body.seconds), (0, 0.0));
        assert_eq!(body.version, VERSION);
        assert!(body.snapshots.is_empty());
    }
}
