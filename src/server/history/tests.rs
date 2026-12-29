//! The ten-minute snapshot ring: what a reloading page gets back.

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
    assert!(
        body.snapshots
            .iter()
            .all(|s| newest - s.uptime_s <= KEEP_SECS + EVERY_SECS + 1e-6)
    );
}

/// Two stats readers sample inside a blocking task and record after it is awaited, so the older
/// capture can land second. `uptime_s` cannot go back inside one process -- `Stats` and its ring
/// are built together, so a restarted server has an empty ring -- which makes a backwards stamp
/// exactly this race. Dropping it costs one half-second slot; clearing would hand a reloading page
/// an empty chart while the server keeps running.
#[test]
fn a_stale_capture_is_dropped_and_the_ring_survives() {
    let h = History::default();
    h.record(&snap(500.0));
    h.record(&snap(502.0)); // captured second, recorded first
    h.record(&snap(501.0)); // captured first, recorded late
    assert_eq!(
        h.len(),
        2,
        "the stale capture is dropped, the ring is not emptied"
    );
    let body = h.body();
    assert_eq!(
        (body.snapshots[0].uptime_s, body.snapshots[1].uptime_s),
        (500.0, 502.0)
    );
    h.record(&snap(502.5)); // the newest capture is still kept
    assert_eq!(h.len(), 3);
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
