# Requests View: why the finished table jumps (2026-12-28)

Verdict: the data plane is healthy. The jump is the finished table's ordering semantics, a small
ring and a full re-render. Not a dropped stream, not stale JavaScript, not a server that emits out
of order.

## Ruled out (measured)

- Production pid 215745 stable; `/v1/stats/history` ring of 781 snapshots is strictly monotonic in
  `time_ms`, zero out-of-order rows.
- No stream gaps: 130 s over loopback gave 260 events with a 0.5 s max gap; the same from the
  operator's Mac gave 130 events with a 0.57 s max gap.
- No stale assets: served with `no-cache`, and the served bytes match the tree by MD5
  (`dashdata.js 6a9efc7a8c86`, `dashboard.js 327eaca915f1`, `adminstream.js 7cbb1880ba83`).
- Replaying the production ring offline over 599 rows: zero same-second value swings.
- The server replays in order: `/v1/logs/stream` goes through `logs::ring().since(seq, rank)`
  (`src/server/routes/stats.rs:103`).
- The dash-ui-1225 work is fully merged (merge `35d10c3a`, `HEAD..f54ea5f5` empty), so this is not a
  missed merge.

## Root causes, largest first

1. **The finished table was ordered by completion time, not by request number.**
   `web/js/dashboard.js` took `dash.finished().reverse()`, and `finished()` is the arrival order of
   the engine's `request done` lines (`recent` in `web/js/dashdata.js`, oldest first). Under
   concurrency completion order is not id order: a long cold prefill finishes after the requests
   admitted behind it, so a small id appears late. In a 75 s production sample of 57 rows the
   arrival order ran `238 214 239 240 242 241 244 243 245 234 246 249 250 251 248 252 255 254 ...`
   with the out-of-order ids landing at positions 2, 10, 29, 33, 46, 50. Reversed, the top row is the
   last finisher, so the visible column of ids is not monotonic.
2. **Small ring, high completion rate, full redraw every tick.** 57 rows in 75 s is 0.76 rows/s, and
   with `RECENT_KEEP = 24` and `RECENT_PAGE = 10` the ten visible rows slid one place every ~1.3 s:
   the whole page turned over in ~32 s. A page other than the first could also shift twice when
   `pages` changed and `finishedPage` was clamped.
3. **Rows carry no key and the card is replaced wholesale, so a redraw rebuilds the DOM.**
   `recentRows()` emitted no keys and `setCard()` is a `replaceWith`, so there is no reuse: flicker,
   lost hover and lost tooltips, which amplify the sense of jumping.

## Fix landed

1. **Order by request number.** `finishedByRequest()` in `web/js/dashdata.js` returns finished rows
   newest request first (id descending), breaking ties and filling rows without an id by
   `time_ms` descending, those rows last. `requestsRows()` uses it. The card's note now says the
   table is numbered by the engine rather than by the order things happened to finish in.
2. **`RECENT_KEEP` 24 -> 60**, which the existing pager already handles at 10 rows a page, so the
   visible page turns over less often instead of every couple of seconds.
3. **The rate tiles say which sample they show.** The TTFT tile names the request behind the headline
   figure (`451 ms #1372`) and prints the sample count next to p50/p95.
4. **The rate charts resist a single spike.** A series marked `clip` (TG and PP) gets its axis top at a
   nice number over the 95th percentile when the maximum is more than twice that; the points above the
   rail are drawn as ticks on the top line and the top label gains a `+`. Nothing is hidden: a rail
   point still hovers as its own tokens and seconds, and the tile keeps the unclipped max. A second in
   which a phase held for a few hundredths of a second no longer flattens the other 599 against the
   floor.

Hover freeze was tried on the drawing board and **deliberately not implemented**: the operator decided
a pinned snapshot reads as stale data, and it would have had to survive the card being replaced under
the pointer anyway.

What is *not* claimed: rows still move one place when a new one is prepended. On the production
sample the mean row displacement per redraw went from 8.39 to 6.41 places, and neighbour churn rose
slightly (1.85 -> 2.14) precisely because a late small id now lands in the middle of the table where
it belongs rather than at the top. The claim is semantic, not kinetic: reading the table top-down
gives newest request first, and a row's neighbours are the requests around it.

## Measured on production data

Fixture: a 2022-line log backlog with 61 `request done` rows and an 804-snapshot history ring, taken
read-only from the running server and replayed against the real page.

- Rows kept: 60 (the new `RECENT_KEEP`), six pager pages, ten rows each.
- Out-of-order id pairs in the visible window: 4/9 before, 0/9 after. Whole table: 34/59 -> 0/59.
- Top row: `#1372` (the last request to finish) -> `#1381` (the newest request).
- 10 min prefill axis: top 2000 -> `800+` with two rail marks (max 1881.8, p95 730.4). TG axis
  unchanged at 200 (its max/p95 is 1.1). The 60 s window is unchanged on both axes (200 / 400), so
  only the series that actually had a spike was rescaled.
- Headless Chrome over the replay: page 1 `#1381 ... #1370`, page 2 `#1369 ... #1360`, both strictly
  descending with every page-2 id older than every page-1 id, and no console errors or warnings.

## Tests

`tests/web_dashboard.test.mjs` gained three cases: `finishedByRequest` ordering with a missing id and
a tie, the requests-view and TTFT naming, and the axis rule (clipped, within 2x, empty window, plus
the rail-mark CSS). `node --test tests/web_dashboard.test.mjs` passes 56/56.
