// Run with: node --test tests/web_dashboard.test.mjs
// The web dashboard (#1406): its data rules (web/js/dashdata.js, the terminal dashboard's
// semantics: rates, 10 s peaks, maxes, n/a reasons) and its stream reader (web/js/adminstream.js:
// the key in the Authorization header, never in the URL; 401/403 stop, other failures retry).
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { AdminError, BACKOFF_MAX_MS, BACKOFF_START_MS, follow, nextBackoff, readEvents } from "../web/js/adminstream.js";
import { Dash, HISTORY, Hold, PEAK_HOLD_S, RATE_WINDOW, RECENT_KEEP, SecondBins, duration, finishedByRequest, gb, loadBand, ms, msParts, parseRequestDone, rateOf, ratesAfter, ratesBetween, stepParts, tokens, wallSeconds, wallSplit, windowRate } from "../web/js/dashdata.js";

const WEB = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "web");

// ---------- Snapshots ----------

const link = (o = {}) => ({
  kind: "pcie",
  detail: "PCIe 4.0 x16",
  full_scale_gb_s: 31.5,
  scale_source: "NVML",
  tx_bytes: 0,
  rx_bytes: 0,
  legion_rx_bytes: 0,
  legion_tx_bytes: 0,
  ...o,
});

const gpu = (o = {}) => ({
  index: 0,
  rank: 0,
  name: "NVIDIA GeForce RTX 4090",
  sm_busy_pct: 50,
  mem_busy_pct: 20,
  vram_used: 2 ** 30,
  vram_total: 24 * 2 ** 30,
  power_w: 200,
  sm_clock_mhz: 2500,
  mem_clock_mhz: 10500,
  unified: false,
  links: [link()],
  memory: { peak_gb_s: 1008, peak_source: "NVML", gpm_dram_pct: null, legion_bytes: 0, legion_seconds: 0 },
  ...o,
});

/** Legion's memory row after `seconds` of steps. */
const mem = (seconds) => ({ peak_gb_s: 1008, peak_source: "NVML", gpm_dram_pct: null, legion_bytes: 0, legion_seconds: seconds });

const phase = () => ({ device: 0, link: 0, experts_streamed: 0, kv_host: 0, seconds: 0, steps: 0 });

function snap(uptime, o = {}) {
  return {
    version: 1,
    uptime_s: uptime,
    time_ms: 0,
    header: {
      model: "m",
      quant: null,
      gpus: 1,
      tp: 0,
      stages: 1,
      devices: [],
      ctx_size: 4096,
      max_seqs: 4,
      spec: "none",
      spec_k: 0,
      kv_types: null,
      kv_device_tokens: 0,
      kv_host_tokens: 0,
      expert_mode: null,
      version: "0.1.0",
    },
    engine: {
      running: 0,
      prefilling: 0,
      decoding: 0,
      waiting: 0,
      prompt_tokens: 0,
      generated_tokens: 0,
      kv_blocks_used: 0,
      kv_blocks_total: 0,
      prefix_cache_hit_tokens: 0,
      expert_cache_hits: 0,
      expert_cache_misses: 0,
      expert_cache_slots: 0,
      expert_cache_layers: 0,
      spec: { drafted: 0, accepted: 0, steps: 0, mean_k: 0, by_position: [] },
      prefill: phase(),
      decode: phase(),
      draft: phase(),
      stages: [],
      step_phases: [],
      steps: 0,
      conv_tier: null,
      ...o.engine,
    },
    requests: [],
    latency: { ttft_p50_ms: null, ttft_p95_ms: null, ttft_samples: 0, itl_p50_ms: null, itl_p95_ms: null, itl_samples: 0 },
    hw: { sampling: true, reason: null },
    gpus: [gpu()],
    network: null,
    ranks: [],
    ...Object.fromEntries(Object.entries(o).filter(([k]) => k !== "engine")),
  };
}

// ---------- dashdata.js ----------

test("Hold keeps the highest value for 10 s, then lets a lower one through", () => {
  const h = new Hold();
  h.update(5, 0);
  h.update(9, 1);
  h.update(3, 2);
  assert.equal(h.value, 9);
  h.update(4, 1 + PEAK_HOLD_S); // 9 is exactly 10 s old: still held
  assert.equal(h.value, 9);
  h.update(2, 1.5 + PEAK_HOLD_S); // now older than 10 s: the next highest (4) takes over
  assert.equal(h.value, 4);
  h.update(12, 20);
  assert.equal(h.value, 12); // a higher value takes over at once
});

test("rates between snapshots: decode, links in GB/s, a missing counter stays null", () => {
  const a = snap(10, { engine: { generated_tokens: 100 }, gpus: [gpu({ links: [link({ rx_bytes: 0, tx_bytes: 0 }), link({ kind: "c2c", rx_bytes: null, tx_bytes: null })] })] });
  const b = snap(12, {
    engine: { generated_tokens: 300 },
    gpus: [gpu({ links: [link({ rx_bytes: 4e9, tx_bytes: 2e9, legion_rx_bytes: 1e9 }), link({ kind: "c2c", rx_bytes: null, tx_bytes: null, legion_rx_bytes: 2e9 })], memory: mem(2) })],
  });
  const r = ratesBetween(a, b);
  assert.equal(r.decodeTokS, 100);
  assert.deepEqual([r.links[0][0].rx, r.links[0][0].tx, r.links[0][0].legion], [2, 1, 0.5]);
  assert.equal(r.links[0][1].rx, null);
  assert.equal(r.links[0][1].legion, 1);
});

test("a link's rate goes over the sampler's own time and holds between its samples", () => {
  // 50 GB/s of a 75 GB/s link, sampled every 410 ms, a snapshot every 250 ms.
  const at = (t, clock) => {
    const read = Math.floor(t / 0.41) * 0.41;
    return snap(t, { gpus: [gpu({ ...(clock ? { sampled_s: read } : {}), links: [link({ kind: "nvlink_cpu", full_scale_gb_s: 75, rx_bytes: 50e9 * read })] })] });
  };
  const max = (clock) => {
    const d = new Dash();
    for (let i = 0; i <= 80; i++) {
      d.push(at(i * 0.25, clock));
      if (clock && i > 2) assert.ok(Math.abs(d.links()[0].rx - 50) < 1e-6, `${i}: ${d.links()[0].rx}`);
    }
    return d.links()[0].rxMax;
  };
  assert.ok(Math.abs(max(true) - 50) < 1e-6);
  assert.ok(max(false) > 75); // an older server: the snapshots' interval is all there is
});

test("decode next to a long prompt keeps its rate, step times and model bytes between steps", () => {
  const at = (t) => {
    const n = Math.floor(t / 1.85); // steps ended
    return snap(t, {
      engine: {
        running: 13,
        decoding: 12,
        prefilling: 1,
        generated_tokens: 27 * n,
        steps: n,
        decode: { ...phase(), seconds: 1.85 * n, steps: n },
        step_phases: [{ name: "exec", us: 1805624 * n }],
      },
      gpus: [gpu({ memory: { ...mem(1.85 * n), legion_bytes: 670e9 * n } })],
    });
  };
  const d = new Dash();
  for (let i = 0; i <= 80; i++) {
    d.push(at(i * 0.25));
    if (i < 16) continue;
    // A step slower than a second reads neither as 0 nor as a spike: the row it landed in
    // carries that step's 27 tokens over the second they arrived in (never more than one
    // step's worth, so no point claims a speed the engine never held), and the headline adds the
    // steps up over the seconds a stream held its slot - the terminal's figure, off by at most
    // the one step's tokens a window can be short of at either of its edges.
    const row = d.history.at(-1);
    if (row?.decode != null) assert.ok(row.decode <= 27 + 1e-9, `${i}: ${row.decode}`);
    const secs = Math.min(d.history.length, RATE_WINDOW);
    assert.ok(Math.abs(d.decodeRate() - 27 / 1.85) * secs <= 27 + 1e-6, `${i}: ${d.decodeRate()} of ${27 / 1.85} over ${secs} s`);
    assert.equal(d.rates.stepUs[0][1], 1805624);
    assert.ok(Math.abs(d.rates.memory[0].legion - 670 / 1.85) < 1e-6);
  }
  // Nothing runs: no model bytes move.
  const idle = at(20);
  idle.uptime_s = 20.25;
  idle.engine.running = 0;
  assert.equal(ratesAfter(d.rates, d.snap, idle).memory[0].legion, 0);
});

test("every second is one row, at the rate measured inside it", () => {
  const d = new Dash();
  // 40 tokens per second of decode, sampled four times a second: the old per-snapshot view read
  // 10 tok per interval, which is neither a rate nor comparable between servers.
  const at = (t) => snap(t, { engine: { generated_tokens: 40 * t, decode: { ...phase(), seconds: t } } });
  for (let i = 0; i <= 60; i++) d.push(at(i * 0.25));
  assert.ok(d.history.length >= 14, `${d.history.length}`);
  for (const r of d.history) assert.ok(Math.abs(r.decode / 40 - 1) < 1e-9, `${r.decode}`);
  assert.equal(d.decodeRate(), 40);
});

test("a second that ran the phase is a gap, not a zero, and does not dilute the window", () => {
  const d = new Dash();
  const at = (t, n) => snap(t, { engine: { generated_tokens: n, decode: { ...phase(), seconds: n / 100 } } });
  for (let i = 0; i <= 16; i++) d.push(at(i * 0.25, 25 * i)); // 100 tok/s for four seconds
  for (let i = 17; i <= 28; i++) d.push(at(i * 0.25, 400)); // three seconds of nothing
  const rows = d.history;
  assert.equal(rows.length, 7);
  // The work sits in the second the interval that measured it started in: four seconds ran, and
  // the second the stream went quiet in was already open when the first quiet interval landed.
  for (const r of rows.slice(0, 4)) assert.equal(r.decode, 100);
  for (const r of rows.slice(4)) assert.equal(r.decode, null);
  // The window is the work over the seconds spent on it: idle seconds are absent from both
  // terms, so they cannot drag the figure the way averaging a wall-clock window would.
  assert.equal(d.decodeRate(), 100);
});

test("a stream decoding at nothing is a gap in the line and a slow second in the window", () => {
  const d = new Dash();
  const at = (t, n, decoding) => snap(t, { engine: { generated_tokens: n, decoding } });
  for (let i = 0; i <= 16; i++) d.push(at(i * 0.25, 25 * i, 2)); // 100 tok/s for four seconds
  for (let i = 17; i <= 28; i++) d.push(at(i * 0.25, 400, 2)); // three more, the streams held
  const rows = d.history;
  for (const r of rows.slice(0, 4)) assert.equal(r.decode, 100);
  for (const r of rows.slice(4)) assert.equal(r.decode, null); // nothing arrived: a gap, not a zero
  // The window is not 100. Three seconds passed with streams holding their slots and the engine
  // bringing them nothing, which is the stall a wall-clock window exists to catch: 400 tokens
  // over the seven seconds a stream was decoding in, not over the four that produced them.
  assert.ok(Math.abs(d.decodeRate() - 400 / 7) < 1e-9, `${d.decodeRate()}`);
});

test("the idling after the last stream closed is absent from both the line and the window", () => {
  const d = new Dash();
  const at = (t, n, decoding) => snap(t, { engine: { generated_tokens: n, decoding } });
  for (let i = 0; i <= 20; i++) d.push(at(i * 0.25, 25 * i, 2)); // five seconds at 100 tok/s
  for (let i = 21; i <= 32; i++) d.push(at(i * 0.25, 500, 0)); // the requests are done
  for (const r of d.history) assert.equal(r.decode, r.decodeTokens > 0 ? 100 : null);
  // A quiet engine is not a slow one. Twelve seconds of nothing follow, and counting them would
  // read 500/17 = 29 tok/s; the window keeps only the seconds the engine itself said a stream was
  // decoding in - the five that ran, plus the one interval it still reported one in.
  assert.ok(Math.abs(d.decodeRate() - 500 / 5.25) < 1e-9, `${d.decodeRate()}`);
});

test("a point's basis is the two sums the figure divides, plus the wall clock they sat in", () => {
  const d = new Dash();
  const at = (t, n, decoding) => snap(t, { engine: { generated_tokens: n, decoding } });
  d.push(at(1, 0, 1));
  d.push(at(1.5, 40, 1));
  d.push(at(1.75, 40, 0)); // the stream closed half a second into the second
  d.push(at(2, 40, 0)); // closes it: 40 tok over 0.75 s of a 1 s row
  const [point] = d.throughput("decode", "minute");
  assert.ok(Math.abs(point.value - 40 / 0.75) < 1e-9, `${point.value}`);
  assert.equal(point.basis, "40 tok / 0.75 s · wall 1.00 s");

  const pre = (t, prompt, secs, prefilling) =>
    snap(t, { engine: { prompt_tokens: prompt, prefilling, prefill: { ...phase(), seconds: secs } } });
  const p = new Dash();
  p.push(pre(1, 0, 0, 1));
  p.push(pre(1.5, 2048, 0.5, 1));
  p.push(pre(2, 2048, 0.5, 0)); // 2048 tok read in 0.5 s of a 1 s row
  const [pp] = p.throughput("prefill", "minute");
  assert.equal(pp.value, 4096);
  assert.equal(pp.basis, "2048 tok / 0.50 s · wall 1.00 s");
});

test("the zero the chart draws is a zero the reader can check", () => {
  const d = new Dash();
  const at = (t, n, decoding) => snap(t, { engine: { generated_tokens: n, decoding } });
  d.push(at(1, 0, 1));
  d.push(at(2, 40, 1)); // a whole second at 40 tok/s
  d.push(at(3, 40, 1)); // the next second ran too, and the engine brought the stream nothing
  const [first, second] = d.throughput("decode", "minute");
  assert.equal(first.value, 40);
  assert.equal(first.basis, "40 tok / 1.00 s");
  assert.equal(second.value, 0); // a held slot with no tokens: a measured zero, not a gap
  assert.equal(second.basis, "0 tok / 1.00 s");
  // The headline reads both seconds, so the stall is in the figure rather than skipped by it.
  assert.ok(Math.abs(d.decodeRate() - 40 / 2) < 1e-9, `${d.decodeRate()}`);
});

test("a silent stretch spreads its work over the wall time it really covered", () => {
  const d = new Dash();
  d.push(snap(1, { engine: { generated_tokens: 0 } }));
  d.push(snap(4.2, { engine: { generated_tokens: 90 } })); // nothing in between: a stream gap
  assert.equal(d.history.length, 3); // the three whole seconds the interval covered
  // 90 tok over the 3.2 s covered, charged per second rather than dumped in one spike: each
  // closed second holds the slice it was open for, at the same rate the whole span ran at.
  for (const r of d.history) assert.ok(Math.abs(r.decode - 90 / 3.2) < 1e-9, `${r.decode}`);
  assert.equal(d.history[2].prefill, null);
});

test("a six-second step draws a plateau at its rate, not a spike between gaps", () => {
  const d = new Dash();
  const pre = (t, prompt, secs) => snap(t, { engine: { prompt_tokens: prompt, prefilling: 1, prefill: { ...phase(), seconds: secs, steps: prompt > 0 ? 1 : 0 } } });
  d.push(pre(1, 0, 0));
  for (let i = 2; i <= 6; i++) d.push(pre(i, 0, 0)); // seconds 1-5: nothing landed yet
  d.push(pre(7, 12288, 6)); // one step: 6 s of reading, 12288 tokens, all seen at once
  const rows = d.history.slice(0, 6); // seconds 1-6
  assert.ok(rows.every((r) => r.prefill != null && Math.abs(r.prefill - 12288 / 6) < 1e-9), rows.map((r) => r.prefill).join(" "));
  // The point fills in after it was first drawn as a gap: the history holds the revised row.
  assert.equal(d.history.length, 6); // second 6 is still open - it will close without a new row
});

test("rateOf: a phase that produced nothing has no rate", () => {
  assert.equal(rateOf(0, 1), null);
  assert.equal(rateOf(10, 0), null);
  assert.equal(rateOf(10, 0.5), 20);
  assert.equal(windowRate([{ a: 10, b: 0.5 }, { a: 0, b: 0 }, null], "a", "b"), 20);
  assert.equal(windowRate([{ a: 0, b: 0 }], "a", "b"), null);
  assert.equal(SecondBins.window([{ prefillTokens: 4096, prefillDiv: 2 }], "prefill"), 2048);
});

test("counters that go backwards read 0", () => {
  const r = ratesBetween(snap(10, { engine: { generated_tokens: 500 } }), snap(11, { engine: { generated_tokens: 10 } }));
  assert.equal(r.decodeTokS, 0);
});

const conv = (o = {}) => ({
  walks: 0, chains_present: 0, blobs_ok: 0, blobs_mismatch: 0, states_ok: 0, states_bad: 0,
  states_stale: 0, alloc_fails: 0, upload_fails: 0, revive_aborts: 0, tokens_hydrated: 0,
  bytes_hydrated: 0, dumps_backpressured: 0, index_conflicts: 0, blobs_repaired: 0,
  states_repaired: 0, blobs_stranded: 0, state_cache_hit: 0, state_cache_miss: 0,
  state_cache_bytes: 0, pending_bytes: 0, held_bytes: 0, cap_bytes: 0, ...o,
});

test("conv rates: off without a tier", () => {
  const r = ratesBetween(snap(10, { engine: {} }), snap(11, { engine: {} }));
  assert.equal(r.conv, null);
});

test("conv rates: a first tier snapshot reports gauges and zero rates", () => {
  // The closure's mirror of Rates::between: with no earlier tier the current counters stand
  // as their own baseline, so a lifetime total never reads as one interval of traffic (a
  // revive's whole hydrate at once is not a per-second rate the window earned).
  const a = snap(10, { engine: {} });
  const b = snap(12, { engine: { conv_tier: conv({ walks: 16, bytes_hydrated: 7.5e9, state_cache_hit: 40, state_cache_miss: 10, state_cache_bytes: 100 * 2 ** 30, held_bytes: 100 * 2 ** 30, cap_bytes: 128 * 2 ** 30 }) } });
  const r = ratesBetween(a, b).conv;
  assert.equal(r.hydrateGbS, 0);
  assert.equal(r.hydrateBytesPerWalk, null);
  assert.equal(r.stateCacheHitRate, null);
  assert.equal(r.stateCacheGiB, 100); // the gauges still stand
  assert.equal(r.capFrac, 100 / 128);
});

test("conv rates: deltas between two tier snapshots", () => {
  const a = snap(10, { engine: { conv_tier: conv({ walks: 8, bytes_hydrated: 5e9, state_cache_hit: 320, state_cache_miss: 160, held_bytes: 90 * 2 ** 30, cap_bytes: 128 * 2 ** 30 }) } });
  const b = snap(12, { engine: { conv_tier: conv({ walks: 16, bytes_hydrated: 7.5e9, state_cache_hit: 640, state_cache_miss: 480, held_bytes: 100 * 2 ** 30, cap_bytes: 128 * 2 ** 30 }) } });
  const r = ratesBetween(a, b).conv;
  assert.equal(r.hydrateGbS, 2.5e9 / 2 / 1e9);
  assert.equal(r.hydrateBytesPerWalk, 2.5e9 / 8);
  assert.equal(r.stateCacheHitRate, 320 / 640); // (640-320)/((640-320)+(480-160))
  assert.equal(r.capFrac, 100 / 128);
});

test("prefill: each second carries the chunks that landed in it, over the seconds they read them", () => {
  const d = new Dash();
  const pre = (uptime, prompt, secs, prefilling) =>
    snap(uptime, { engine: { prompt_tokens: prompt, prefilling, prefill: { ...phase(), seconds: secs } } });
  d.push(pre(1, 0, 0, 1));
  d.push(pre(1.5, 2048, 0.5, 1)); // one chunk, read in 0.5 s of prefill
  assert.equal(d.history.length, 0); // the second it landed in is still open
  d.push(pre(2, 2048, 0.5, 1)); // closes it: 2048 tok over the 0.5 s that read them
  assert.equal(d.history[0].prefill, 4096);
  assert.equal(d.max("prefill"), 4096);
  d.push(pre(2.5, 2048, 0.5, 0));
  d.push(pre(3, 2048, 0.5, 0)); // the next second read nothing: a gap, not a zero
  assert.equal(d.history[1].prefill, null);
  assert.equal(d.history[1].prefillTokens, 0);
  assert.equal(d.prefillRate(), 4096); // the window is the prompt over the time reading it
});

test("a server restart clears peaks and history but keeps the maxes; Reset max clears them", () => {
  const d = new Dash();
  d.push(snap(10, { engine: { generated_tokens: 0 } }));
  d.push(snap(11, { engine: { generated_tokens: 50 } }));
  assert.equal(d.peak("decode"), 50);
  assert.equal(d.history.length, 1);
  d.push(snap(0.5)); // uptime went back
  assert.equal(d.peak("decode"), null);
  assert.equal(d.history.length, 0);
  assert.equal(d.max("decode"), 50);
  d.resetMax();
  assert.equal(d.max("decode"), null);
});

// ---------- The view's start, and the history behind it ----------
//
// The charts' data is the server's: `GET /v1/stats/history` hands back the seconds this page did
// not watch, and `replay()` runs them through the same per-second estimator the live stream feeds.
// A Reset is only a cursor: it hides what came before, and the browser remembers that instant and
// nothing else.

/** Three decoded seconds on a wall clock, the first closed by the second push. */
const decoded = () => [
  snap(10, { time_ms: 10_000, engine: { generated_tokens: 0 } }),
  snap(11, { time_ms: 11_000, engine: { generated_tokens: 50 } }),
  snap(12, { time_ms: 12_000, engine: { generated_tokens: 120 } }),
];

test("a finished second carries the server second and the wall clock it covers", () => {
  const d = new Dash();
  for (const s of decoded()) d.push(s);
  // The row closes when the engine's second ends, so it is stamped with that second's end.
  assert.deepEqual(
    d.history.map((r) => [r.sec, r.t]),
    [
      [10, 11_000],
      [11, 12_000],
    ],
  );
});

test("the cursor cuts the view without touching the data behind it", () => {
  const d = new Dash();
  for (const s of decoded()) d.push(s);
  // A wall time and a prefill give the line a TTFT of its own, which is what the headline names.
  const done = (time_ms, id) => ({
    seq: time_ms,
    time_ms,
    level: "INFO",
    target: "srv",
    message: `request done id=${id} prompt_tokens=10 cached_tokens=0 completion_tokens=2 queue_ms=0 seconds=5 prefill_seconds=1`,
  });
  d.pushLogs([done(11_000, 1), done(12_000, 2)], true);
  d.reset(12_000);
  assert.equal(d.history.length, 2); // nothing was thrown away
  assert.equal(d.rows().length, 1); // ... and the view only draws the second at or after the cursor
  assert.equal(d.recent.length, 2);
  assert.deepEqual(d.finished().map((r) => r.id), [2]);
  assert.equal(d.visibleLogs(3, "").length, 1);
  assert.equal(d.lastFinished().id, 2);
  assert.equal(d.decodeRate(), 70); // the window figure reads the same filtered rows
  assert.equal(d.max("decode"), null); // accumulated figures start over with the view
  // Everything the view hides, it also refuses to count: a point backfilled from before a Reset
  // must not lift the maxes back over it, or a reload would undo the reset's own headline.
  const e = new Dash();
  e.cursorMs = 31_000; // the view starts at 31 s
  for (const s of decoded()) e.push(s); // seconds 10 and 11, refilled from before it
  assert.equal(e.rows().length, 0);
  assert.equal(e.max("decode"), null);
  e.push(snap(31, { time_ms: 31_000, engine: { generated_tokens: 120 } })); // closed second 30: idle
  e.push(snap(32, { time_ms: 32_000, engine: { generated_tokens: 200 } })); // closed second 31: 80 tok
  assert.equal(e.max("decode"), 80); // only the second at or after the cursor was ever counted
  assert.equal(e.rows().length, 2); // the idle second 30 sits on the cursor, second 31 after it
});

test("a Reset after the last kept line leaves no latest to name", () => {
  const d = new Dash();
  d.pushLogs(
    [{ seq: 1, time_ms: 11_000, level: "INFO", target: "srv", message: "request done id=1 prompt_tokens=10 cached_tokens=0 completion_tokens=2 queue_ms=0 seconds=5 prefill_seconds=1" }],
    true,
  );
  assert.equal(d.lastDone?.ttft_ms, 1000);
  assert.equal(d.lastFinished().ttft_ms, 1000);
  d.reset(20_000); // the newest kept line is behind the view's start
  assert.equal(d.lastFinished(), null);
});

test("replay() rebuilds the charts from the server's kept snapshots", () => {
  const d = new Dash();
  d.replay(decoded());
  const live = new Dash();
  for (const s of decoded()) live.push(s);
  // Backfilled seconds are the same measurement as watched ones: same rates, same stamps.
  assert.deepEqual(d.rows(), live.rows());
  assert.equal(d.decodeRate(), live.decodeRate());
  assert.equal(d.max("decode"), live.max("decode"));
  // A second replay replaces rather than appends, and a cursor set before it keeps hiding.
  d.reset(12_000);
  d.replay(decoded());
  assert.equal(d.cursorMs, 12_000);
  assert.equal(d.rows().length, 1);
  d.replay(null); // a server that answered with nothing: the charts are empty, not stale
  assert.equal(d.rows().length, 0);
});

// ---------- The estimator's own bounds ----------
//
// The per-second estimator is a spreading of measured quantities over the seconds they cover. Two
// bounds keep one snapshot from building a thousand bins - a window cap and the edge of the kept
// history - and a bound that is not drawn carefully changes the number instead of the drawing.

test("a window longer than the cap keeps the seconds it was charged with", () => {
  const d = new Dash();
  // 600 tokens the engine says took 120 s of decode time: five per second, wherever they land.
  d.push(snap(100, { time_ms: 100_000, engine: { generated_tokens: 0, decode: { ...phase(), seconds: 0 } } }));
  d.push(snap(160, { time_ms: 160_000, engine: { generated_tokens: 600, decode: { ...phase(), seconds: 120 } } }));
  const rates = d.rows().map((r) => r.decode);
  assert.ok(rates.length > 1, "the long step is drawn across the seconds it covered");
  assert.ok(rates.every((v) => Math.abs(v - 5) < 1e-9), `every second reads 5 tok/s, got ${rates.slice(0, 3)}`);
  assert.equal(d.max("decode"), 5, "and neither the cap nor the spread invents a faster second");
});

/// A step the page saw at the end of a 90 s interval: `place` bounds the spread to the 60 s the
/// view can draw and hands the charged seconds out over those, scaled, while the wall clock of the
/// interval keeps a second per row. Dividing by the shorter of the two reports the cap's ratio
/// rather than the speed, and lifts the max with it.
test("a decode step wider than the cap divides by the seconds it was charged with", () => {
  const d = new Dash();
  const at = (t, tokens, seconds) => snap(t, { time_ms: t * 1000, engine: { generated_tokens: tokens, decoding: 1, decode: { ...phase(), seconds } } });
  d.push(at(100, 0, 0));
  d.push(at(190, 900, 90)); // ninety seconds of a stream running the whole way, seen at its end
  const rates = d.rows().map((r) => r.decode).filter((v) => v != null);
  assert.ok(rates.length > 1, "the long step is drawn across the seconds it covered");
  assert.ok(rates.every((v) => Math.abs(v - 10) < 1e-9), `every drawn second reads 10 tok/s, got ${rates.slice(0, 3)}`);
  assert.equal(d.max("decode"), 10, "and neither the cap nor the wall clock invents a faster second");
});

test("a gap the reader missed builds only what the view can show", () => {
  const d = new Dash();
  d.push(snap(1, { time_ms: 1_000, engine: { generated_tokens: 0 } }));
  // Three hours of a server nobody watched, then a live snapshot. Only the ten minutes the page
  // keeps get built; the seconds before them are neither drawn nor counted.
  d.push(snap(10_801, { time_ms: 10_801_000, engine: { generated_tokens: 108 } }));
  assert.ok(d.history.length <= HISTORY, `history stays inside the kept window (${d.history.length})`);
  assert.equal(d.history.length, HISTORY, "and the gap is filled right up to it, so the axis has no hole");
  const drawn = d.rows().filter((r) => r.decode != null);
  assert.equal(drawn.length, 0, "tokens that landed long before the window are not spread into it as speed");
  const busy = new Dash();
  busy.push(snap(10_800, { time_ms: 10_800_000, engine: { generated_tokens: 0 } }));
  busy.push(snap(10_801, { time_ms: 10_801_000, engine: { generated_tokens: 108 } }));
  assert.equal(busy.rows().at(-1).decode, 108, "watched live, the same second reads its real rate");
});

test("an idle second takes the last peak out of the ten seconds, not out of the chart", () => {
  const d = new Dash();
  d.push(snap(10, { time_ms: 10_000, engine: { generated_tokens: 0 } }));
  d.push(snap(11, { time_ms: 11_000, engine: { generated_tokens: 400, decoding: 1 } }));
  assert.equal(d.peak("decode"), 400);
  // Thirty seconds of nothing: the rate is a gap in the line (never a measured zero), and the
  // peak that stopped being refreshed has to leave the "last 10 s" figure with it.
  for (let s = 12; s <= 41; s++) d.push(snap(s, { time_ms: s * 1000, engine: { generated_tokens: 400 } }));
  assert.equal(d.peak("decode"), null, "a peak cannot outlive the window it belongs to");
  assert.equal(d.history.at(-1).decode, null, "the idle second carries no rate rather than a zero");
  assert.equal(d.max("decode"), 400, "the lifetime max still stands");
});

test("a revised second moves the peak and the max with it", () => {
  const d = new Dash();
  d.push(snap(0, { time_ms: 0, engine: { generated_tokens: 0 } }));
  d.push(snap(1, { time_ms: 1_000, engine: { generated_tokens: 10 } })); // second 0 closed at 10 tok/s
  assert.equal(d.max("decode"), 10);
  // A step that spent its 1.5 s inside [0, 1.5] revises second 0 upward: the chart's own point
  // moves, so the headline figures have to move with it.
  d.push(snap(1.5, { time_ms: 1_500, engine: { generated_tokens: 110, decoding: 1, decode: { ...phase(), seconds: 1.5 } } }));
  const revised = d.rows().find((r) => r.sec === 0);
  assert.ok(revised.decode > 10, `the redrawn second reads ${revised.decode}`);
  assert.equal(d.max("decode"), revised.decode, "the max is never below a point the chart draws");
  assert.equal(d.peak("decode"), revised.decode, "nor is the peak");
});

test("one second keeps one peak sample: a revision replaces it, a late one stays out", () => {
  const h = new Hold();
  h.update(200, 1);
  assert.equal(h.value, 200);
  // The same second measured again, and lower: the point the chart draws came down, so the peak has
  // to come down with it instead of keeping a sample that second no longer reports.
  h.update(110, 1);
  assert.equal(h.value, 110, "a revised second replaces its sample rather than adding a second one");
  // The window has moved to 12 s. A correction to second 1 belongs to a second the view aged out,
  // and putting it back would lift a peak the chart no longer draws a point for.
  h.update(10, 12);
  assert.equal(h.value, 10, "the window ages against the newest stamp, not the one being revised");
  h.update(999, 1);
  assert.equal(h.value, 10, "a revision of an aged-out second stays out of the window");
});

/** A `request done` line: its prefill is the TTFT the headline shows, so `prefill_s` names it. */
const doneLine = (time_ms, id = 7, prefill_s = 1) => ({
  seq: 1,
  time_ms,
  level: "INFO",
  target: "legion::engine::lm",
  message: `request done id=${id} prompt_tokens=10 cached_tokens=0 completion_tokens=2 queue_ms=0 seconds=5 prefill_seconds=${prefill_s}`,
});

/** A page watching a server that has been up 1000 s and has just finished a request (TTFT = its 1 s
 *  of prefill): the state a reconnect, a Resume or a restart is measured against. */
const serverThatLived = () => {
  const d = new Dash();
  d.push(snap(1000, { time_ms: 2_000_000, engine: { generated_tokens: 0 } }));
  d.pushLogs([doneLine(2_000_000)], true);
  assert.equal(d.lastFinished().ttft_ms, 1000, "the headline names the request the live server finished");
  return d;
};

test("a replay across a restart leaves the dead server's request timing behind", () => {
  // The server came back up while the page was away, so the ring carries only the new uptime: the
  // rollback is never inside the replayed sequence, and `push`'s own restart test has two eras to
  // compare with nothing. What survives the pair is the start instant each snapshot reports.
  const restarted = serverThatLived();
  restarted.replay([snap(3, { time_ms: 5_000_000, engine: { generated_tokens: 0 } })]);
  assert.equal(restarted.lastFinished(), null, "the old process's TTFT is not the new one's latest request");
  // The ordinary reconnect: the ring trails the live tail, which moves both the uptime and the wall
  // clock back on its own, and is not a restart - nothing of the server's is thrown away.
  const reconnected = serverThatLived();
  reconnected.replay([snap(999.5, { time_ms: 1_999_500, engine: { generated_tokens: 0 } })]);
  assert.equal(reconnected.lastFinished().ttft_ms, 1000, "a replay from the same server keeps its request timing");
});

test("a wall clock stepped forward is the clock, not a restart", () => {
  // The server kept running; NTP moved its wall clock by five seconds between the last snapshot the
  // page received and the newest entry of the ring it now refills from. Its start instant moved with
  // the clock, which is more than the slack allows, and only a life shorter than one already seen
  // would make that a restart.
  const stepped = serverThatLived();
  stepped.replay([snap(1005, { time_ms: 7_000_000, engine: { generated_tokens: 0 } })]);
  assert.equal(stepped.lastFinished()?.ttft_ms, 1000, "the finished request and its TTFT survive the step");
  // And the step is absorbed rather than argued with: the seconds after it are still one server's.
  stepped.push(snap(1006, { time_ms: 7_001_000, engine: { generated_tokens: 0 } }));
  assert.equal(stepped.lastFinished()?.ttft_ms, 1000, "and so are the seconds after it");
  // The pair that *is* a restart: a shorter life from a different start.
  const restarted = serverThatLived();
  restarted.push(snap(4, { time_ms: 7_000_000, engine: { generated_tokens: 0 } }));
  assert.equal(restarted.lastFinished(), null, "a shorter life from another start is another server");
});

test("the seconds after a restart belong to the new server's life", () => {
  // The page watched a server up 1000 s die, and watched it come back with a two second life. That is
  // one restart, and the replacement counts its own life from zero: hold the dead server's long life
  // over it and every early second of the replacement is still a rollback, so the next thing that
  // moves the wall clock is read as a second restart of a server that never died.
  const d = serverThatLived();
  d.push(snap(2, { time_ms: 5_002_000, engine: { generated_tokens: 0 } }));
  assert.equal(d.lastFinished(), null, "the first snapshot of the replacement is the restart");
  // NTP steps the young server's clock five seconds forward, which moves its start instant by more
  // than the slack allows. Only a life shorter than the *current* server's could make that a restart.
  d.push(snap(3, { time_ms: 5_008_000, engine: { generated_tokens: 40, decoding: 1 } }));
  d.push(snap(4, { time_ms: 5_009_000, engine: { generated_tokens: 80, decoding: 1 } }));
  assert.equal(d.history.length, 2, "the step is the clock, so the seconds around it stand");
  assert.equal(d.peak("decode"), 40, "and they are one server's speed, not a chart cleared again");
});

test("a replay across an observed clock step keeps the seconds it replayed", () => {
  // The page has already watched the clock step, so the start instant it holds is the newer one. The
  // ring it now refills from straddles that step, and the entries before it report the *older* start:
  // a restart test that asked only how far the start had moved, in either direction, would find a new
  // process in the middle of the replay and throw away the rows it had just drawn. A new process
  // begins later than the one it replaces, and these begin earlier - it is the same server trailing.
  const ring = [
    snap(1002, { time_ms: 2_002_000, engine: { generated_tokens: 80, decoding: 1 } }),
    snap(1003, { time_ms: 2_003_000, engine: { generated_tokens: 120, decoding: 1 } }),
    snap(1005, { time_ms: 7_005_000, engine: { generated_tokens: 160, decoding: 1 } }),
  ];
  // The same ring replayed by a page that never saw the newer era has no second start to compare with,
  // so its rows are what the ring is worth.
  const blind = new Dash();
  blind.replay(ring);
  assert.ok(blind.history.length > 0, "the ring carries seconds worth drawing");
  const stepped = serverThatLived();
  stepped.push(snap(1004, { time_ms: 7_004_000, engine: { generated_tokens: 0 } })); // NTP, 5 s on
  assert.equal(stepped.lastFinished()?.ttft_ms, 1000, "the step itself is not a restart");
  stepped.replay(ring);
  assert.equal(stepped.history.length, blind.history.length, "a straddling ring is worth the same rows");
  assert.equal(stepped.lastFinished()?.ttft_ms, 1000, "and keeps the request that server finished");
  // The same older start arriving one snapshot at a time is what a stream that lags the step does, and
  // here the chart already holds rows, so a false restart destroys them.
  const lagged = serverThatLived();
  for (const [u, t, g] of [
    [1001, 7_001_000, 40],
    [1002, 7_002_000, 80],
    [1003, 7_003_000, 120],
  ]) {
    lagged.push(snap(u, { time_ms: t, engine: { generated_tokens: g, decoding: 1 } }));
  }
  assert.equal(lagged.history.length, 3, "the page drew the seconds after the step");
  lagged.push(snap(1001.5, { time_ms: 2_001_500, engine: { generated_tokens: 20, decoding: 1 } }));
  assert.equal(lagged.history.length, 3, "a second from before the step trails it, it does not restart it");
  assert.equal(lagged.peak("decode"), 40, "so the chart the page had drawn stands");
});

test("a restart during the pause is a restart once the view resumes", () => {
  // A server decoding at 40 tok/s, and a page that freezes it.
  const d = new Dash();
  d.push(snap(1000, { time_ms: 2_000_000, engine: { generated_tokens: 0 } }));
  for (let s = 1001; s <= 1003; s++) {
    d.push(snap(s, { time_ms: s * 1000, engine: { generated_tokens: (s - 1000) * 40, decoding: 1 } }));
  }
  assert.equal(d.peak("decode"), 40, "the pause begins with the server's own peak");
  d.pushLogs([doneLine(2_003_000)], true);
  // Pause, and the server dies and comes back up inside it. Resume drops the rate baseline, which
  // is not the process identity: the first snapshot of the new server has to be recognised as one.
  d.restart();
  d.push(snap(2, { time_ms: 5_002_000, engine: { generated_tokens: 0 } }));
  d.push(snap(3, { time_ms: 5_003_000, engine: { generated_tokens: 90, decoding: 1 } }));
  assert.equal(d.peak("decode"), 90, "the new server's speed is measured against its own window");
  assert.equal(d.lastFinished(), null, "and the dead server's headline goes with it");
  // A Resume of the same server is the ordinary case: nothing of its timing is thrown away.
  const same = serverThatLived();
  same.restart();
  same.push(snap(1001, { time_ms: 2_001_000, engine: { generated_tokens: 0 } }));
  assert.equal(same.lastFinished().ttft_ms, 1000, "a resumed view of one server keeps its request");
});

test("a log reset takes the headline it can no longer name", () => {
  // The stream sends its whole ring again when it reconnects, and the rows of the ring it replaces
  // go with it; the headline quotes that ring, so it cannot go on quoting the row that was dropped.
  const d = serverThatLived();
  d.pushLogs([{ seq: 2, time_ms: 2_000_500, level: "INFO", target: "legion", message: "loading model" }], true);
  assert.equal(d.finished().length, 0, "the replaced ring carried the finished request away");
  assert.equal(d.lastFinished(), null, "and the headline has no latest request to name");
});

test("a replay across a restart keeps what the new server has already finished", () => {
  // The logs stream refills before the stats ring does, so the new server's completions are already
  // on the page when the backfill reports the restart. They were logged after the new process began,
  // which is what separates them from the dead server's, whoever delivered them first.
  const d = serverThatLived();
  d.pushLogs([doneLine(5_002_000, 1, 0.25)]);
  assert.equal(d.finished().length, 2, "both servers' completions are on the page at once");
  d.replay([snap(3, { time_ms: 5_003_000, engine: { generated_tokens: 0 } })]);
  const left = d.finished();
  assert.equal(left.length, 1, "only the dead server's goes");
  assert.equal(left[0].id, 1, "the row that stays is the one the new server logged");
  assert.equal(d.lastFinished().ttft_ms, 250, "and the headline quotes it, not its predecessor");
});

test("a Reset judges a backfilled second by the second it measures", () => {
  const d = new Dash();
  d.cursorMs = 1_500; // the view starts at 1.5 s
  d.push(snap(0, { time_ms: 0, engine: { generated_tokens: 0 } }));
  d.push(snap(0.9, { time_ms: 900, engine: { generated_tokens: 900 } }));
  d.push(snap(3, { time_ms: 3_000, engine: { generated_tokens: 900 } })); // one snapshot closes three seconds
  // Second 0 ended at 1000 ms, behind the cursor: it is a hidden point, and a hidden point is
  // neither drawn nor counted, whichever snapshot happened to close it.
  assert.deepEqual(d.rows().map((r) => r.sec), [1, 2], "only the seconds at or after the cursor are drawn");
  assert.equal(d.max("decode"), null, "the second behind the cursor never lifts the max over it");
});

test("a replay keeps the maxima the ring has already forgotten", () => {
  const d = new Dash();
  for (const s of decoded()) d.push(s); // 50 then 70 tok/s
  assert.equal(d.max("decode"), 70);
  // A reconnect refills from whatever the ring kept; the peak that aged out of it was earned, and
  // "max since the page opened" says nothing about the ring's memory.
  d.replay([snap(20, { time_ms: 20_000, engine: { generated_tokens: 1 } })]);
  assert.equal(d.max("decode"), 70, "a replay does not forget a peak that left the ring");
  d.reset(21_000);
  assert.equal(d.max("decode"), null, "only an explicit Reset starts the maxima over");
});

test("no NVML: the hardware panels say why, and nothing is made up", () => {
  const d = new Dash();
  d.push(snap(1, { hw: { sampling: false, reason: "NVML: library not found" }, gpus: [] }));
  assert.equal(d.hwMissing(), "hardware counters n/a: NVML: library not found");
  assert.deepEqual(d.links(), []);
  assert.deepEqual(d.memoryDials(), []);
  const e = new Dash();
  e.push(snap(1, { gpus: [] }));
  assert.equal(e.hwMissing(), "no GPU sampled");
});

test("links without a counter show Legion's bytes and the reason; peer links no Legion bytes", () => {
  const d = new Dash();
  const g = gpu({
    links: [link({ kind: "c2c", rx_bytes: null, tx_bytes: null }), link({ kind: "nvlink_cpu", rx_bytes: null, tx_bytes: null }), link({ kind: "nvlink_peer" })],
  });
  d.push(snap(1, { gpus: [g] }));
  const [c2c, cpu, peer] = d.links();
  assert.equal(c2c.why, "no C2C counter");
  assert.equal(c2c.rx, null);
  assert.equal(c2c.legion, 0);
  assert.equal(cpu.why, "no NVML counter");
  assert.equal(cpu.name, "GPU0 NVLink CPU");
  assert.equal(peer.legion, null);
  assert.equal(peer.rx, 0);
});

test("history sampling: a remote rank's unclosed link is a gap, not a zero line", () => {
  // The false-zero CodeRabbit caught: linkRate's legion field is a number (a rank other
  // than 0 attributes no model bytes to it), so the sample once read 0 GB/s for every
  // remote GPU without NVML counters. The gauges already bound the column the same way.
  const d = new Dash();
  const g0 = gpu({ rank: 0, index: 0, links: [link({ kind: "c2c", rx_bytes: null, tx_bytes: null, legion_rx_bytes: 0, legion_tx_bytes: 0 })] });
  const g4 = gpu({ rank: 1, index: 4, links: [link({ kind: "pcie", rx_bytes: null, tx_bytes: null, legion_rx_bytes: 0, legion_tx_bytes: 0 })] });
  d.push(snap(10, { gpus: [g0, g4] }));
  d.push(snap(11.2, { gpus: [gpu({ rank: 0, index: 0, links: [link({ kind: "c2c", rx_bytes: null, tx_bytes: null, legion_rx_bytes: 1e9, legion_tx_bytes: 0 })], memory: mem(1.2) }), g4] }));
  assert.ok(Math.abs(d.sample.lk['0:0'] - 1 / 1.2) < 1e-9); // rank 0's unclosed C2C: Legion's bytes
  assert.equal(d.sample.lk['65540:0'], null); // the remote rank: no line, not a zero
});

test("history sampling: rank 0's nvlink_peer link is a gap too, not a fake Legion zero", () => {
  // Round 2 catch: push() must read the link kind from the snapshot, not from
  // ratesBetween's LinkRate (which has no kind field) - a peer copy on rank 0 without
  // hardware counters would otherwise sample as a real 0 GB/s line. Same bound links().
  const d = new Dash();
  const peer = link({ kind: "nvlink_peer", rx_bytes: null, tx_bytes: null, legion_rx_bytes: 0, legion_tx_bytes: 0 });
  d.push(snap(10, { gpus: [gpu({ rank: 0, index: 0, links: [peer] })] }));
  d.push(snap(11, { gpus: [gpu({ rank: 0, index: 0, links: [peer] })] }));
  assert.equal(d.sample.lk["0:0"], null);
});

test("history sampling: a rank-0 peer-copy link is a gap too, on the link's own kind", () => {
  // The second half of the same bug: a LinkRate has no kind field, so the bound must read
  // the snapshot link's kind. Rank 0's nvlink_peer copy carries no model bytes even when
  // a counter closes on it, and the gauges already say so.
  const d = new Dash();
  const peer = (rx, lr) => gpu({ rank: 0, index: 0, links: [link({ kind: "nvlink_peer", rx_bytes: rx, tx_bytes: 0, legion_rx_bytes: lr, legion_tx_bytes: 0 })] });
  d.push(snap(10, { gpus: [peer(0, 0)] }));
  d.push(snap(11, { gpus: [peer(1e9, 1e9)] }));
  assert.equal(d.sample.lk["0:0"], 1.0); // hardware rx still samples (it is a real counter)
  const h = d.history;
  const legion = h.map((s) => s.lk["0:0"]); // ... and the legion series has no entry here
  void legion;
  const d2 = new Dash();
  const peerNC = (lr) => gpu({ rank: 0, index: 0, links: [link({ kind: "nvlink_peer", rx_bytes: null, tx_bytes: null, legion_rx_bytes: lr, legion_tx_bytes: 0 })] });
  d2.push(snap(10, { gpus: [peerNC(0)] }));
  d2.push(snap(11, { gpus: [peerNC(1e9)] }));
  assert.equal(d2.sample.lk["0:0"], null); // no counters, no Legion attribution: gap
});

test("TP net sits between rank 0's GPUs and the other ranks', named by the ranks", () => {
  const d = new Dash();
  d.push(
    snap(1, {
      gpus: [gpu(), gpu({ rank: 1 })],
      network: link({ kind: "network", detail: "RoCE 200G", rx_bytes: null, tx_bytes: null }),
      ranks: [
        { rank: 0, host: "a", hw: { sampling: true, reason: null } },
        { rank: 1, host: "b", hw: { sampling: true, reason: null } },
      ],
    }),
  );
  const names = d.links().map((l) => l.name);
  assert.deepEqual(names, ["GPU0 PCIe", "TP net r0-r1", "r1 GPU0 PCIe"]);
  // Another rank's links: no Legion bytes (rank 0's engine counts them).
  assert.equal(d.links()[2].legion, null);
});

test("memory dials: GPM measured, else an estimate from Legion's bytes; other ranks only with GPM", () => {
  const d = new Dash();
  const gpm = gpu({ memory: { peak_gb_s: 3350, peak_source: "spec", gpm_dram_pct: 50, legion_bytes: 0, legion_seconds: 0 } });
  const uni = gpu({ index: 1, unified: true, mem_busy_pct: null, vram_used: null, vram_total: null });
  const busy = gpu({ index: 2, mem_busy_pct: 55 });
  const remote = gpu({ index: 0, rank: 1 });
  d.push(snap(1, { gpus: [gpm, uni, busy, remote] }));
  const [a, b, c, ...rest] = d.memoryDials();
  assert.equal(rest.length, 0);
  assert.equal(a.gpm, true);
  assert.equal(a.note, null);
  assert.equal(b.gpm, false);
  assert.equal(b.unified, true);
  assert.equal(b.note, "no GPM");
  assert.equal(b.measured, null);
  assert.equal(c.gpm, false);
  assert.equal(c.busyPct, 55);
  assert.equal(c.note, "busy 55%");
});

test("the step bar groups the engine phases as the terminal does", () => {
  const parts = stepParts([["exec", 900], ["device", 50], ["sample", 20], ["loop", 5], ["plan", 3], ["pack", 1], ["finish", 1]]);
  assert.deepEqual(parts.map((p) => [p[0], p[1]]), [["step", 900], ["draft+verify", 50], ["sampling", 20], ["host gaps", 10]]);
});

test("spec rate: the acceptance is accepted over drafted between snapshots", () => {
  const a = snap(10, { engine: { spec: { drafted: 10, accepted: 0, steps: 5, mean_k: 2, by_position: [[10, 0]] } } });
  const b = snap(11, { engine: { spec: { drafted: 20, accepted: 8, steps: 10, mean_k: 2, by_position: [[20, 8]] } } });
  const r = ratesBetween(a, b);
  assert.equal(r.acceptRate, 0.8);
});

test("spec rate: no drafts in the window reads null", () => {
  const a = snap(10, { engine: { spec: { drafted: 10, accepted: 5, steps: 5, mean_k: 2, by_position: [[10, 5]] } } });
  const b = snap(11, { engine: { spec: { drafted: 10, accepted: 5, steps: 5, mean_k: 2, by_position: [[10, 5]] } } });
  assert.equal(ratesBetween(a, b).acceptRate, null);
});

test("history rows carry the per-GPU bandwidth samples; a restart clears them", () => {
  const d = new Dash();
  const g = (rx, tx) => gpu({ links: [link({ rx_bytes: rx, tx_bytes: tx })] });
  d.push(snap(1, { gpus: [g(0, 0)] }));
  d.push(snap(2, { gpus: [g(4e9, 2e9)] }));
  const row = d.history.at(-1);
  // 4 + 2 GB/s over the one second between the snapshots, keyed `gpuKey:linkIndex`.
  assert.equal(row.lk["0:0"], 6);
  assert.equal(row.mem[0], d.rates.memory[0].measured ?? d.rates.memory[0].legion);
  d.push(snap(0.5)); // a restart: the samples start over with the history
  assert.deepEqual(d.sample, { mem: {}, lk: {}, disk: {} });
});

test("series: buckets with no samples are null, never NaN", () => {
  const d = new Dash();
  d.push(snap(1, { gpus: [gpu()] }));
  d.push(snap(2, { gpus: [gpu()] }));
  const { ten } = d.series((p) => p.lk?.["9:9"]);
  assert.deepEqual(ten, [null]);
});

test("logs: level filter, search over message and target, a reset starts over", () => {
  const d = new Dash();
  const line = (seq, level, target, message) => ({ seq, time_ms: 0, level, target, message });
  d.pushLogs([line(1, "ERROR", "legion::server", "boom"), line(2, "INFO", "legion::engine", "loaded"), line(3, "DEBUG", "legion::kv", "blocks")], true);
  assert.equal(d.visibleLogs(3, "").length, 2);
  assert.equal(d.visibleLogs(5, "").length, 3);
  assert.deepEqual(d.visibleLogs(5, "ENGINE").map((l) => l.seq), [2]);
  d.pushLogs([line(4, "WARN", "x", "y")], true);
  assert.equal(d.logs.length, 1);
});

test("parseRequestDone: the engine's line into a row, null for anything else", () => {
  const r = parseRequestDone('request done id=42 prompt_tokens=227000 cached_tokens="131072" completion_tokens=1204 queue_ms=812 hydrate_ms=300 preempt_ms=2500 priority=0 seconds=305.5 prefill_seconds=240.25 decode_tok_s=31.2');
  assert.deepEqual(r, { id: 42, prompt: 227000, cached: 131072, generated: 1204, queue_ms: 812, hydrate_ms: 300, preempt_ms: 2500, seconds: 305.5, prefill_s: 240.25, tg: 31.2, ttft_ms: 241062 });
  const noId = parseRequestDone("request done prompt_tokens=10 cached_tokens=0 completion_tokens=1");
  assert.equal(noId.id, null);
  assert.equal(noId.hydrate_ms, null); // a server that does not log the revive/preempt fields
  assert.equal(parseRequestDone("hydrate walk done chains=6"), null);
  assert.equal(parseRequestDone("request done"), null); // no prompt count: not a usable row
  const short = parseRequestDone("request done prompt_tokens=10 cached_tokens=null completion_tokens=2 queue_ms=0");
  assert.equal(short.cached, 0);
  assert.equal(short.seconds, null);
});

test("wallSplit: revive comes out of queue, preempt out of decode; old lines keep three phases", () => {
  const full = wallSplit({ queue_ms: 2812, hydrate_ms: 2000, prefill_s: 60, seconds: 100, preempt_ms: 2500 });
  assert.deepEqual(full.map(([n, , c]) => [n, c]), [
    ["queue", "q"],
    ["revive", "r"],
    ["prefill", "p"],
    ["decode", "d"],
    ["preempt", "x"],
  ]);
  assert.ok(Math.abs(full[0][1] - 0.812) < 1e-9); // queue_ms minus its revive part
  assert.equal(full[3][1], 37.5); // seconds minus prefill minus preempt
  assert.equal(full[4][1], 2.5);
  // an old server's line: no revive/preempt fields, the three-phase split as before
  assert.deepEqual(wallSplit({ queue_ms: 812, prefill_s: 240.25, seconds: 305.5 }), [
    ["queue", 0.812, "q"],
    ["prefill", 240.25, "p"],
    ["decode", 65.25, "d"],
  ]);
  // a queue shorter than its revive cannot go negative
  assert.deepEqual(wallSplit({ queue_ms: 500, hydrate_ms: 800, prefill_s: 1, seconds: 5 }), [
    ["revive", 0.8, "r"],
    ["prefill", 1, "p"],
    ["decode", 4, "d"],
  ]);
  // preempt never exceeds the engine seconds it was inside
  assert.deepEqual(wallSplit({ seconds: 10, prefill_s: 9, preempt_ms: 5000 }), [
    ["prefill", 9, "p"],
    ["preempt", 5, "x"],
  ]);
});

test("wallSeconds: the queue waited out before admission counts in the wall", () => {
  assert.equal(wallSeconds({ seconds: 305.5, queue_ms: 812 }), 306.312);
  assert.equal(wallSeconds({ seconds: 10 }), 10);
  assert.equal(wallSeconds({ seconds: null, queue_ms: 812 }), null);
});

test("pushLogs collects the finished requests, newest kept to RECENT_KEEP", () => {
  const d = new Dash();
  const line = (seq, message) => ({ seq, time_ms: seq * 1000, level: "INFO", target: "legion::engine::lm", message });
  d.pushLogs([line(1, "request done prompt_tokens=10 cached_tokens=0 completion_tokens=1 queue_ms=0 seconds=2 prefill_seconds=1 decode_tok_s=0.5"), line(2, "something else"), line(3, "request done prompt_tokens=20 cached_tokens=5 completion_tokens=2")], true);
  assert.deepEqual(d.recent.map((r) => r.prompt), [10, 20]);
  assert.equal(d.recent[0].time_ms, 1000);
  const many = Array.from({ length: RECENT_KEEP + 5 }, (_, i) => line(10 + i, `request done prompt_tokens=${i} cached_tokens=0`));
  d.pushLogs(many, true);
  assert.equal(d.recent.length, RECENT_KEEP);
  assert.equal(d.recent.at(-1).prompt, RECENT_KEEP + 4);
});

test("formatting matches the terminal's", () => {
  assert.equal(duration(3725), "1h02m");
  assert.equal(duration(185), "3m05s");
  assert.equal(ms(null), "n/a");
  assert.equal(ms(1240), "1.24 s");
  assert.equal(ms(5), "5.0 ms");
  assert.deepEqual(msParts(1240), { n: "1.24", u: "s" });
  assert.deepEqual(msParts(42), { n: "42", u: "ms" });
  assert.deepEqual(msParts(4.82), { n: "4.8", u: "ms" });
  assert.deepEqual(msParts(null), { n: "n/a", u: "" });
  assert.equal(tokens(131072), "131k");
  assert.equal(gb(0.42), "0.42");
  assert.equal(gb(450.2), "450");
  assert.deepEqual(loadBand(0.3), { from: "ok", to: "warn", t: 0.5 });
  assert.equal(loadBand(2).to, "full");
});

// ---------- adminstream.js ----------

function sseResponse(events, { status = 200, body = null } = {}) {
  if (status !== 200) return new Response(JSON.stringify(body ?? { error: { message: "nope" } }), { status });
  const enc = new TextEncoder();
  const stream = new ReadableStream({
    start(c) {
      for (const e of events) c.enqueue(enc.encode(`data: ${JSON.stringify(e)}\n\n`));
      c.close();
    },
  });
  return new Response(stream, { status: 200, headers: { "content-type": "text/event-stream" } });
}

test("readEvents sends the key as Bearer and never in the URL", async () => {
  const seen = [];
  globalThis.fetch = async (url, init) => {
    seen.push({ url, init });
    return sseResponse([{ a: 1 }, { a: 2 }]);
  };
  const got = [];
  for await (const v of readEvents("/v1/stats/stream?interval_ms=250", "sk-admin", undefined)) got.push(v);
  assert.deepEqual(got, [{ a: 1 }, { a: 2 }]);
  assert.equal(seen[0].init.headers.authorization, "Bearer sk-admin");
  assert.ok(!seen[0].url.includes("sk-admin"));
  // No key: no header at all.
  for await (const _ of readEvents("/v1/logs/stream", "", undefined));
  assert.equal(seen[1].init.headers.authorization, undefined);
});

test("readEvents turns a 403 into an AdminError with the server's message", async () => {
  globalThis.fetch = async () => sseResponse([], { status: 403, body: { error: { message: "start it with --admin-key" } } });
  await assert.rejects(
    (async () => {
      for await (const _ of readEvents("/v1/stats", "k", undefined));
    })(),
    (e) => e instanceof AdminError && e.status === 403 && e.needsKey && /--admin-key/.test(e.message),
  );
});

test("follow stops on 401/403 and retries other failures with a doubling backoff", async () => {
  globalThis.fetch = async () => sseResponse([], { status: 401 });
  const ctrl = new AbortController();
  const downs = [];
  await follow("/v1/stats/stream", { key: "", signal: ctrl.signal, onEvent: () => {}, onDown: (e, r) => downs.push([e.status, r]) });
  assert.deepEqual(downs, [[401, null]]);

  let calls = 0;
  globalThis.fetch = async () => {
    calls++;
    if (calls < 3) throw new TypeError("Failed to fetch");
    return sseResponse([{ n: 1 }]);
  };
  const waits = [];
  const events = [];
  let opens = 0;
  const ctrl2 = new AbortController();
  await follow("/v1/logs/stream", {
    key: "k",
    signal: ctrl2.signal,
    onOpen: () => opens++,
    onEvent: (v) => events.push(v),
    onDown: () => {},
    sleep: async (ms) => {
      waits.push(ms);
      if (waits.length === 3) ctrl2.abort(); // after the stream that worked ended
    },
  });
  assert.deepEqual(waits, [BACKOFF_START_MS, BACKOFF_START_MS * 2, BACKOFF_START_MS * 4]);
  assert.deepEqual(events, [{ n: 1 }]);
  assert.equal(opens, 1);
  assert.equal(nextBackoff(BACKOFF_MAX_MS), BACKOFF_MAX_MS);
});

// ---------- Rules for web/ ----------

test("only api.js and adminstream.js call fetch, and the dashboard puts no key in a URL", () => {
  for (const name of readdirSync(path.join(WEB, "js"))) {
    if (!name.endsWith(".js")) continue;
    const src = readFileSync(path.join(WEB, "js", name), "utf8");
    if (/\bfetch\(/.test(src)) assert.ok(["api.js", "adminstream.js"].includes(name), `${name} calls fetch`);
  }
  const dash = readFileSync(path.join(WEB, "js", "dashboard.js"), "utf8");
  assert.ok(!/[?&](key|api_key|token)=/.test(dash));
  // The key stays in sessionStorage, where it dies with the tab. The one thing the dashboard puts
  // in durable storage is the instant a Reset set, under its own name and with no secret in it.
  const durable = [...dash.matchAll(/localStorage\.setItem\(([^,)]+)/g)].map((m) => m[1].trim());
  assert.deepEqual(durable, ["CURSOR_STORE"], "localStorage holds the view cursor and nothing else");
  assert.ok(!/localStorage[^;]*\bkey\b/i.test(dash), "the admin key never reaches localStorage");
  const html = readFileSync(path.join(WEB, "index.html"), "utf8");
  assert.ok(html.includes('id="dashboard"') && html.includes('id="dashboard-button"'));
});

test("the slots card toggles in place between the tiles and the requests view", () => {
  const src = readFileSync(path.join(WEB, "js", "dashboard.js"), "utf8");
  assert.ok(src.includes('"Requests View"') && src.includes('"Slots View"'), "the button names the view it switches to");
  for (const gone of ["List View", "dv-scrim", "dv-page", "showRecent", "hideRecent", "renderRecent"]) {
    assert.ok(!src.includes(gone), `the drawer is gone (${gone})`);
  }
  assert.ok(src.includes('state === "queued"'), "the requests view shows the queued rows of the snapshot");
});

test("the finished list pages ten rows at a time, the pager on the Finished title row", () => {
  const src = readFileSync(path.join(WEB, "js", "dashboard.js"), "utf8");
  assert.ok(/const RECENT_PAGE = 10;/.test(src), "ten rows a page");
  assert.ok(src.includes("dv-rfin-nav"), "the pager sits on the Finished title row");
  assert.ok(src.includes("finishedPage = 0; // each visit starts at the newest page"), "toggling back starts at the newest page");
});

test("the header mounts through the filtering helper, so a missing args line draws nothing", () => {
  const src = readFileSync(path.join(WEB, "js", "dashboard.js"), "utf8");
  // replaceChildren() stringifies a null child: a server without the launch arguments used to
  // render a bare "null" under the header chips.
  assert.ok(!src.includes('slot("head").replaceChildren('), "the head goes through mount()");
  assert.match(src, /function mount\(el, \.\.\.children\)[\s\S]{0,200}c != null && c !== false/, "mount() drops the placeholders h drops");
});

test("the logs drawer is a right column that shrinks the page, and the toggle floats on the body", () => {
  const src = readFileSync(path.join(WEB, "js", "dashboard.js"), "utf8");
  assert.ok(src.includes('{ class: "dv-board" }'), "the cards get their own column");
  assert.ok(src.indexOf("logsDrawerEl = logsDrawer();") < src.indexOf("view.replaceChildren("), "the drawer is built with the view");
  // First child, so the column sits at the left of the cards rather than at their right.
  // Last child, so the column sits at the right of the cards: the page keeps its left edge.
  const last = /view\.replaceChildren\([\s\S]*?logsDrawerEl, *(?:\/\/[^\n]*)?\n\s*\);/.test(src);
  const notFirst = !/view\.replaceChildren\(\s*\n?\s*logsDrawerEl,/.test(src);
  assert.ok(last && notFirst, "the drawer is the view's last child");
  assert.ok(src.includes("document.body.append(logsFabEl)"), "the floating toggle is on the body, outside the size container");
  assert.ok(!/class: "dv-fab"[\s\S]{0,400}view\.querySelector/.test(src), "the toggle holds the drawer, not a query under the view");
  const css = readFileSync(path.join(WEB, "style.css"), "utf8");
  const at = css.indexOf(".dv-logs-drawer {");
  const drawer = css.slice(at, at + 900);
  assert.ok(at > 0 && !drawer.includes("position: fixed"), "the drawer does not float over the page");
  assert.ok(drawer.includes("position: sticky"), "it stays pinned while the page scrolls beside it");
  assert.ok(drawer.includes("border-left") && !drawer.includes("border-right"), "the seam faces the cards, on the drawer's left edge");
  // The fold is a class, not the hidden attribute: a display change snaps, and only a width
  // transition on both sides gives the drawer its slide in and out.
  assert.ok(src.includes('classList.toggle("closed", !logsOpen)'), "closing toggles a class instead of hiding the node");
  assert.ok(css.includes(".dv-logs-drawer.closed { width: 0; padding-inline: 0; border-left-width: 0; visibility: hidden; }") && css.includes("visibility 0.22s"), "the closed fold keeps the transition and drops out of the tab order");
  assert.ok(css.includes(".dv-logs-drawer:not(.closed)) .dv-fab"), "the toggle steps aside for the open panel");
});

test("every bar part gets a colour in both the bar and the legend", () => {
  const src = readFileSync(path.join(WEB, "js", "dashboard.js"), "utf8");
  const css = readFileSync(path.join(WEB, "style.css"), "utf8");
  // The tuples are [key, class, label]: the class drives .seg.<cls> in the bar and i.v-<cls> in the legend.
  const body = (name) => src.match(new RegExp(`const ${name} = \\[([\\s\\S]*?)\\];`))[1];
  const parts = (name) => [...body(name).matchAll(/"\w+", "(\w+)"/g)].map((m) => m[1]);
  const classes = [...new Set([...parts("VRAM_PARTS"), ...parts("RAM_PARTS")])];
  assert.ok(classes.length >= 6, `the parts were parsed: ${classes.join(",")}`);
  for (const cls of classes) {
    assert.ok(new RegExp(`& \\.seg\\.${cls} \\{ background:`).test(css) || css.includes(`.seg.${cls} { background:`), `the ${cls} segment is coloured`);
    assert.ok(css.includes(`i.v-${cls} {`), `the ${cls} legend swatch is coloured`);
  }
});

test("the y axis of a quiet series keeps quarter ticks instead of 0.3/0.5/0.8", () => {
  const src = readFileSync(path.join(WEB, "js", "dashboard.js"), "utf8");
  const helpers = new Function(
    `${src.match(/function niceTop\(v\)[\s\S]*?\n}/)[0]}\n${src.match(/const tickDigits[\s\S]*?\n\};\n/)[0]}${src.match(/const tickLabel[^\n]*\n/)[0]}return { niceTop, tickDigits, tickLabel };`,
  )();
  const axis = (max) => {
    const top = helpers.niceTop(max);
    const digits = helpers.tickDigits(top / 4);
    return [0, 1, 2, 3, 4].map((i) => helpers.tickLabel(top * (1 - i / 4), digits));
  };
  assert.deepEqual(axis(0.28), ["0.4", "0.3", "0.2", "0.1", "0.0"], "sub-1 GiB/s gets a 0.4 top");
  assert.deepEqual(axis(59), ["80", "60", "40", "20", "0"], "tok/s ticks stay whole");
  assert.deepEqual(axis(0), ["1.00", "0.75", "0.50", "0.25", "0.00"], "an empty chart still has a readable axis");
});

test("the two speed series share one card, one axis pair and one toggle", () => {
  const src = readFileSync(path.join(WEB, "js", "dashboard.js"), "utf8");
  const css = readFileSync(path.join(WEB, "style.css"), "utf8");
  // One merged card, mounted once, and no leftover per-series headline card.
  assert.ok(!src.includes("bigKpi"), "the per-series card helper is gone");
  assert.equal((src.match(/ratesKpi\(/g) || []).length, 2, "declared once, called once");
  const card = src.match(/function ratesKpi[\s\S]*?\n      chart\(/)[0];
  assert.ok(!/windowToggle\(\)[\s\S]*windowToggle\(\)/.test(card), "the card carries one 60 s / 10 min switch");
  // Both series go to the same chart id, and only prefill reads the right axis.
  const chartCall = src.match(/chart\(\s*"kpi-rate",\s*\[([\s\S]*?)\],\s*step,/)[1];
  const series = [...chartCall.matchAll(/\{ name: "(\w+)"([^}]*)\}/g)].map((m) => [m[1], m[2]]);
  assert.deepEqual(series.map(([n]) => n), ["decode", "prefill"], "decode then prefill, in one chart");
  assert.ok(!series[0][1].includes("axis"), "decode reads the left axis");
  assert.ok(series[1][1].includes('axis: "right"'), "prefill reads the right axis");
  // The right axis is only reserved when a series actually uses it, and both axes are labelled.
  const chartFn = src.match(/function chart\([\s\S]*?\n}/)[0];
  assert.ok(/rights\.length \? 46 : 8/.test(chartFn), "the right gutter exists only for a right axis");
  assert.ok(/class: `ylab right/.test(chartFn), "the right axis gets its own labels");
  assert.ok(/cy: scale\(x\)\(v\)/.test(chartFn), "the hover dot is scaled on its own axis");
  // Colours: the figure, the line and the axis label of a series are one colour.
  assert.ok(css.includes("& .fig.decode { --c: var(--dv-decode); }") && css.includes("& .fig.prefill { --c: var(--dv-prefill); }"), "each figure takes its series colour");
  assert.ok(css.includes("& .ylab.decode { fill: var(--dv-decode); }") && css.includes("& .ylab.prefill { fill: var(--dv-prefill); }"), "each axis label takes its series colour");
  assert.ok(css.includes("& .ylab.right { text-anchor: start; }"), "the right labels sit right of the plot");
  // The merged card spans the whole row; the two narrow cards share the row under it.
  const rates = css.slice(css.indexOf("&.rates {"), css.indexOf("&.rates {") + 400);
  assert.ok(rates.includes("grid-column: span 4"), "the merged card takes the whole row");
  assert.ok(rates.includes('grid-template-areas: "label toggle" "value chart"'), "the two figures share one number column");
});

test("a refill lands on its own stream, under a freeze, and over the live seconds it raced", async () => {
  const src = readFileSync(path.join(WEB, "js", "dashboard.js"), "utf8");
  // Run the page's own backfill() over stubs, with the state it really reads: the refill is a race
  // between a fetch and the stream it belongs to, against a freeze and against the snapshots that
  // arrive while it is in flight. The declarations are taken from the source, so the test follows
  // the page rather than a copy of it.
  const decl = (name) => src.match(new RegExp(`^let ${name} = [^\\n]*\\n`, "m"))[0];
  const bodyOf = (name) => src.match(new RegExp(`^const ${name} = [^\\n]*\\n`, "m"))[0];
  const build = ({ running = { signal: { id: "live" } }, body = { snapshots: [{ uptime_s: 10 }] }, gate = null, fail = 0 } = {}) => {
    const seen = [];
    let calls = 0;
    const dash = {
      snap: null,
      replay(s) {
        const tail = s?.[s.length - 1];
        this.snap = tail ? { uptime_s: tail.uptime_s } : null;
        seen.push(["replay", s]);
      },
      push(s) {
        this.snap = s;
        seen.push(["push", s.uptime_s]);
      },
    };
    // The refill's deadline is driven by hand, so the test says when the read has waited long
    // enough instead of sleeping for it, and can tell a cancelled timer from a fired one.
    const armed = [];
    let clears = 0;
    const page = new Function(
      "fetchJson", "running", "dash", "schedule", "dashboardKey", "setTimeout", "clearTimeout",
      `${bodyOf("REFILL_DEADLINE_MS")}${decl("paused")}${decl("liveHold")}${decl("liveOpen")}${decl("backfillSeq")}${bodyOf("refillIsMine")}` +
        `${src.match(/async function backfill\([\s\S]*?\n\}/)[0]}\nreturn { run: backfill, freeze: () => (paused = true), hold: () => liveHold, reopen: () => liveOpen++ };`,
    )(
      async () => {
        seen.push(["fetch"]);
        calls++;
        if (gate && calls === 1) await gate;
        if (fail === calls) throw new Error("history unavailable");
        return body;
      },
      running,
      dash,
      () => {},
      () => "k",
      (fn) => armed.push(fn),
      () => {
        clears++;
      },
    );
    return {
      run: page.run,
      freeze: page.freeze,
      hold: page.hold,
      reopen: page.reopen, // what the stats stream's onOpen does when a retry connects
      running,
      seen,
      expire: () => armed.forEach((fn) => fn()),
      armed: () => armed.length,
      cleared: () => clears,
    };
  };
  // Exactly how "Resume" calls it: no arguments, so the signal is the open stream's own.
  const resumed = build();
  await resumed.run();
  assert.deepEqual(resumed.seen, [["fetch"], ["replay", [{ uptime_s: 10 }]]], "the frozen minutes are replayed, not dropped as a closed stream");
  assert.equal(resumed.cleared(), 1, "a refill that answered takes its deadline back down");
  // A read that belongs to a stream the page has left behind draws nothing, and neither do the
  // live seconds it was holding.
  const stale = build();
  await stale.run("k", { id: "an older stream" });
  assert.deepEqual(stale.seen, [["fetch"]], "a read that finishes after its stream was replaced is not drawn");
  // Pause while the request is pending: the view stays frozen, and Resume asks for the interval.
  let open;
  const frozen = build({ gate: new Promise((r) => (open = r)) });
  const pending = frozen.run();
  await Promise.resolve();
  frozen.freeze();
  open();
  await pending;
  assert.deepEqual(frozen.seen, [["fetch"]], "a refill that found the view frozen leaves it frozen");
  // The stream keeps delivering while the ring is in flight. The ring keeps every route's
  // snapshots, so a second the ring already carries must not be pushed again - a rewind of the
  // estimator's clock reads as an engine restart and clears the charts - while a newer second has
  // to survive the replay rather than be painted over by it.
  const raced = build({ gate: new Promise((r) => (open = r)), body: { snapshots: [{ uptime_s: 10 }, { uptime_s: 11 }] } });
  const inflight = raced.run();
  await Promise.resolve();
  raced.hold()?.push({ uptime_s: 11 }, { uptime_s: 12.5 });
  open();
  await inflight;
  assert.deepEqual(
    raced.seen,
    [["fetch"], ["replay", [{ uptime_s: 10 }, { uptime_s: 11 }]], ["push", 12.5]],
    "the live second the ring never carried lands on top of the replay, and the one it carried does not",
  );
  // A history read that never answers must not stop the dashboard. The deadline is the release
  // valve: the seconds the stream had parked are drawn as ordinary live ones, the stream flows
  // again, and the reply that finally arrives finds its refill retired and draws nothing.
  assert.ok(/if \(liveHold\.length > LIVE_HOLD_MAX\) liveHold\.shift\(\);/.test(src), "a waiting refill cannot grow its buffer without limit");
  let openLater;
  const stalled = build({ gate: new Promise((r) => (openLater = r)), body: { snapshots: [{ uptime_s: 99 }] } });
  const waiting = stalled.run();
  await Promise.resolve();
  stalled.hold()?.push({ uptime_s: 20 }, { uptime_s: 21 });
  assert.equal(stalled.armed(), 1, "the refill armed a deadline");
  stalled.expire();
  assert.deepEqual(
    stalled.seen,
    [["fetch"], ["push", 20], ["push", 21]],
    "the deadline draws the buffered seconds instead of waiting on the ring",
  );
  assert.equal(stalled.hold(), null, "the stream is no longer parked, so the view keeps moving");
  openLater();
  await waiting;
  assert.deepEqual(stalled.seen, [["fetch"], ["push", 20], ["push", 21]], "a reply that lands after its deadline is dropped");
  // Two refills on one stream: the second is asked for while the first still waits, which is what a
  // Resume behind a slow ring does. The seconds the first was holding belong to the page, so they
  // move into the second - and a second read that fails must not take them down with the sequence
  // rule that retires the first.
  let openAgain;
  const overlapped = build({ gate: new Promise((r) => (openAgain = r)), fail: 2 });
  const slow = overlapped.run();
  await Promise.resolve();
  overlapped.hold()?.push({ uptime_s: 11 }); // the stream delivered while the first read waited
  assert.ok(Array.isArray(overlapped.hold()), "and the first refill is holding it");
  const failing = overlapped.run(); // a second read takes the view and the buffer over
  overlapped.hold()?.push({ uptime_s: 12 });
  await failing;
  assert.deepEqual(
    overlapped.seen.filter((s) => s[0] === "push").map((s) => s[1]),
    [11, 12],
    "a read that fails still delivers the seconds the page was holding, whichever refill collected them",
  );
  assert.equal(overlapped.seen.filter((s) => s[0] === "replay").length, 0, "and the read that failed drew nothing");
  openAgain();
  await slow;
  assert.deepEqual(
    overlapped.seen.filter((s) => s[0] === "push").map((s) => s[1]),
    [11, 12],
    "while the read it replaced stays silent, so no second is drawn twice",
  );
  // A stream that gets replaced while a refill is in flight leaves its parked seconds behind. They
  // belong to a connection the page has closed, and whose seconds the new stream's ring already
  // carries: inheriting them anyway paints them after the replayed tail, and an uptime that goes back
  // is what the estimator calls an engine restart. The retry keeps the page's own controller -
  // `follow` retries inside the signal it was handed - so the open, not the signal, is the only thing
  // that moved, and the wiring has to move with it.
  let openSwapped;
  const swapped = build({ gate: new Promise((r) => (openSwapped = r)), body: { snapshots: [{ uptime_s: 30 }] } });
  const orphaned = swapped.run();
  await Promise.resolve();
  swapped.hold()?.push({ uptime_s: 31 }); // parked under the stream that is about to close
  assert.ok(Array.isArray(swapped.hold()), "the closing stream is holding the second it delivered");
  const statsOpen = src.match(/onOpen: \(\) => \{[\s\S]*?\n    \},/)[0];
  assert.ok(
    /liveOpen\+\+;/.test(statsOpen) && /if \(\+\+statsOpens > 1\) backfill\(/.test(statsOpen),
    "the stats stream marks the open before it refills, so a reconnect's refill is not the closed connection's",
  );
  swapped.reopen(); // what that onOpen does when the retry connects, on the same controller
  await swapped.run(); // called the way the page calls it, so the signal is the new stream's own
  openSwapped();
  await orphaned;
  assert.deepEqual(
    swapped.seen.filter((s) => s[0] === "push"),
    [],
    "the closed stream's seconds are replayed by the new one, not repainted beside it",
  );
  // The same read on an open that never changed: the buffer moves to the newer refill, so the second
  // the page was holding still lands. It is the open that released it above, not the second read.
  const stayed = build({ gate: new Promise((r) => (openSwapped = r)), body: { snapshots: [{ uptime_s: 30 }] } });
  const stillMine = stayed.run();
  await Promise.resolve();
  stayed.hold()?.push({ uptime_s: 31 });
  await stayed.run();
  openSwapped();
  await stillMine;
  assert.deepEqual(
    stayed.seen.filter((s) => s[0] === "push").map((s) => s[1]),
    [31],
    "a refill behind another refill on one open still delivers the seconds they were holding",
  );
});

test("finishedByRequest orders by the engine's number, so rows keep their neighbours", () => {
  const row = (id, time_ms) => ({ id, time_ms });
  // Completion order is not id order: the deep #7 landed after #8..#10 admitted behind it.
  const arrived = [row(7, 7_000), row(8, 8_000), row(9, 9_000), row(10, 10_000)];
  assert.deepEqual(finishedByRequest(arrived).map((r) => r.id), [10, 9, 8, 7], "newest request first");
  assert.deepEqual(arrived.map((r) => r.id), [7, 8, 9, 10], "the caller's array is not reordered");
  // A row the server gave no number for (an older engine) holds the tail, and among themselves
  // unnumbered rows fall back to the line's own time.
  const mixed = [row(null, 5_000), row(3, 3_000), row(null, 6_000)];
  assert.deepEqual(finishedByRequest(mixed).map((r) => [r.id, r.time_ms]), [[3, 3000], [null, 6000], [null, 5000]]);
  // Equal or missing numbers cannot tie arbitrarily: the newest line wins.
  assert.deepEqual(finishedByRequest([row(4, 1_000), row(4, 2_000)]).map((r) => r.time_ms), [2000, 1000]);
});

test("the requests view and the TTFT tile name the request the numbers belong to", () => {
  const src = readFileSync(path.join(WEB, "js", "dashboard.js"), "utf8");
  assert.ok(/finishedByRequest\(dash\.finished\(\)\)/.test(src), "the finished list is ordered by request number");
  assert.ok(!/dash\.finished\(\)\.reverse\(\)/.test(src), "arrival order is no longer the display order");
  assert.match(src, /h\("span", \{\}, `\$\{t\.u\}\$\{label\}`\)/, "the TTFT value carries the request it measured");
  assert.match(src, /const label = latest == null \? " p50" : last\?\.id == null \? "" : ` #\$\{last\.id\}`;/, "a missing number shows nothing, a missing request says p50");
  assert.match(src, /`n=\$\{l\.ttft_samples\} · p50/, "the sub line says how many samples the quantiles hold");
});

test("a speed axis is scaled to the steady speed, and a clipped point says so", () => {
  const src = readFileSync(path.join(WEB, "js", "dashboard.js"), "utf8");
  const css = readFileSync(path.join(WEB, "style.css"), "utf8");
  // The axis top lives inside chart(); run its own topOf over stubs rather than restating it.
  const topOf = new Function(
    `${src.match(/function niceTop\(v\) \{[\s\S]*?\n\}/)[0]}
     ${src.match(/const topOf = \(list\) => \{[\s\S]*?\n {2}\};/)[0]}
     return topOf;`,
  )();
  // AC922 measured: seconds around 40 tok/s beside one 294 tok/s phase fluke (a decoder held for
  // hundredths of a second, divided by the whole second).
  const steady = Array.from({ length: 100 }, () => 40);
  const spike = [...steady, 294];
  assert.equal(topOf([{ data: spike, clip: true }]), 40, "a fluke cannot lift the axis to 400");
  assert.equal(topOf([{ data: spike }]), 400, "without clip the axis still fits every point");
  assert.equal(topOf([{ data: [...steady, 70], clip: true }]), 80, "a top within 2x p95 is not clipped");
  assert.equal(topOf([{ data: [null, 0], clip: true }]), 1, "an empty window keeps the old floor");
  // The points above the rail are drawn, clamped, and marked; the axis admits it with a "+".
  const chartFn = src.match(/function chart\([\s\S]*?\n\}/)[0];
  assert.match(chartFn, /Math\.min\(v \?\? 0, t\)/, "a clipped point is drawn on the rail, not outside the plot");
  assert.match(chartFn, /if \(x\.clip && v > limit\) ticks\.push\(at\)/, "the over-rail points are collected");
  assert.ok(chartFn.indexOf("for (const at of ticks)") > chartFn.indexOf("flush();"), "drawn after the line, so the area cannot bury them");
  assert.match(chartFn, /i === 0 && railL \? "\+" : ""/, "the top label carries a + when something is clipped");
  assert.match(css, /& \.clip\.decode \{ stroke: var\(--dv-decode\); \}/, "the mark is the series' colour");
  assert.match(css, /& \.clip\.prefill \{ stroke: var\(--dv-prefill\); \}/, "and so is the prefill one");
  assert.equal((src.match(/clip: true/g) || []).length, 2, "only the two speed series ask for it");
});
