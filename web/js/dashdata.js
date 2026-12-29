// The web dashboard's data (#1406): the same state as the terminal dashboard (`legion top`,
// src/dashboard/ui.rs) over the `/v1/stats` snapshots: rates between two snapshots, the prefill
// rate over the engine's prefill time, 10 s peaks and maxes since the page opened, ten minutes
// of one-second history, the log lines. No DOM here: tested by
// `node --test tests/web_dashboard.test.mjs`; dashboard.js draws it.

/** One finished request's wall time in seconds: engine seconds from admission, plus the
 *  queue the request waited before it (the engine's `seconds` starts at admission). */
export const wallSeconds = (r) =>
  r.seconds == null ? null : r.seconds + (r.queue_ms ?? 0) / 1e3;

/** One finished request's wall split in seconds: [name, seconds, css-class] for each phase
 *  present, as an upper bound per phase. `queue_ms` is the whole wait before admission and
 *  `hydrate_ms` (cold-tier revive) is its disk part, so revive comes out of queue; `seconds` is
 *  engine time from admission and `preempt_ms` (parked out of the batch) falls inside it, so
 *  preempt comes out of decode. A server that logs neither new field keeps the three-phase
 *  (queue/prefill/decode) split.
 *
 *  The engine publishes one `hydrate_ms` and one `preempt_ms` per request, not the part that fell
 *  in each interval: hydration also runs while a sequence is resumed, and preemption can park a
 *  sequence before its first token, inside `prefill_s`. Where that happens the subtracted part
 *  belongs to a neighbour, so this split over-attributes queue/prefill and the segments can sum to
 *  more than `wallSeconds()`. Splitting the two fields per interval is engine work; until it
 *  exists the bar is read as proportions of its own total, never as exact seconds. */
export function wallSplit(r) {
  const revive = r.hydrate_ms != null ? r.hydrate_ms / 1e3 : null;
  const preempt = r.preempt_ms != null ? r.preempt_ms / 1e3 : null;
  const queue = r.queue_ms == null ? null : Math.max(r.queue_ms / 1e3 - (revive ?? 0), 0);
  const decode =
    r.seconds != null && r.prefill_s != null
      ? Math.max(r.seconds - r.prefill_s - (preempt ?? 0), 0)
      : null;
  return [
    ["queue", queue, "q"],
    ["revive", revive, "r"],
    ["prefill", r.prefill_s ?? null, "p"],
    ["decode", decode, "d"],
    ["preempt", preempt, "x"],
  ].filter(([, v]) => v != null && v > 0);
}

/** A peak holds this long (seconds of server time). */
export const PEAK_HOLD_S = 10;
/** One-second history points kept: ten minutes. */
export const HISTORY = 600;
/** Log lines kept (the server's ring size). */
export const LOG_LINES = 2000;
/** Finished requests kept for the requests view. The server's log ring holds 2000 lines, and on
 *  AC922 production those measured 62 `request done` lines, so 60 rows come back whole after a
 *  reload; a deeper keep than the ring can supply would only draw a short list until the page had
 *  been open long enough to earn the rest. */
export const RECENT_KEEP = 60;
export const LEVELS = ["ERROR", "WARN", "INFO", "DEBUG", "TRACE"];

/** The engine's `request done` line into a row, or null. Fields arrive as `key=value` after
 *  the message (src/dashboard/logs.rs); values may be quoted. */
export function parseRequestDone(message) {
  if (!message.startsWith("request done")) return null;
  const f = {};
  for (const m of message.matchAll(/(\w+)=("[^"]*"|[^\s]+)/g)) f[m[1]] = m[2].replace(/^"|"$/g, "");
  const num = (k) => (f[k] === undefined || f[k] === "null" ? null : Number(f[k]));
  const prompt = num("prompt_tokens");
  if (prompt == null || !Number.isFinite(prompt)) return null;
  return {
    id: num("id"),
    prompt,
    cached: num("cached_tokens") ?? 0,
    generated: num("completion_tokens"),
    queue_ms: num("queue_ms"),
    // The part of `queue_ms` spent parked on cold-tier hydration uploads, and the milliseconds
    // spent preempted out of the batch (both absent from an engine that predates them).
    hydrate_ms: num("hydrate_ms"),
    preempt_ms: num("preempt_ms"),
    seconds: num("seconds"),
    prefill_s: num("prefill_seconds"),
    tg: num("decode_tok_s"),
    // The engine's own time to first token: queue before admission plus start-to-first-token
    // (its `prefill_seconds`), both in milliseconds.
    ttft_ms: num("queue_ms") == null || num("prefill_seconds") == null
      ? null
      : num("queue_ms") + num("prefill_seconds") * 1e3,
  };
}

/** The finished rows newest request first, for a table whose rows should keep their neighbours.
 *  Ordered by the engine's request number, not by the order the lines arrived: completion order is
 *  not id order (a deep prefill finishes long after the requests admitted behind it), which reads
 *  as the table jumping when nothing moved. Rows the engine gave no number for (an older server)
 *  hold the tail, newest first; equal or missing numbers fall back to the line's own time. */
export const finishedByRequest = (rows) =>
  [...rows].sort((a, b) => {
    if ((a.id == null) !== (b.id == null)) return a.id == null ? 1 : -1;
    if (a.id != null && a.id !== b.id) return b.id - a.id;
    return (b.time_ms ?? 0) - (a.time_ms ?? 0);
  });

/** A level's rank: 1 = ERROR ... 5 = TRACE. */
export function levelRank(level) {
  const i = { ERROR: 1, WARN: 2, WARNING: 2, INFO: 3, DEBUG: 4 }[String(level).toUpperCase()];
  return i ?? 5;
}

/** The maximum over the last PEAK_HOLD_S: a higher value takes over at once, a lower one once
 *  every higher sample is PEAK_HOLD_S old. One sample is kept per stamp, so a second that is
 *  revised corrects the peak along with the point the chart draws. */
export class Hold {
  q = []; // [at, v], oldest first, one entry per stamp
  /** The newest stamp the window has been told about. Samples are aged against this rather than
   *  against the stamp being added, which is what keeps a late revision out. */
  mark = -Infinity;

  /** Note `v` for stamp `now`, replacing whatever that stamp reported. A long step hands back a
   *  second the window may already have aged out; that second stays out, because a peak the view
   *  has moved on from must not be lifted back by a correction to history. */
  update(v, now) {
    this.mark = Math.max(this.mark, now);
    if (this.mark - now > PEAK_HOLD_S) return;
    this.q = this.q.filter(([t]) => t !== now && this.mark - t <= PEAK_HOLD_S);
    this.q.push([now, v]);
  }
  /** Drop what has aged out without adding a sample. A value that stopped arriving has to leave
   *  "last 10 s" as surely as one that was outdone, or a peak outlives the window it belongs to. */
  age(now) {
    this.mark = Math.max(this.mark, now);
    if (this.q.length) this.q = this.q.filter(([t]) => this.mark - t <= PEAK_HOLD_S);
  }
  get value() {
    let best = null;
    for (const [, v] of this.q) if (best === null || v > best) best = v;
    return best;
  }
}

const rate = (now, before, seconds) => (seconds <= 0 ? 0 : Math.max(now - before, 0) / seconds);

/** The instant a snapshot says its process began: its wall clock minus the life it claims. Two
 *  snapshots of one server agree on this to within the millisecond they were stamped - it is the
 *  same clock read twice - while a restart moves it by the whole of the old uptime. It is one of
 *  the two signals [`Dash::isFreshProcess`] needs: on its own it moves for a wall-clock step too,
 *  which is not a restart. */
const bootInstant = (s) => s.time_ms - s.uptime_s * 1e3;
/** How far two snapshots of one process may disagree about its start: stamping jitter, generously. */
const BOOT_SLACK_MS = 2000;

/** A GPU's key among every rank's: its rank and its NVML index. */
export const gpuKey = (g) => ((g.rank ?? 0) << 16) | g.index;

/** `seconds` the measured bytes were counted over, `legionSeconds` the steps' time for Legion's. */
function linkRate(cur, prev, seconds, legionSeconds) {
  const gb = (now, before) => {
    if (now == null) return null;
    if (before == null) return 0; // the link's first snapshot: no rate yet
    return rate(now, before, seconds) / 1e9;
  };
  const lrx = prev ? rate(cur.legion_rx_bytes, prev.legion_rx_bytes, legionSeconds) / 1e9 : 0;
  const ltx = prev ? rate(cur.legion_tx_bytes, prev.legion_tx_bytes, legionSeconds) / 1e9 : 0;
  return {
    tx: gb(cur.tx_bytes, prev?.tx_bytes),
    rx: gb(cur.rx_bytes, prev?.rx_bytes),
    legion: lrx + ltx,
    legionRx: lrx,
    legionTx: ltx,
  };
}

/** The rates from `prev` to `cur` (Rates::between in src/dashboard/snapshot.rs). */
export function ratesBetween(prev, cur) {
  const seconds = Math.max(cur.uptime_s - prev.uptime_s, 0);
  const e = cur.engine;
  const p = prev.engine;
  const dSteps = Math.max(e.spec.steps - p.spec.steps, 0);
  const hits = Math.max(e.expert_cache_hits - p.expert_cache_hits, 0);
  const misses = Math.max(e.expert_cache_misses - p.expert_cache_misses, 0);
  // The drafts put before the verifier and the accepts it gave, over this interval: the
  // acceptance rate is the number that says whether the draft head is paying for itself.
  // A position the previous snapshot did not have starts at its current count (no delta).
  const posDelta = (pick) => e.spec.by_position.reduce((s, x, i) => s + Math.max(x[pick] - (p.spec.by_position[i]?.[pick] ?? x[pick]), 0), 0);
  const dDrafted = posDelta(0);
  const dAccepts = posDelta(1);
  const streamed = (s) => s.prefill.experts_streamed + s.decode.experts_streamed + s.draft.experts_streamed;
  const stepS = (s) => s.prefill.seconds + s.decode.seconds + s.draft.seconds;
  const links = cur.gpus.map((g) => {
    const pg = prev.gpus.find((x) => gpuKey(x) === gpuKey(g));
    // The sampler runs on its own clock: between two snapshots it may have read the counters
    // twice or not at all.
    const sampled = g.sampled_s != null && pg?.sampled_s != null ? g.sampled_s - pg.sampled_s : seconds;
    const stepped = pg ? g.memory.legion_seconds - pg.memory.legion_seconds : 0;
    return g.links.map((l, i) => {
      const pl = pg?.links[i];
      return linkRate(l, pl && pl.kind === l.kind ? pl : null, sampled, stepped);
    });
  });
  const memory = cur.gpus.map((g) => {
    const pg = prev.gpus.find((x) => gpuKey(x) === gpuKey(g));
    const m = g.memory;
    const measured = m.gpm_dram_pct != null && m.peak_gb_s != null ? (m.gpm_dram_pct / 100) * m.peak_gb_s : null;
    let legion = 0;
    if (pg) {
      const dt = m.legion_seconds - pg.memory.legion_seconds;
      if (dt > 0) legion = Math.max(m.legion_bytes - pg.memory.legion_bytes, 0) / dt / 1e9;
    }
    return { measured, legion };
  });
  const conv = cur.engine.conv_tier
    ? (() => {
        // Rates::between's conv closure: the tier's first snapshot reports gauges, zero rates.
        const c = cur.engine.conv_tier;
        // With no earlier tier the current counters stand as their own baseline, so a lifetime
        // total never reads as one interval of traffic.
        const b = prev.engine.conv_tier ?? c;
        const dWalks = Math.max((c.walks ?? 0) - (b.walks ?? 0), 0);
        const dHit = Math.max((c.state_cache_hit ?? 0) - (b.state_cache_hit ?? 0), 0);
        const dMiss = Math.max((c.state_cache_miss ?? 0) - (b.state_cache_miss ?? 0), 0);
        const dBytes = Math.max((c.bytes_hydrated ?? 0) - (b.bytes_hydrated ?? 0), 0);
        return {
          hydrateBytesPerWalk: dWalks > 0 ? dBytes / dWalks : null,
          hydrateGbS: rate(c.bytes_hydrated, b.bytes_hydrated ?? 0, seconds) / 1e9,
          // The whole disk's kernel counters: what every writer put on the media, which is
          // what asks whether the tier's flush contends with the decode window. A null
          // counter means the tier has no good sample yet (Rates::between's None): the card
          // shows n/a rather than a rate, and the first good sample stands as its baseline.
          diskReadGbS: c.disk_read_bytes == null ? null : rate(c.disk_read_bytes, b.disk_read_bytes ?? c.disk_read_bytes, seconds) / 1e9,
          diskWriteGbS: c.disk_write_bytes == null ? null : rate(c.disk_write_bytes, b.disk_write_bytes ?? c.disk_write_bytes, seconds) / 1e9,
          stateCacheHitRate: dHit + dMiss > 0 ? dHit / (dHit + dMiss) : null,
          stateCacheGiB: (c.state_cache_bytes ?? 0) / 2 ** 30,
          capFrac: c.cap_bytes > 0 ? (c.held_bytes ?? 0) / c.cap_bytes : null,
          heldGiB: (c.held_bytes ?? 0) / 2 ** 30,
          capGiB: (c.cap_bytes ?? 0) / 2 ** 30,
        };
      })()
    : null;
  const dPhase = Math.max(e.steps - p.steps, 0);
  const stepUs = e.step_phases.map((ph) => {
    const before = p.step_phases.find((x) => x.name === ph.name)?.us ?? 0;
    return [ph.name, dPhase > 0 ? Math.max(ph.us - before, 0) / dPhase : 0];
  });
  return {
    seconds,
    prefillTokS: rate(e.prompt_tokens, p.prompt_tokens, seconds),
    decodeTokS: rate(e.generated_tokens, p.generated_tokens, seconds),
    acceptedPerStep: dSteps > 0 ? Math.max(e.spec.accepted - p.spec.accepted, 0) / dSteps : null,
    draftedPerStep: dSteps > 0 ? Math.max(e.spec.drafted - p.spec.drafted, 0) / dSteps : null,
    acceptRate: dDrafted > 0 ? Math.min(dAccepts / dDrafted, 1) : null,
    expertHitRate: hits + misses > 0 ? hits / (hits + misses) : null,
    expertStreamGbS: rate(streamed(e), streamed(p), stepS(e) - stepS(p)) / 1e9,
    links,
    network: cur.network ? linkRate(cur.network, prev.network, seconds, seconds) : null,
    memory,
    stepUs,
    conv,
  };
}

/** The rates to show at `cur`: ratesBetween, and where nothing new was counted since `prev` (no
 *  new hardware sample, no step ended) the `last` ones, those shown at `prev` (Rates::after). */
export function ratesAfter(last, prev, cur) {
  const r = ratesBetween(prev, cur);
  if (!last) return r;
  const running = cur.engine.running > 0;
  cur.gpus.forEach((g, gi) => {
    const pi = prev.gpus.findIndex((x) => gpuKey(x) === gpuKey(g));
    if (pi < 0) return;
    const pg = prev.gpus[pi];
    const sameSample = g.sampled_s != null && g.sampled_s === pg.sampled_s;
    const sameStep = running && g.memory.legion_seconds === pg.memory.legion_seconds;
    r.links[gi].forEach((l, i) => {
      const was = last.links[pi]?.[i];
      if (!was || pg.links[i]?.kind !== g.links[i].kind) return;
      if (sameSample) Object.assign(l, { tx: was.tx, rx: was.rx });
      if (sameStep) Object.assign(l, { legion: was.legion, legionRx: was.legionRx, legionTx: was.legionTx });
    });
    if (sameStep && last.memory[pi]) r.memory[gi].legion = last.memory[pi].legion;
  });
  const e = cur.engine;
  const p = prev.engine;
  const modelSteps = (s) => s.prefill.steps + s.decode.steps + s.draft.steps;
  if (running && modelSteps(e) === modelSteps(p)) r.expertStreamGbS = last.expertStreamGbS;
  if (running && e.spec.steps === p.spec.steps) {
    r.acceptedPerStep = last.acceptedPerStep;
    r.draftedPerStep = last.draftedPerStep;
    r.acceptRate = last.acceptRate;
  }
  if (e.steps === p.steps) r.stepUs = last.stepUs;
  return r;
}

/** The finished seconds behind the two throughput headlines. */
export const RATE_WINDOW = 10;

/** The fields a finished second carries: the tokens the engine counted in it, the seconds it
 *  charged for them, the wall time actually covered, and the part of that wall time a stream was
 *  decoding in — which is what the window adds up. */
const EMPTY = {
  prompt: 0,
  generated: 0,
  prefillS: 0,
  decodeS: 0,
  decodeWall: 0,
  accepted: 0,
  steps: 0,
  span: 0,
};

/** The wall clock a binned interval covers: what a phase's own seconds are a share of, and the
 *  divisor for a server that accounts no phase time. A second no snapshot reached still stands a
 *  second, so the note in the tooltip adds up to the window the point was drawn against. */
const wallOf = (b) => (b.span > 0 ? b.span : 1);

/** Tokens over the seconds they were measured against, or null when nothing landed. A phase that
 *  did not run has no rate: drawing it at 0 would be indistinguishable from running at zero
 *  speed, so it stays a gap in the line. */
export const rateOf = (tokens, seconds) => (tokens > 0 && seconds > 0 ? tokens / seconds : null);

/** The rate over finished seconds: all their tokens over all the seconds charged for them. Not
 *  a mean of the per-second figures (a second that did nothing would drag it down), and not a
 *  lookback over whatever intervals happened to be sampled. */
export const windowRate = (rows, tokField, divField) => {
  let tokens = 0;
  let seconds = 0;
  for (const r of rows) {
    tokens += r?.[tokField] ?? 0;
    seconds += r?.[divField] ?? 0;
  }
  return seconds > 0 ? tokens / seconds : null;
};

/** The rows in blocks of `n`, oldest first; the oldest block may be short. */
export const blocksOf = (rows, n) => {
  const out = [];
  for (let i = 0; i < rows.length; i += n) out.push(rows.slice(i, i + n));
  return out;
};

/** The same quotients the point and the headline are made of, written out: "182 tok / 0.43 s ·
 *  wall 1.00 s". The tokens and the seconds are the two sums the figure divides (so hovering a
 *  point reproduces it rather than offering a second opinion), and the note is the wall clock they
 *  sit in, which says how much of that span the phase held. A span with a divisor and no tokens is
 *  written out as `0 tok / 1.00 s` rather than dropped: the chart draws a real zero there (a stream
 *  held its slot and the engine brought it nothing), and a zero the reader can see has to be a zero
 *  the reader can check. Null only where nothing at all was measured, which is drawn as a gap. The
 *  note is dropped when it would only repeat the divisor. */
export const rateBasis = (rows, tokField, divField, noteField, noteLabel) => {
  const sum = (f) => rows.reduce((s, r) => s + (r?.[f] ?? 0), 0);
  const t = sum(tokField);
  const d = sum(divField);
  if (!(d > 0)) return null;
  const shown = (v) => (v < 10 ? v.toFixed(2) : v.toFixed(1));
  const note = noteField ? sum(noteField) : 0;
  const extra = note > 0 && Math.abs(note - d) > 0.005 ? ` · ${noteLabel} ${shown(note)} s` : "";
  return `${tokens(t)} tok / ${shown(d)} s${extra}`;
};

/** The longest step a point spreads across: work measured over a longer window than this lands
 *  whole in the second it was seen in. Engine steps here run to a few seconds; sixty covers them
 *  without smearing the 60 s view. */
export const MAX_STEP_WINDOW_S = 60;

/** What a second gathers while it is still open: the tokens and phase seconds spread into it,
 *  the wall time its intervals covered, and the part of that wall a stream was decoding in. */
const EMPTY_ACC = {
  prompt: 0,
  generated: 0,
  prefillS: 0,
  decodeS: 0,
  decodeWall: 0,
  accepted: 0,
  steps: 0,
  span: 0,
};

/** One row of history per wall-clock second, at the engine's own measurement.
 *
 *  Snapshots arrive every 250 ms, but a snapshot interval is not a second, and a step is not
 *  instant: a 6 s step hands its tokens to the one snapshot that saw it end, so bins keyed by
 *  arrival read as a spike between gaps. Here the work of an interval is spread backwards over
 *  the seconds its own phase time covered - X tokens over Y seconds put X/Y into every whole or
 *  partial second the step ran through - so a slow step draws as a plateau at its true rate. The
 *  spread reaches back into seconds already emitted, and those rows are revised in place: history
 *  and the charts hold the row objects, so a point can fill in after it was first drawn. A
 *  window or a peak is held at close time; a revised point keeps its rate (the step's seconds
 *  land where they ran, they do not change it), so nothing recomputes twice. */
export class SecondBins {
  /** The accumulator of the second being filled; null before the first snapshot. */
  bin = null;
  /** Every second still open to revision, keyed by its number, oldest pruned first. */
  secs = new Map();

  /** The counters a row is binned from. */
  static counters(s) {
    return {
      prompt: s.engine.prompt_tokens,
      generated: s.engine.generated_tokens,
      prefillS: s.engine.prefill.seconds,
      decodeS: s.engine.decode.seconds,
      accepted: s.engine.spec.accepted,
      steps: s.engine.spec.steps,
      // Sequences in the decode phase: the engine's own word on whether anything was decoding
      // during this interval, which is what tells an idle second apart from a slow one.
      decoding: s.engine.decoding,
    };
  }

  /** The accumulator of a second, created empty on first touch. */
  acc(sec) {
    let a = this.secs.get(sec);
    if (!a) {
      a = { sec, ...EMPTY_ACC, row: null };
      this.secs.set(sec, a);
    }
    return a;
  }

  /** Where the work an interval measured belongs. `sec` of phase time says the work took
   *  [end-sec, end]; tokens go to each second that window touches, split by the share each
   *  second holds, and the same seconds join the phase. With no phase time accounted (an older
   *  server, or tokens released as the last stream closed) the interval itself is the window and
   *  only the tokens move; the row then falls back to wall time as its divisor.
   *
   *  The spread is capped at MAX_STEP_WINDOW_S so one absurd window cannot build thousands of
   *  bins, and `floorSec` drops the seconds below the kept history altogether, but neither bound
   *  touches the shares: the phase time the engine charged is handed out in full, and every second
   *  that does get a bin holds the share of the interval it really covers. A 120 s prefill of
   *  1,200 tokens is 10 tok/s whether the line spans all 120 seconds or, capped, 60 of them. */
  place(tokField, secField, tok, sec, start, end, floorSec = -Infinity) {
    if (!(tok > 0) && !(sec > 0)) return;
    const charged = sec; // what the rate divides by, never shortened by the cap below
    if (sec > MAX_STEP_WINDOW_S) sec = MAX_STEP_WINDOW_S; // an absurd window still lands bounded
    let from = end;
    let to = end;
    if (sec > 0) {
      from = end - sec;
    } else if (tok > 0) {
      from = Math.min(start, end);
      to = end;
      // Nothing was charged for this work, so the interval is the reader's cadence rather than the
      // engine's account. Past the cap it says tokens appeared somewhere in a stretch this page
      // cannot place - a stalled or reconnected stream, with the server's ring covering those
      // seconds anyway - and the honest row is a gap, not a guess smeared across the window.
      if (to - from > MAX_STEP_WINDOW_S) return;
    }
    const width = to - from;
    const first = Math.max(Math.floor(from), Math.floor(floorSec)); // below this, nothing is drawn
    // The charged seconds ride the same shares, scaled back up to the interval they were measured
    // over, so the bins add up to `charged` rather than to the capped width.
    const secScale = charged > 0 && width > 0 ? charged / width : 0;
    let placed = 0;
    if (width > 0) {
      for (let s = first; s <= Math.floor(to); s++) {
        const ov = Math.min(to, s + 1) - Math.max(from, s);
        if (ov <= 0) continue;
        const a = this.acc(s);
        a[tokField] += (tok * ov) / width; // the interval's own share: no bin is inflated by the bounds
        if (charged > 0) a[secField] += ov * secScale;
        placed += ov;
        this.touch(a);
      }
    }
    if (placed <= 0 && Math.floor(end) >= Math.floor(floorSec)) {
      // A zero-length interval still counts: whatever was measured lands in its ending second.
      const a = this.acc(Math.floor(end));
      if (tok > 0) a[tokField] += tok;
      if (charged > 0) a[secField] += charged;
    }
  }

  /** Note that this update put work into a second, so the close pass below can redraw its row
   *  if the point was already drawn - the revision lands in place, not as a new row. */
  touch(a) {
    this.touched.push(a);
  }

  /** The wall time an interval covered, spread over the seconds it covered: the row's fallback
   *  divisor and the decode share have to follow the same clock the tokens were spread by.
   *  `floorSec` is the oldest second the view can still draw: a reader that was away for hours
   *  crosses seconds nothing will ever show, and work spent on them is work for the trash. */
  wall(start, end, decoding, floorSec = -Infinity) {
    const from = Math.max(Math.min(start, end), floorSec);
    const to = end;
    for (let s = Math.floor(from); s <= Math.floor(to); s++) {
      const ov = Math.min(to, s + 1) - Math.max(from, s);
      if (ov <= 0) continue;
      const a = this.acc(s);
      a.span += ov;
      if (decoding) a.decodeWall += ov;
      this.touch(a);
    }
  }

  /** `cur` follows `prev`. Everything the two snapshots differ by is placed where its own time
   *  says it ran, then every second the snapshot crossed closes into a row - the one just
   *  filled, plus one row each for the seconds no snapshot reached, so the x axis keeps exactly
   *  one point per second and a second without work has no rate rather than a zero. */
  update(prev, cur) {
    const c = SecondBins.counters(cur);
    const p = SecondBins.counters(prev);
    if (!this.bin) this.bin = this.acc(Math.floor(prev.uptime_s));
    this.touched = [];
    // The oldest second the kept history can still reach: everything the interval crossed below
    // it is skipped rather than built and trimmed away a line later.
    const floorSec = Math.floor(cur.uptime_s) - HISTORY;
    // The wall clock with a stream decoding in it, held at either end of the interval: TG is
    // divided by this. Reading a prompt next door belongs in the denominator (it really did hold
    // the tokens back) while the idling after the last stream closed does not (it is a gap in the
    // line, not a slowdown), which is what a bare wall clock gets both ways round.
    this.wall(prev.uptime_s, cur.uptime_s, c.decoding > 0 || p.decoding > 0, floorSec);
    const b = this.bin;
    b.accepted += Math.max(c.accepted - p.accepted, 0);
    b.steps += Math.max(c.steps - p.steps, 0);
    this.place("prompt", "prefillS", Math.max(c.prompt - p.prompt, 0), Math.max(c.prefillS - p.prefillS, 0), prev.uptime_s, cur.uptime_s, floorSec);
    this.place("generated", "decodeS", Math.max(c.generated - p.generated, 0), Math.max(c.decodeS - p.decodeS, 0), prev.uptime_s, cur.uptime_s, floorSec);
    const sec = Math.floor(cur.uptime_s);
    const closed = [];
    const closedRows = new Set(); // identity, so the revision pass is not a scan per touch
    // The wall clock at the end of a second: this snapshot's own time walked back to the
    // boundary. A row read out of the server's history ring carries the same stamp as one watched
    // live, which is what lets a Reset cut the view without cutting the data behind it.
    const atMs = (s) => cur.time_ms - (cur.uptime_s - (s + 1)) * 1e3;
    if (sec !== b.sec) {
      for (let s = Math.max(b.sec, floorSec); s < sec; s++) {
        const row = this.finish(s, atMs(s));
        closed.push(row);
        closedRows.add(row);
      }
      this.bin = this.acc(sec);
      const cutoff = sec - MAX_STEP_WINDOW_S - 2; // nothing spreads back past the cap, so older seconds can go
      if (this.secs.size > 128) {
        for (const s of this.secs.keys()) if (s < cutoff) this.secs.delete(s);
      }
    }
    const revised = [];
    for (const a of this.touched) if (a.row && !closedRows.has(a.row)) revised.push(this.finish(a.sec, atMs(a.sec)));
    this.touched = [];
    return { closed, revised };
  }

  /** Close a second: draw its row, or redraw a finished one in place after a late spread. `t` is
   *  the end of that second in unix milliseconds, `sec` the server second it covers - both ride
   *  along so the view can say when a point is, whatever cadence produced it. */
  finish(sec, t) {
    const a = this.acc(sec);
    const values = { ...this.row(a), sec, t: Math.round(t) };
    if (!a.row) {
      a.row = values;
    } else {
      Object.assign(a.row, values);
    }
    return a.row;
  }

  /** A finished second: the rates to draw, and what the window figures add up.
   *
   *  Both phases divide their tokens by the seconds the engine **charged for them**, as the
   *  terminal reports it (`src/dashboard/ui.rs`) - the same account for both, and the only one
   *  that follows the tokens when a step's window is not the interval it was seen in. A step
   *  spread backwards through idle seconds keeps its rate either way, because the spread puts the
   *  tokens and the charged seconds in the same rows and in the same ratio.
   *
   *  The wall clock a stream was decoding in (`decodeWall`) is the divisor for a row the engine
   *  charged nothing for but says was decoding - a second that ran at nothing, which the window
   *  has to feel as slow rather than as absent - and where nothing at all is accounted, the row's
   *  own wall time stands in. Both bounds are never less than the second the row is drawn
   *  against: a lower bound on the speed rather than a faster guess. A row whose divisor is 0
   *  produced nothing and carries no rate.
   *
   *  The charged seconds come first because the wall clock cannot answer for them: `place` bounds
   *  a step wider than [`MAX_STEP_WINDOW_S`] to the seconds it can draw and hands the charged
   *  seconds out over those, scaled, while the wall clock of the interval keeps a second per row.
   *  Dividing by the shorter of the two would report the tokens as running at the cap's ratio -
   *  900 tokens over a 90 s decode read as 15 tok/s in a 60 s window instead of the 10 they ran
   *  at, and lift the max with it. */
  row(a) {
    const wall = wallOf(a);
    // The seconds each phase was charged with, which a window adds up whether or not the row it
    // came from produced tokens: a second that decoded at nothing while a stream held its slot is
    // slow, not absent, and the window has to feel it. Where the engine accounts no phase seconds
    // (an older server), the row's wall clock stands in - but only on a row that produced tokens,
    // because nothing there tells an idle second from a slow one.
    const pfDiv = a.prefillS > 0 ? a.prefillS : a.prompt > 0 ? wall : 0;
    const decDiv = a.decodeS > 0 ? a.decodeS : a.decodeWall > 0 ? a.decodeWall : a.generated > 0 ? wall : 0;
    return {
      prefill: rateOf(a.prompt, pfDiv),
      decode: rateOf(a.generated, decDiv),
      accepted: a.steps > 0 ? a.accepted / a.steps : null,
      prefillTokens: a.prompt,
      prefillDiv: pfDiv,
      decodeTokens: a.generated,
      decodeDiv: decDiv,
      // The wall clock the phase seconds sat in: the share of the second each phase really held,
      // which the tooltip shows instead of letting a window average it away.
      span: wall,
      decodeS: a.decodeS,
      prefillS: a.prefillS,
    };
  }

  /** A restart or a "Reset": every second starts over, not the maxes. */
  reset() {
    this.bin = null;
    this.secs.clear();
    this.touched = [];
  }

  /** The `of` ("prefill" / "decode") rate over the last `n` finished rows. */
  static window(rows, of, n = RATE_WINDOW) {
    return of === "prefill" ? windowRate(rows.slice(-n), "prefillTokens", "prefillDiv") : windowRate(rows.slice(-n), "decodeTokens", "decodeDiv");
  }
}

const KIND = {
  pcie: "PCIe",
  nvlink_cpu: "NVLink CPU",
  nvlink_peer: "NVLink peer",
  c2c: "C2C",
  network: "TP net",
};
export const kindLabel = (k) => KIND[k] ?? k;
export const gpuLabel = (g) => (g.rank > 0 ? `r${g.rank} GPU${g.index}` : `GPU${g.index}`);
/** The GPU table's first cell: `1:0` for rank 1's GPU 0. */
export const gpuCell = (g) => (g.rank > 0 ? `${g.rank}:${g.index}` : String(g.index));

/** The dashboard's state: one per page, fed by the two streams. */
export class Dash {
  snap = null;
  rates = null;
  /** The seconds of history: what the engine measured inside each of them (SecondBins). */
  bins = new SecondBins();
  history = [];
  peaks = new Map();
  maxes = new Map();
  logs = [];
  /** Finished requests (`request done` lines), oldest first. */
  recent = [];
  /** The view's start, in unix milliseconds: what "Reset" sets and the browser remembers, so a
   *  reload comes back to the same cleared view. It hides points, it deletes nothing - the
   *  server's history ring and these rows stay, and 0 means "show everything I have". */
  cursorMs = 0;
  /** The wall clock of the newest snapshot pushed, so a backfilled sample knows whether it
   *  predates the cursor before the maxes and peaks count it. */
  nowMs = 0;
  /** The latest per-GPU bandwidth sample, keyed for the history rows: `mem` by gpuKey,
   *  `lk` by `gpuKey:linkIndex` (plus `network` for the TP net). A remote rank's link with
   *  no hardware counter samples `null` rather than Legion's zeros: the rank attributes no
   *  model bytes to it, so a line there would be the same false floor the gauges avoid. */
  /** `disk` holds the cold tier's whole-device read/write rates, for the conv card's lines. */
  sample = { mem: {}, lk: {}, disk: {} };
  /** The newest finished request's own TTFT (ms) and its log time: the
   *  headline shows it as the "latest" against the window's p50/p95. */
  lastDone = null;
  /** Which process the view's numbers belong to: the start instant its snapshots report, and the
   *  longest life any of them claimed. Kept apart from `snap`, which both a Resume and a replay
   *  drop to rebuild the rate baseline: identity outlives the baseline, and a restart test reading
   *  `snap` goes blind at the moment the page asks for a refill. */
  serverBoot = null;
  serverUp = 0;

  /** Whether `snap` came from a process other than the one the view has been watching. Two signals,
   *  and neither alone is a restart: the start instant moves when the server restarts *and* when its
   *  wall clock is stepped, while the uptime goes back on a restart *and* when a history ring merely
   *  trails the live tail the page already holds. So it has to be the pair, and the start has to have
   *  moved *forward*: a new process begins after the one it replaced, which no adjustment of the wall
   *  clock can do - a step backwards moves the inferred start backwards, and a ring that straddles a
   *  step forwards hands the view entries from before it, whose start is the older one. Either signal
   *  on its own keeps the same server's numbers. */
  isFreshProcess(snap) {
    if (snap.uptime_s >= this.serverUp) return false; // a life this long has already been reported
    // A snapshot with no wall clock to compare has only its rollback to speak for it, which is the
    // whole of the old test and stands on its own: no clock, no second signal to demand.
    if (this.serverBoot === null) return true;
    return bootInstant(snap) - this.serverBoot > BOOT_SLACK_MS;
  }

  /** A new snapshot. A server restart clears rates, history and peaks, not the maxes, and the
   *  request rows of the process that died ([`Dash::isFreshProcess`]). */
  push(snap) {
    const boot = bootInstant(snap);
    if (this.isFreshProcess(snap)) {
      this.history = [];
      this.peaks.clear();
      this.snap = null;
      this.rates = null;
      this.bins.reset();
      this.sample = { mem: {}, lk: {}, disk: {} };
      // The watermark is the accepted process's, not the view's whole life: a new server starts at
      // uptime zero and grows from there, and holding the old process's long life over it reads the
      // next few seconds of the replacement as another rollback, and then as another restart.
      this.serverUp = 0;
      if (snap.time_ms) {
        // Which rows belong to the dead process is a question of when they were logged, not of when
        // they arrived: the logs stream refills from the new server's ring before the stats ring
        // does, so its completions are already here when the restart is noticed. A request the new
        // server logged was logged after this process began; one the old server logged was logged
        // before it stopped, which the start instant puts on the other side of the same line.
        this.recent = this.recent.filter((r) => r.time_ms >= boot);
        if (this.lastDone && this.lastDone.time_ms < boot) this.lastDone = null;
      } else {
        // No clock to attribute them by, so nothing can be told from the dead process.
        this.recent = [];
        this.lastDone = null;
      }
    }
    // A start instant that moved without any shorter life behind it is the clock, not the server:
    // the view follows the clock, so the step is not read as a restart again in every snapshot
    // afterwards.
    if (snap.time_ms && (this.serverBoot === null || Math.abs(boot - this.serverBoot) > BOOT_SLACK_MS)) {
      this.serverBoot = boot;
    }
    if (snap.uptime_s > this.serverUp) this.serverUp = snap.uptime_s;
    const now = snap.uptime_s;
    this.nowMs = snap.time_ms || 0;
    if (this.snap) {
      const r = ratesAfter(this.rates, this.snap, snap);
      snap.gpus.forEach((g, gi) => {
        r.links[gi].forEach((l, i) => {
          this.hold(`rx:${gpuKey(g)}:${i}`, l.rx, now);
          this.hold(`tx:${gpuKey(g)}:${i}`, l.tx, now);
          // Legion's own bytes stand only on rank 0 and never on peer copies - the same
          // bound the link gauges draw with, so a remote GPU without hardware counters
          // reads as a gap in the history instead of a real zero line.
          const legion = g.rank > 0 || g.links[i].kind === "nvlink_peer" ? null : l.legion;
          this.hold(`legion:${gpuKey(g)}:${i}`, legion, now);
          this.sample.lk[`${gpuKey(g)}:${i}`] =
            l.rx == null && l.tx == null ? legion : (l.rx ?? 0) + (l.tx ?? 0);
        });
        this.hold(`memMeasured:${gpuKey(g)}`, r.memory[gi].measured, now);
        this.hold(`memLegion:${gpuKey(g)}`, r.memory[gi].legion, now);
        this.sample.mem[gpuKey(g)] = r.memory[gi].measured ?? r.memory[gi].legion;
      });
      if (r.network) {
        this.hold("netRx", r.network.legionRx, now);
        this.hold("netTx", r.network.legionTx, now);
        this.sample.lk.network = (r.network.legionRx ?? 0) + (r.network.legionTx ?? 0);
      }
      // The tier's whole-disk counters join the sampled series so the card can draw them as
      // history lines; a tier with no good sample yet holds nulls (a gap, not a zero).
      if (r.conv) {
        this.hold("diskRead", r.conv.diskReadGbS, now);
        this.hold("diskWrite", r.conv.diskWriteGbS, now);
        this.sample.disk = { read: r.conv.diskReadGbS, write: r.conv.diskWriteGbS };
      }
      this.rates = r;
    }
    for (const g of snap.gpus) {
      this.hold(`sm:${gpuKey(g)}`, g.sm_busy_pct, now);
      this.hold(`power:${gpuKey(g)}`, g.power_w, now);
    }
    if (this.snap) {
      // Every second the engine has finished since the last snapshot becomes one row: the rates
      // in it are what it measured inside that second, so the chart, the 10 s peaks and the
      // headline window all read the same numbers instead of two different estimators.
      const { closed, revised } = this.bins.update(this.snap, snap);
      for (const row of closed) {
        row.mem = { ...this.sample.mem };
        row.lk = { ...this.sample.lk };
        row.disk = { ...this.sample.disk };
        // A row is counted at its own time, not at the snapshot that happened to close it: one
        // snapshot can close seconds on both sides of the Reset cursor, and a peak belongs to the
        // second it measures. A row with no rate still ages the peak window.
        this.hold("prefill", row.prefill, row.sec + 1, row.t);
        this.hold("decode", row.decode, row.sec + 1, row.t);
        this.history.push(row);
      }
      // A long step revises seconds the history already drew: put the redrawn row back where it
      // sits - one second keeps one point - rather than appending a second copy of it. The revised
      // rate joins the peak and the max as well, so neither sits under a point the chart shows.
      for (const row of revised) {
        const at = this.history.lastIndexOf(row);
        if (at >= 0) this.history[at] = row;
        this.hold("prefill", row.prefill, row.sec + 1, row.t);
        this.hold("decode", row.decode, row.sec + 1, row.t);
      }
      if (this.history.length > HISTORY) this.history.splice(0, this.history.length - HISTORY);
    }
    this.snap = snap;
  }

  /** Note one sample for the peak and the max. `now` is the server time the sample belongs to (the
   *  peak window is server time), `atMs` the unix instant it belongs to (the Reset boundary is
   *  unix time) - for a history row those are the row's own second, not the closing snapshot's. */
  hold(of, v, now, atMs = this.nowMs) {
    const peak = this.peaks.get(of);
    if (v == null || !Number.isFinite(v)) {
      // No sample this second: the window still moves, so a peak that stopped being refreshed
      // leaves "last 10 s" instead of sitting there indefinitely.
      peak?.age(now);
      return;
    }
    // A sample from before the view's start is drawn but not counted: "Max" and the 10 s peaks
    // belong to the view, so a reload must not lift them back over a Reset.
    if (this.cursorMs && atMs && atMs < this.cursorMs) return;
    if (!this.peaks.has(of)) this.peaks.set(of, new Hold());
    this.peaks.get(of).update(v, now);
    this.maxes.set(of, Math.max(this.maxes.get(of) ?? v, v));
  }

  /** The seconds the view draws: everything at or after the Reset cursor, oldest first. The rows
   *  behind it stay whole - the server keeps ten minutes of them and this page keeps what it
   *  pulled - so a Reset is a window onto the data, not a delete. */
  rows() {
    return this.cursorMs ? this.history.filter((r) => r.t >= this.cursorMs) : this.history;
  }

  /** `of`'s peak over the last 10 s; null before its first value. */
  peak(of) {
    return this.peaks.get(of)?.value ?? null;
  }

  /** `of`'s highest value since the page opened or "Reset max"; it never decays. */
  max(of) {
    return this.maxes.get(of) ?? null;
  }

  /** Generated tokens per second over the last RATE_WINDOW finished seconds, measured as the
   *  engine measured them; null when none of those seconds decoded anything. */
  decodeRate() {
    return SecondBins.window(this.rows(), "decode");
  }

  /** Prompt tokens per second over the same window, over the seconds spent prefilling. */
  prefillRate() {
    return SecondBins.window(this.rows(), "prefill");
  }

  /** `of` ("prefill" / "decode") as chart points: one per finished second in the 60 s view, one
   *  per block of ten in the 10-minute view, each carrying the tokens, the seconds it was
   *  measured from and the other clock of the same span. Both views divide the same two
   *  quantities, so switching the window changes the span and never the meaning of the number. */
  throughput(of, window = "minute") {
    const dec = of !== "prefill";
    const tok = dec ? "decodeTokens" : "prefillTokens";
    const div = dec ? "decodeDiv" : "prefillDiv";
    // Both divide by the seconds the phase was charged with, so the note is always the wall clock
    // those seconds sat in: the share of the second the phase held is on the tooltip.
    const note = "span";
    const label = "wall";
    const seen = this.rows();
    const rows = window === "ten" ? blocksOf(seen, 10) : seen.slice(-60).map((r) => [r]);
    return rows.map((g) => ({ value: windowRate(g, tok, div), basis: rateBasis(g, tok, div, note, label) }));
  }

  resetMax() {
    this.maxes.clear();
  }

  /** "Reset": the view starts at `atMs` (unix milliseconds, now without). Nothing is thrown away:
   *  the server keeps its ring and this page keeps its rows, the log lines and the finished
   *  requests - the axis simply begins now, so the panels refill from this moment. The maxes and
   *  10 s peaks start over with the view; the cursor itself is the browser's to remember. */
  reset(atMs = Date.now()) {
    this.cursorMs = atMs;
    this.resetMax();
    this.peaks.clear();
  }

  /** Rebuild the charts from the server's kept snapshots (`GET /v1/stats/history`, oldest
   *  first): the seconds this page missed while it was closed, frozen on Pause, or between
   *  connections. The rows come out of the same per-second estimator the live stream feeds - one
   *  estimator, one set of numbers - but the ring keeps its snapshots by age and count, so a
   *  replayed interval can have lost the intermediate snapshots that decided a denominator: a
   *  backfilled second is the same measurement in kind, and can differ slightly in value. The
   *  view's cursor is kept: what it hides stays hidden.
   *
  *  A replay that ends on a different process than the one the page was watching is a restart, and
  *  the old process's request timing goes with it. `push` decides that for each snapshot it is fed:
  *  the identity it compares against lives beside `snap` rather than inside it, which is what lets a
  *  replay - and a Resume, which likewise starts from no baseline at all - still see the two eras. */
  replay(snaps) {
    this.history = [];
    this.peaks.clear();
    // The maxima are the view's, not the ring's: a replay of the minutes the server kept must not
    // forget a peak that has already aged out of it. Only an explicit Reset starts them over.
    this.snap = null;
    this.rates = null;
    this.bins.reset();
    this.sample = { mem: {}, lk: {}, disk: {} };
    for (const s of snaps ?? []) this.push(s);
  }

  /** Paused and resumed: rates after a pause span it, so they start over. */
  restart() {
    this.snap = null;
    this.rates = null;
    this.bins.reset();
    this.sample = { mem: {}, lk: {}, disk: {} };
  }

  /** The last 60 s and the last 10 min (10-second means) of `f` over the history. The Reset
   *  cursor cuts the same window here as in the throughput charts, so no panel draws points the
   *  view says it does not have. */
  series(f) {
    const all = this.rows().map(f);
    const minute = all.slice(-60);
    const ten = blocksOf(this.rows(), 10).map((block) => {
      const c = block.map(f).filter((v) => v != null);
      return c.length ? c.reduce((s, v) => s + v, 0) / c.length : null;
    });
    return { minute, ten };
  }

  /** Why the hardware panels are empty, or null. */
  hwMissing() {
    const s = this.snap;
    if (!s) return null;
    if (!s.hw.sampling) return `hardware counters n/a: ${s.hw.reason ?? "not started"}`;
    return s.gpus.length === 0 ? "no GPU sampled" : null;
  }

  /** Every link gauge, in the snapshot's order; TP net between rank 0's GPUs and the others'. */
  links() {
    const s = this.snap;
    if (!s) return [];
    const out = [];
    let network = s.network;
    s.gpus.forEach((g, gi) => {
      if (g.rank > 0 && network) {
        out.push(this.networkGauge(network, s));
        network = null;
      }
      g.links.forEach((l, i) => {
        const r = this.rates?.links[gi]?.[i];
        const measured = l.tx_bytes != null || l.rx_bytes != null;
        const k = gpuKey(g);
        out.push({
          kind: l.kind,
          key: `${k}:${i}`,
          name: `${gpuLabel(g)} ${kindLabel(l.kind)}`,
          fullScale: l.full_scale_gb_s,
          rx: measured ? (r?.rx ?? 0) : null,
          tx: measured ? (r?.tx ?? 0) : null,
          // Peer copies are not in Legion's model bytes; other ranks' bytes are not counted.
          legion: l.kind !== "nvlink_peer" && !(g.rank > 0) ? (r?.legion ?? 0) : null,
          rxPeak: this.peak(`rx:${k}:${i}`),
          txPeak: this.peak(`tx:${k}:${i}`),
          legionPeak: this.peak(`legion:${k}:${i}`),
          rxMax: this.max(`rx:${k}:${i}`),
          txMax: this.max(`tx:${k}:${i}`),
          legionMax: this.max(`legion:${k}:${i}`),
          why: measured ? null : l.kind === "c2c" ? "no C2C counter" : "no NVML counter",
          detail: l.detail || null,
        });
      });
    });
    if (network) out.push(this.networkGauge(network, s));
    return out;
  }

  networkGauge(n, s) {
    const r = this.rates?.network;
    const ranks = s.ranks.length > 1 ? ` r0-r${s.ranks.length - 1}` : "";
    return {
      kind: "network",
      key: "network",
      name: `TP net${ranks}`,
      fullScale: n.full_scale_gb_s,
      // No NIC counter: Legion's own frames each way.
      rx: r?.legionRx ?? 0,
      tx: r?.legionTx ?? 0,
      legion: r?.legion ?? 0,
      rxPeak: this.peak("netRx"),
      txPeak: this.peak("netTx"),
      legionPeak: null,
      rxMax: this.max("netRx"),
      txMax: this.max("netTx"),
      legionMax: null,
      why: null,
      detail: n.detail || null,
    };
  }

  /** The memory dials: GPUs with GPM, or rank 0's unified memory (Legion's bytes). */
  memoryDials() {
    const s = this.snap;
    if (!s) return [];
    const out = [];
    s.gpus.forEach((g, gi) => {
      const m = g.memory;
      const gpm = m.gpm_dram_pct != null;
      // Every local GPU gets a dial: measured with GPM, else an estimate from Legion's bytes.
      if (g.rank > 0 && !gpm) return;
      const mr = this.rates?.memory[gi];
      const of = `${gpm ? "memMeasured" : "memLegion"}:${gpuKey(g)}`;
      out.push({
        key: gpuKey(g),
        title: gpuLabel(g),
        gpm,
        unified: !!g.unified,
        busyPct: g.mem_busy_pct ?? null,
        name: g.name ?? "",
        fullScale: m.peak_gb_s,
        measured: mr?.measured ?? null,
        legion: mr?.legion ?? 0,
        // The ticks follow the measured needle, or Legion's where nothing measures.
        peak: this.peak(of),
        max: this.max(of),
        note: gpm ? null : g.mem_busy_pct != null ? `busy ${g.mem_busy_pct.toFixed(0)}%` : "no GPM",
      });
    });
    return out;
  }

  /** New log lines (`reset`: the stream sent its whole ring again). */
  pushLogs(lines, reset) {
    if (reset) {
      this.logs = [];
      this.recent = [];
      // The headline quotes the newest request of the ring it has, so a ring being replaced takes
      // the headline with it: a server that came back up has not finished a request yet.
      this.lastDone = null;
    }
    this.logs.push(...lines);
    if (this.logs.length > LOG_LINES) this.logs.splice(0, this.logs.length - LOG_LINES);
    for (const l of lines) {
      const r = parseRequestDone(l.message);
      if (r) {
        this.recent.push({ time_ms: l.time_ms, ...r });
        if (r.ttft_ms != null) this.lastDone = { ttft_ms: r.ttft_ms, time_ms: l.time_ms };
        if (this.recent.length > RECENT_KEEP) this.recent.splice(0, this.recent.length - RECENT_KEEP);
      }
    }
  }

  /** The lines at `level` (1-5) and above whose message or target holds `search`. */
  visibleLogs(level, search) {
    const q = search.toLowerCase();
    return this.logs.filter(
      (l) =>
        levelRank(l.level) <= level &&
        (!this.cursorMs || l.time_ms >= this.cursorMs) &&
        (!q || l.message.toLowerCase().includes(q) || l.target.toLowerCase().includes(q)),
    );
  }

  /** The finished requests the view shows: the ones that ended at or after the Reset cursor. */
  finished() {
    return this.cursorMs ? this.recent.filter((r) => r.time_ms >= this.cursorMs) : this.recent;
  }

  /** The newest finished request's own TTFT the view may show, or null: the headline's "latest"
   *  against the window's percentiles. A Reset cursor older than every kept line means there is
   *  no latest to name, and the panel says so rather than reaching behind the cursor. */
  lastFinished() {
    const done = this.finished().filter((r) => r.ttft_ms != null);
    if (done.length) return done[done.length - 1];
    return this.cursorMs ? null : this.lastDone;
  }
}

/** The step bar's parts: the engine thread's phases grouped as the terminal shows them. */
export function stepParts(stepUs) {
  const get = (n) => stepUs.find(([name]) => name === n)?.[1] ?? 0;
  return [
    ["step", get("exec"), "step"],
    ["draft+verify", get("device"), "device"],
    ["sampling", get("sample"), "sample"],
    ["host gaps", get("loop") + get("plan") + get("pack") + get("finish"), "host"],
  ];
}

// ---------- Formatting (the terminal's) ----------

/** `1h02m`, `3m05s`, `2d04h`. */
export function duration(s) {
  s = Math.floor(Math.max(s, 0));
  const two = (n) => String(n).padStart(2, "0");
  if (s >= 86400) return `${Math.floor(s / 86400)}d${two(Math.floor((s % 86400) / 3600))}h`;
  if (s >= 3600) return `${Math.floor(s / 3600)}h${two(Math.floor((s % 3600) / 60))}m`;
  if (s >= 60) return `${Math.floor(s / 60)}m${two(s % 60)}s`;
  return `${s}s`;
}

/** `850 ms`, `1.24 s`, `n/a`. */
export function ms(v) {
  if (v == null) return "n/a";
  if (v >= 1000) return `${(v / 1e3).toFixed(2)} s`;
  if (v >= 10) return `${v.toFixed(0)} ms`;
  return `${v.toFixed(1)} ms`;
}

/** The same split into number and unit: { n: "4.82", u: "s" }, so a headline can
 *  set the number in its own face and keep the unit in the muted one. */
export function msParts(v) {
  if (v == null) return { n: "n/a", u: "" };
  if (v >= 1000) return { n: (v / 1e3).toFixed(2), u: "s" };
  if (v >= 10) return { n: v.toFixed(0), u: "ms" };
  return { n: v.toFixed(1), u: "ms" };
}

/** `12k`, `1.5M`. */
export function tokens(n) {
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 10000) return `${Math.floor(n / 1000)}k`;
  return String(n);
}

/** A GB/s figure, short: `0.42`, `12.3`, `450`. */
export function gb(v) {
  if (v == null) return "n/a";
  if (v >= 100) return v.toFixed(0);
  if (v >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

export const pct = (v) => (v == null ? "n/a" : `${v.toFixed(0)}%`);
export const fixed = (v, d) => (v == null ? "n/a" : v.toFixed(d));
export const specDepth = (k) => (k === 0 ? "k default" : `k${k}`);

/** The load gradient's band for a bar at `ratio` of its full scale: green, yellow at 60%,
 *  orange at 80%, red at 100%. Returns the two colour stops and how far between them. */
export function loadBand(ratio) {
  const stops = [
    [0, "ok"],
    [0.6, "warn"],
    [0.8, "high"],
    [1, "full"],
  ];
  const r = Math.min(Math.max(ratio, 0), 1);
  for (let i = 1; i < stops.length; i++) {
    if (r <= stops[i][0]) {
      const [a, from] = stops[i - 1];
      const [b, to] = stops[i];
      return { from, to, t: (r - a) / (b - a) };
    }
  }
  return { from: "full", to: "full", t: 0 };
}

/** The header's layout cell: `TP2`, `2 stages`, `1 stage`. */
export function layoutOf(h) {
  if (h.tp > 1) return `TP${h.tp}`;
  if (h.stages > 1) return `${h.stages} stages`;
  return "1 stage";
}

/** The GPU panel's title: every rank's host under tensor parallelism over machines. */
export function gpusTitle(s) {
  let t = "GPUs";
  for (const r of s?.ranks ?? []) {
    t += `  r${r.rank}`;
    if (r.host) t += ` ${r.host}`;
    if (!r.hw.sampling) t += " n/a";
  }
  return t;
}
