// The Dashboard view (#1406): the terminal dashboard's panels (`legion top`, `serve --tui`) in
// the page, from the admin routes. The header's Dashboard button opens it in place of the chat;
// the streams run only while it is open. The admin key lives in the settings dialog next to the
// chat's API key; without one the chat key is sent (a server without --admin-key answers local
// callers with it), and a refused key or a missing one covers the panels with a scrim pointing
// at the settings. Data and rules: dashdata.js; streams: adminstream.js; drawing: here, with
// DOM nodes and SVG (no HTML strings).
import {
  follow,
  fetchJson } from "./adminstream.js";
import {
  Dash,
  LEVELS,
  duration,
  fixed,
  finishedByRequest,
  gb,
  gpuCell,
  gpuKey,
  gpuLabel,
  gpusTitle,
  kindLabel,
  layoutOf,
  levelRank,
  loadBand,
  ms,
  msParts,
  pct,
  specDepth,
  stepParts,
  tokens,
  wallSeconds,
  wallSplit,
} from "./dashdata.js";
import { getSettings } from "./settings.js";
import { on } from "./bus.js";

const VIEW_STORE = "legion.view";
/** Where the view's start is remembered: the browser's own storage, on purpose. The charts' data
 *  is never kept here - it comes from the server, which keeps ten minutes of snapshots - and a
 *  Reset only says "the view begins at this instant". Keeping that much locally is what makes a
 *  reload come back to the same cleared dashboard instead of repainting the old ten minutes. */
const CURSOR_STORE = "legion.dash.cursor";
const INTERVAL_MS = 500;
/** How long a history read may take before the refill is given up on. Without a deadline a stalled
 *  `/v1/stats/history` would park every live snapshot - the stream's silence timeout cannot help,
 *  because the events keep arriving and keep resetting it - and the dashboard would stop moving
 *  while its buffer grew. */
const REFILL_DEADLINE_MS = 4000;
/** Snapshots a waiting refill may hold, newest kept: past the bound the oldest go, so a refill that
 *  is given up on cannot leave an unbounded backlog to dump into the charts. */
const LIVE_HOLD_MAX = 60;
/** A browser can refuse storage outright (a locked-down profile, a partition that denies it), and
 *  a page that reads its view preferences at load must not take the chat down with it when that
 *  happens. Every preference access is therefore best-effort: a denied store reads as "no
 *  preference" and writes as "forgotten", and the panel still opens. */
const prefRead = (key, fallback = null) => {
  try {
    return sessionStorage.getItem(key) ?? fallback;
  } catch {
    return fallback;
  }
};
const prefWrite = (key, value) => {
  try {
    if (value == null) sessionStorage.removeItem(key);
    else sessionStorage.setItem(key, value);
  } catch {
    /* nowhere to remember it: the preference stands for as long as this page lives */
  }
};
/** Log lines drawn at most (the newest); the filter and search see all kept lines. */
const LOG_SHOWN = 500;
const SVG = "http://www.w3.org/2000/svg";

const app = document.querySelector("#app");
const view = document.querySelector("#dashboard");
const button = document.querySelector("#dashboard-button");

const dash = new Dash();
// The view's start, if a Reset set one. The browser keeps only this instant — never chart data,
// which always comes from the server — so a reload comes back to the same cleared panels.
try {
  dash.cursorMs = Number(localStorage.getItem(CURSOR_STORE)) || 0;
} catch {
  /* a sandboxed page without storage simply shows everything the server kept */
}
let running = null; // AbortController of the open streams
let paused = false;
let heldLogs = []; // done lines that landed while paused: they enter the list on Resume
let conn = { state: "idle", text: "" };
let refused = null; // the AdminError that stopped the streams
let lastKey = ""; // the key the open streams were started with (settings changes it)
let level = 3;
let search = "";
let logsDirty = true;
let logsRedraw = true; // a rebuilt panel or a filter change: draw even while paused
let frame = 0;
let statsOpens = 0; // stats-stream opens this visit: the second one onward refills from the ring
let liveHold = null; // snapshots the stream sent while a refill was in flight, kept for after it
let liveOpen = 0; // which stream open the page is on: `follow` retries inside one controller, so the signal cannot tell a refill on a new connection from one on the connection it replaced
let liveHoldKey = null; // the open those seconds belong to: a replaced open leaves its backlog behind
let backfillSeq = 0; // the newest refill is the only one allowed to land

// ---------- DOM helpers ----------

/** An element with attributes (`style` object, `on*` handlers, others as attributes) and
 *  children (strings become text). `svg:` names make SVG elements. */
function h(tag, attrs = {}, ...children) {
  const el = tag.startsWith("svg:") ? document.createElementNS(SVG, tag.slice(4)) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs ?? {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") Object.assign(el.style, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c != null && c !== false) el.append(c);
  return el;
}

const panel = (id, title, ...body) => h("section", { class: "dash-panel", "data-panel": id }, h("h3", {}, title), ...body);
const dim = (text) => h("span", { class: "dim" }, text);
const maxSpan = (text) => h("span", { class: "max" }, text);
const na = (text) => h("p", { class: "na" }, text);

/** Fills an element with `children`, dropping the placeholders `h` drops. `replaceChildren` on
 *  its own would stringify a null (`argsLine` has no line to show until the server sends the
 *  launch arguments), which draws a bare "null" under the header. */
function mount(el, ...children) {
  if (el) el.replaceChildren(...children.filter((c) => c != null && c !== false));
}

function setPanel(id, node) {
  view.querySelector(`[data-panel="${id}"]`)?.replaceWith(node);
}

const slot = (name) => view.querySelector(`[data-slot="${name}"]`);

/** The key the streams send: the admin key from the settings, else the chat's API key (a server
 *  without --admin-key answers local callers with it). */
const dashboardKey = () => (getSettings().adminKey || "").trim() || (getSettings().apiKey || "").trim();

// ---------- Streams ----------

function start() {
  stop();
  refused = null;
  const ctrl = new AbortController();
  running = ctrl;
  heldLogs = []; // a reconnect replays the ring: nothing to catch up from the freeze
  const key = dashboardKey();
  lastKey = key;
  setConn("connecting", "connecting");
  statsOpens = 0;
  liveOpen++; // the refill asked for below belongs to this stream set, not to the one just aborted
  // The history the page missed while it was closed: pulled from the server before the live
  // stream paints over it, so a reload redraws the kept minutes instead of an empty chart.
  backfill(key, ctrl.signal);
  const down = (err, retry) => {
    if (retry == null) {
      refused = err;
      setConn("refused", err.status === 403 ? "key not accepted" : "needs admin key");
      ctrl.abort();
    } else {
      setConn("down", `disconnected: ${err.message} (retry in ${(retry / 1000).toFixed(1)} s)`);
    }
  };
  follow(`/v1/stats/stream?interval_ms=${INTERVAL_MS}`, {
    key,
    signal: ctrl.signal,
    silenceMs: 10000,
    onOpen: () => {
      setConn("live", "live");
      // Each open is a new connection. `follow` retries inside the controller this page made, so
      // the signal is the same across them and cannot be what tells a refill here from the one the
      // page asked on the connection that just closed.
      liveOpen++;
      // The ring is also what fills the gap a dropped connection left; the first open needs
      // none, it was fetched above.
      if (++statsOpens > 1) backfill(key, ctrl.signal);
    },
    onEvent: (s) => {
      if (paused) return;
      if (liveHold) {
        // A refill is in flight and will redraw the view from the ring alone: a snapshot pushed
        // now would be painted over, so it waits and lands on top of the replay instead. Bounded:
        // a refill that runs out its deadline must not have grown the backlog while it waited.
        liveHold.push(s);
        if (liveHold.length > LIVE_HOLD_MAX) liveHold.shift();
        return;
      }
      dash.push(s);
      schedule();
    },
    onDown: down,
  });
  let reset = true; // a new connection sends the server's whole ring again
  follow("/v1/logs/stream", {
    key,
    signal: ctrl.signal,
    onOpen: () => (reset = true),
    onEvent: (line) => {
      if (paused) {
        // Frozen views must stay consistent: a line pushed now would move the finished list
        // under a snapshot that still shows the row running. Buffer it for Resume instead.
        heldLogs.push({ line, reset });
        reset = false;
        return;
      }
      dash.pushLogs([line], reset);
      reset = false;
      logsDirty = true;
      schedule();
    },
    onDown: (err, retry) => {
      if (retry == null) down(err, retry);
      reset = true;
    },
  });
}

function stop() {
  running?.abort();
  running = null;
}

/** Refill the charts from the server's kept snapshots. Nothing is cached in the browser: the
 *  ten minutes live on the server, and this is the read that makes a reload or a reconnect
 *  whole again. A server without the route (older build) answers 404, which is simply ignored —
 *  the live stream fills the view from now on, as it always did. The signal defaults to the
 *  stream this page is on, so a caller that only wants the refill ("Resume") is not read as a
 *  closed connection by the guard below.
 *
 *  The stream keeps running while this is in flight, and `replay` starts the view from nothing, so
 *  a snapshot that arrived mid-request would be drawn and then thrown away: `liveHold` catches
 *  those and they land after the replay, the ones the ring has never carried. Only the newest
 *  refill on a stream is allowed to land (`refillIsMine`), a refill that found the view frozen or
 *  the stream closed leaves it as it is, and one that runs past [`REFILL_DEADLINE_MS`] is given up
 *  on: its seconds are drawn as ordinary live ones and a reply that arrives afterwards is dropped.
 *
 *  The seconds a refill was holding are inherited only from a refill on the same stream open
 *  (`liveOpen`), which is what two overlapping refills on one connection are - and never from the
 *  open before it: a connection the page has closed delivered into the very ring this refill is
 *  about to replay, so pushing its snapshots again is a rewind, and a rewind is what the estimator
 *  calls an engine restart. */
async function backfill(key = dashboardKey(), signal = running?.signal) {
  if (paused) return; // a frozen view must not move under the freeze
  const seq = ++backfillSeq;
  // Read before anything else can move: this is the open the refill belongs to, and the next one
  // only appears when a connection drops, which is exactly when the buffer must not carry over.
  const open = liveOpen;
  // A refill asked for while one is still waiting takes its predecessor's held seconds over with
  // it: those snapshots belong to the page, not to the read that happened to be carrying them, and
  // the sequence rule that retires the older read would otherwise retire them too.
  const held = liveHold && liveHoldKey === open ? [...liveHold] : [];
  liveHold = held;
  liveHoldKey = open;
  let replayed = false;
  // Retiring the sequence is how the refill is invalidated: it is the same rule that drops a read
  // landing after its stream was replaced, so the late reply that follows a deadline finds nothing
  // it is still allowed to draw.
  const timer = setTimeout(() => {
    if (seq !== backfillSeq) return; // a newer refill owns the view and its buffer now
    backfillSeq++;
    if (liveHold !== held) return;
    liveHold = null; // the stream flows again from here
    liveHoldKey = null;
    if (paused) return; // a frozen view waits for Resume, which asks for the interval again
    for (const s of held) dash.push(s);
    schedule();
  }, REFILL_DEADLINE_MS);
  try {
    const body = await fetchJson("/v1/stats/history", key, signal);
    if (refillIsMine(signal, seq)) {
      dash.replay(body?.snapshots);
      replayed = true;
    }
  } catch {
    /* no history, no key, or aborted: the stream carries the view */
  }
  clearTimeout(timer);
  if (liveHold === held) {
    liveHold = null;
    liveHoldKey = null;
  }
  if (!refillIsMine(signal, seq)) return;
  // The seconds the stream delivered while the ring was in flight. The stream records into that
  // ring too, so after a replay some of them are already drawn, and pushing one whose uptime is
  // behind the replayed tail would look like an engine restart and clear the charts: only what is
  // genuinely newer goes in. Without a replay nothing was thrown away and each one stands.
  for (const s of held) if (!replayed || s.uptime_s > (dash.snap?.uptime_s ?? -1)) dash.push(s);
  schedule();
}

/** Still the stream this refill was asked for, still the newest refill on it, and not frozen. */
const refillIsMine = (signal, seq) => running?.signal === signal && seq === backfillSeq && !paused;

function setConn(state, text) {
  conn = { state, text };
  schedule();
}

function schedule() {
  if (!frame) frame = requestAnimationFrame(render);
}

// ---------- Open / close ----------

function open() {
  app.dataset.view = "dashboard";
  view.hidden = false;
  button.setAttribute("aria-pressed", "true");
  prefWrite(VIEW_STORE, "dashboard");
  build();
  start();
}

function close() {
  stop();
  delete app.dataset.view;
  view.hidden = true;
  button.setAttribute("aria-pressed", "false");
  prefWrite(VIEW_STORE, null);
  logsFabEl?.remove();
  // Only the button needs removing: it floats on the body, while the drawer is a column inside
  // the view and is discarded with its content.
  logsFabEl = logsDrawerEl = null;
}

export function initDashboard() {
  button.addEventListener("click", () => (view.hidden ? open() : close()));
  // A chat picked or started in the sidebar brings the chat back.
  const back = () => !view.hidden && close();
  document.querySelector("#new-chat").addEventListener("click", back);
  document.querySelector("#conversations").addEventListener("click", back);
  addEventListener("hashchange", back);
  // The streams' key lives in the settings dialog; saving it there reconnects an open panel.
  on("settings", () => {
    // A changed key always reconnects; while refused, saving reconnects even the same key
    // (typing the admin key back unchanged after a rejection is the common retry).
    if (!view.hidden && (dashboardKey() !== lastKey || refused != null)) start();
  });
  if (prefRead(VIEW_STORE) === "dashboard") open();
}

// ---------- Skeleton ----------
// A web page, not the terminal: a card grid. Headline cards on top (the two throughput series
// live in the Decode and Prefill cards), then slots, the engine (KV, speculative, MoE, step),
// the hardware (GPUs, memory, links), the logs. Every card is redrawn per snapshot; chart hover
// is kept across redraws. The Slots card toggles between the slot tiles and the request list.

let chartWindow = "minute"; // "minute" (60 s) or "ten" (10 min)
const hover = new Map(); // chart id -> fraction along x, while the pointer is over it
const chartEls = new Map(); // chart id -> the wrap of the last draw, for the pointer tests below
let pointer = { x: -1, y: -1 }; // last pointer position, for deciding whether a hover is stale
// A redraw replaces every card, so a chart the pointer sits over is a new element each
// second and never sees a pointerleave. The tip is therefore re-checked against the live
// element (in chart) and against the pointer position here, and dropped when either says
// the pointer is gone: without this, leaving a card mid-hover left the tip on screen.
document.addEventListener(
  "pointermove",
  (e) => {
    pointer = { x: e.clientX, y: e.clientY };
    let changed = false;
    for (const [id, el] of chartEls) {
      if (!hover.has(id)) continue;
      const r = el.isConnected ? el.getBoundingClientRect() : null;
      const inside = r && pointer.x >= r.left && pointer.x <= r.right && pointer.y >= r.top && pointer.y <= r.bottom;
      if (!inside) (hover.delete(id), (changed = true));
    }
    if (changed) schedule();
  },
  { passive: true },
);
let follow_ = true; // logs follow the tail
let slotsView = "slots"; // the Slots card: "slots" tiles or the "requests" list
let finishedPage = 0; // the page of the finished list the requests view shows
let logsOpen = prefRead("legion.dash.logs") === "1"; // the logs drawer
let logsFabEl = null; // the floating logs button, which lives on document.body
let logsDrawerEl = null;
let linksOpen = prefRead("legion.dash.links") !== "0"; // the links section in GPUs, open until folded away
let argsOpen = prefRead("legion.dash.args") === "1"; // the launch-args line

const card = (id, title, opts = {}, ...body) =>
  h(
    "section",
    { class: `dv-card ${opts.cls ?? ""}`, "data-card": id },
    title || opts.right ? h("header", {}, title ? h("h3", {}, title) : null, opts.right ?? null) : null,
    ...body,
  );
// The column count for n tiles that keeps the rows as even as possible at up to four
// across: 6 slots make 3+3, 8 GPUs make 4+4, rather than 4+2.
const evenCols = (n) => (n <= 1 ? 1 : Math.ceil(n / Math.ceil(n / 4)));
const setCard = (id, node) => view.querySelector(`[data-card="${id}"]`)?.replaceWith(node);
const chip = (text, cls = "", title) => h("span", { class: `dv-chip ${cls}`, title }, text);
const empty = (text) => h("p", { class: "dv-empty" }, text);
// ⓘ badge with a translucent floating tip. The tip is centred under the
// badge; when that would push it past the edge of its clipping card or the
// viewport, it is slid back in. Clamping to the card matters because the
// tiles clip overflow: a tip measured only against the viewport can still
// sit half outside its own card and get cut off there.
const info = (tip) => {
  const pop = h("span", { class: "dv-pop", "aria-hidden": "true" }, tip);
  const badge = h("span", { class: "dv-info", tabindex: "0", "aria-label": tip }, pop);
  const clamp = () => {
    pop.style.translate = "-50% 0";
    // Measure while visible: the CSS shows the tip on :hover / :focus-visible,
    // which may not have applied yet when this handler runs.
    const wasHidden = getComputedStyle(pop).display === "none";
    if (wasHidden) pop.style.display = "block";
    const r = pop.getBoundingClientRect();
    if (wasHidden) pop.style.display = "";
    // The box the tip must stay inside: the nearest overflow-clipping ancestor
    // intersected with the viewport (whichever is tighter on each side).
    let left = 8;
    let right = window.innerWidth - 8;
    for (let n = badge.parentElement; n; n = n.parentElement) {
      const ov = getComputedStyle(n);
      if (ov.overflowX === "visible" && ov.overflowY === "visible") continue;
      const b = n.getBoundingClientRect();
      left = Math.max(left, b.left + 8);
      right = Math.min(right, b.right - 8);
      if (left >= right) break; // a degenerate band: keep the viewport bounds
    }
    const over_l = left - r.left;
    const over_r = r.right - right;
    if (over_l > 0) pop.style.translate = `calc(-50% + ${over_l}px) 0`;
    else if (over_r > 0) pop.style.translate = `calc(-50% - ${over_r}px) 0`;
  };
  badge.addEventListener("pointerenter", clamp);
  badge.addEventListener("focus", clamp);
  return badge;
};

function build() {
  slotsView = "slots"; // a rebuild (reopening the dashboard) starts at the cards
  finishedPage = 0;
  logsDrawerEl = logsDrawer();
  view.replaceChildren(
    h(
      "div",
      { class: "dv-board" },
      h(
        "div",
        { class: "dv-top" },
        h("div", { class: "dv-title", "data-slot": "head" }),
        h(
          "div",
          { class: "dv-actions" },
          h("button", { type: "button", "data-slot": "pause", onclick: togglePause, title: "Freeze the numbers (rates start over after it)" }, paused ? "Resume" : "Pause"),
          h("button", { type: "button", onclick: resetView, title: "Start the view now: the charts, the logs and the finished list begin at this instant, and the maxes and peaks with them. Nothing is deleted — the server keeps its ten minutes, so a reload shows what has happened since" }, "Reset"),
        ),
      ),
      h(
        "div",
        { class: "dv-main", "data-slot": "main" },
        h("div", { class: "dv-kpis", "data-slot": "kpis" }),
        h(
          "div",
          { class: "dv-grid" },
          card("slots", "Slots", { cls: "wide" }),
          card("kv", "KV cache"),
          card("spec", "Speculative decoding"),
          card("moe", "MoE experts"),
          card("conv", "Cold tier"),
          card("gpus", "GPUs"),
          card("ram", "RAM", { cls: "wide" }),
          helpCard(),
        ),
      ),
    ),
    logsDrawerEl, // last, so the drawer opens at the right and squeezes the cards instead of covering them
  );
  mountFab();
  logsDirty = logsRedraw = true;
  schedule();
}

/** The toggle floats on `document.body`: it is `position: fixed`, and the view is a size
 *  container, which would make the view its containing box instead of the viewport. The drawer
 *  it opens is the opposite — a column beside the page, which shrinks the dashboard. */
function mountFab() {
  logsFabEl?.remove();
  logsFabEl = h(
    "button",
    {
      type: "button",
      class: "dv-fab",
      title: "Server logs",
      "aria-pressed": String(logsOpen),
      onclick: (e) => {
        logsOpen = !logsOpen;
        prefWrite("legion.dash.logs", logsOpen ? "1" : "0");
        logsDirty = logsRedraw = true;
        logsDrawerEl?.classList.toggle("closed", !logsOpen); // a class, so the fold animates both ways
        e.currentTarget.setAttribute("aria-pressed", String(logsOpen)); // the button says what the panel does
        schedule();
      },
    },
    "Logs",
  );
  document.body.append(logsFabEl);
}

function togglePause(e) {
  paused = !paused;
  if (e && e.currentTarget) e.currentTarget.textContent = paused ? "Resume" : "Pause";
  if (!paused) {
    for (const { line, reset } of heldLogs) dash.pushLogs([line], reset);
    heldLogs = [];
    dash.restart(); // rates after a pause would span it
    backfill(); // the freeze is minutes of snapshots the server kept and this page never saw
    build(); // the frozen SVG scales fit the pause-time range: rebuild with live ones
    return;
  }
  schedule();
}

/** "Reset": the view starts now. The browser keeps only the instant; the server's ring, the rows
 *  and the log lines are untouched, so the panels simply refill from this moment — and a reload
 *  comes back to the same cleared view instead of repainting the old minutes. */
function resetView() {
  // The server's clock, when a snapshot has arrived: the cursor is compared against times the
  // engine stamped, and a browser clock a minute off would hide or reveal points by that much.
  const at = dash.snap?.time_ms || Date.now();
  dash.reset(at);
  try {
    localStorage.setItem(CURSOR_STORE, String(at));
  } catch {
    /* nowhere to remember it: the reset still stands for as long as this page lives */
  }
  finishedPage = 0;
  logsDirty = logsRedraw = true;
  schedule();
}

// A blocked panel: the scrim over the cards, pointing at the settings dialog for the key.
function keyScrim(title, note) {
  return h(
    "div",
    { class: "dv-veil" },
    h(
      "div",
      { class: "dv-veil-box" },
      h("b", {}, title),
      h("p", {}, note),
      h("button", { type: "button", onclick: () => document.querySelector("#settings-button").click() }, "Open settings"),
    ),
  );
}

/** Whether the panels are blocked on the key: the streams were refused, or no admin key is set
 *  and the streams are not live yet (a keyless server lets the chat key through, and once the
 *  first snapshot arrives there is nothing to point at). */
const keyBlocked = () =>
  refused != null || (!dashboardKey() && (conn.state === "idle" || conn.state === "connecting"));

/** The scrim over the cards while the key is missing or wrong; gone the moment a stream lives. */
function drawScrim() {
  const main = slot("main");
  if (!main) return;
  let now = null;
  if (refused != null) {
    now = keyScrim(
      refused.status === 403 ? "The key was refused" : "Admin key refused",
      `The server rejected the key for the stats and logs streams: ${refused.message}. Set the server's --admin-key in Settings, next to the chat's API key.`,
    );
  } else if (keyBlocked()) {
    now = keyScrim("Admin key needed", "The stats and logs streams need the server's --admin-key. Set it in Settings, next to the chat's API key.");
  }
  const here = main.querySelector(".dv-veil");
  if (!now) {
    here?.remove();
    return;
  }
  if (here) here.replaceWith(now);
  else main.append(now);
}

// ---------- Drawing ----------

function render() {
  frame = 0;
  if (view.hidden) return;
  drawScrim();
  const s = dash.snap;
  drawHead(s);
  drawKpis(s);
  drawSlots(s);
  drawKv(s);
  drawSpec(s);
  drawMoe(s);
  drawConv(s);
  drawGpus(s); // the link charts fold into its bottom, behind a toggle
  drawRam(s); // the memory-bandwidth chart folds into the same RAM card
  if (logsDirty && (!paused || logsRedraw)) drawLogs(); // paused: new lines wait for Resume
}

function drawHead(s) {
  const state = paused ? "paused" : conn.state;
  const pill = h("span", { class: "dv-conn", "data-state": state, title: conn.text }, h("i"), paused ? "paused" : conn.state === "live" ? "live" : conn.text);
  if (!s) {
    mount(
      slot("head"),
      h("div", { class: "dv-model" }, h("b", {}, "Legion"), pill),
      h("div", { class: "dv-sub" }, refused ? `the streams refused the key: ${refused.message}` : "waiting for the first snapshot"),
    );
    return;
  }
  const hd = s.header;
  const spec = !hd.spec || hd.spec === "none" ? null : `${hd.spec} ${specDepth(hd.spec_k)}`;
  mount(
    slot("head"),
    h("div", { class: "dv-model" }, h("b", {}, hd.model), hd.quant ? chip(hd.quant, "quant") : null, pill),
    h(
      "div",
      { class: "dv-sub" },
      chip(`${hd.gpus} GPU${hd.gpus === 1 ? "" : "s"} · ${layoutOf(hd)}`, "", hd.devices.join(", ")),
      chip(`ctx ${tokens(hd.ctx_size)}`),
      chip(`${hd.max_seqs} slots`),
      spec ? chip(spec) : null,
      chip(`up ${duration(s.uptime_s)}`),
      h("span", { class: "dv-version" }, hd.version),
    ),
    argsLine(hd.args),
  );
}

/** The launch-args line under the header: collapsed to a toggle that says how many arguments
 *  were given (their values run together in the `title` so a hover reads the whole command
 *  without taking a line); expanded it lists each argument as a chip. Secret-bearing flags
 *  arrive redacted from the server. */
function argsLine(args) {
  if (!Array.isArray(args) || args.length === 0) return null;
  const line = args.join(" ");
  const toggle = h(
    "button",
    {
      class: "dv-args-toggle",
      type: "button",
      title: line,
      onclick: () => {
        argsOpen = !argsOpen;
        prefWrite("legion.dash.args", argsOpen ? "1" : "0");
        render();
      },
    },
    argsOpen ? `args (${args.length}) ▾` : `args (${args.length}) ▸`,
  );
  if (!argsOpen) return h("div", { class: "dv-args" }, toggle);
  return h(
    "div",
    { class: "dv-args" },
    toggle,
    h("div", { class: "dv-args-list" }, ...args.map((a) => h("span", { class: "dv-arg" }, a))),
  );
}

// ---------- Charts ----------

/** An area sparkline (no axes) of `data`, scaled to `top`. */
function spark(data, cls, top) {
  const n = data.length;
  const svg = h("svg:svg", { viewBox: "0 0 100 30", preserveAspectRatio: "none", class: `dv-spark ${cls}`, "aria-hidden": "true" });
  if (n < 2) return svg;
  const m = Math.max(top ?? Math.max(...data), 1e-9);
  const pts = data.map((v, i) => `${((i / (n - 1)) * 100).toFixed(2)},${(29 - ((v ?? 0) / m) * 27).toFixed(2)}`);
  svg.append(h("svg:path", { d: `M0,30 L${pts.join(" L")} L100,30 Z`, class: "area" }), h("svg:polyline", { points: pts.join(" "), class: "line" }));
  return svg;
}

/** A line chart with a y grid and hover: `series` = [{ name, cls, data, unit, digits }].
 *  `w` is the viewBox width: pass the card's pixel width so the drawn height stays ~170 px
 *  whether the chart fills a wide card or shares one (the tiles are 600 by default). */
function chart(id, series, secondsPerPoint, w) {
  // A series with `axis: "right"` is drawn against its own scale and gets a second axis on the
  // right, labelled in its own colour: two figures whose natural sizes differ by an order of
  // magnitude (per-second TG next to per-second PP) stay comparable on one time axis without one
  // of them being flattened against the floor.
  const rights = series.filter((x) => x.axis === "right");
  const lefts = series.filter((x) => x.axis !== "right");
  const W = w ?? 600, H = 170, L = 44, R = rights.length ? 46 : 8, T = 8, B = 22;
  const n = Math.max(...series.map((x) => x.data.length), 0);
  const svg = h("svg:svg", { viewBox: `0 0 ${W} ${H}`, class: "dv-chart", role: "img", "aria-label": series.map((x) => x.name).join(" and ") });
  // The axis top. A series with `clip` asks for a robust one: a second in which a phase held for
  // a few hundredths of a second divides into a rate far above the steady speed next to it, and
  // scaling the window to that one point flattens everything it is there to show. The top then
  // sits at a nice number over the 95th percentile of the drawn points; the points above it are
  // drawn on the rail with a tick and the top label gains a "+", so the axis says it is clipped.
  // Nothing is hidden - a rail point still hovers as its own true tokens and seconds, and the
  // tile's `max` stays the unclipped one.
  const topOf = (list) => {
    const vals = list.flatMap((x) => x.data).filter((v) => v != null && v > 0).sort((a, b) => a - b);
    if (!vals.length) return niceTop(0);
    const max = vals[vals.length - 1];
    if (!list.some((x) => x.clip)) return niceTop(max);
    const p95 = vals[Math.min(vals.length - 1, Math.floor(0.95 * (vals.length - 1)))];
    return max > 2 * p95 ? niceTop(p95) : niceTop(max);
  };
  const top = topOf(lefts);
  const topR = rights.length ? topOf(rights) : top;
  const rail = (list, t) => list.some((x) => x.clip) && Math.max(0, ...list.flatMap((x) => x.data.map((v) => v ?? 0))) > t;
  const railL = rail(lefts, top);
  const railR = rail(rights, topR);
  const digits = tickDigits(top / 4);
  const digitsR = tickDigits(topR / 4);
  const scale = (x) => {
    const t = x.axis === "right" ? topR : top;
    return (v) => T + (H - T - B) * (1 - Math.min(v ?? 0, t) / t);
  };
  for (let i = 0; i <= 4; i++) {
    const y = T + ((H - T - B) * i) / 4;
    svg.append(
      h("svg:line", { x1: L, x2: W - R, y1: y, y2: y, class: "grid" }),
      lefts.length ? h("svg:text", { x: L - 6, y: y + 4, class: `ylab ${lefts.length === 1 ? lefts[0].cls : ""}` }, tickLabel(top * (1 - i / 4), digits) + (i === 0 && railL ? "+" : "")) : null,
      rights.length ? h("svg:text", { x: W - R + 6, y: y + 4, class: `ylab right ${rights.length === 1 ? rights[0].cls : ""}` }, tickLabel(topR * (1 - i / 4), digitsR) + (i === 0 && railR ? "+" : "")) : null,
    );
  }
  const span = Math.max(n - 1, 1) * secondsPerPoint;
  for (const [f, t] of [[0, `-${duration(span)}`], [1, "now"]]) svg.append(h("svg:text", { x: L + f * (W - L - R), y: H - 6, class: `xlab ${f ? "end" : ""}` }, t));
  const px = (i) => L + (n <= 1 ? 1 : i / (n - 1)) * (W - L - R);
  for (const x of series) {
    const py = scale(x);
    if (x.data.length < 2) continue;
    const off = n - x.data.length;
    const limit = x.axis === "right" ? topR : top;
    const ticks = [];
    const pts = x.data.map((v, i) => {
      if (v == null) return null;
      const at = px(i + off);
      if (x.clip && v > limit) ticks.push(at);
      return `${at.toFixed(1)},${py(v).toFixed(1)}`;
    });
    // A null samples nothing (a link with no counter of any kind, a second the engine spent in
    // neither phase): it breaks the series into runs, each drawn as its own line and area,
    // instead of drawing it along the baseline or bridging the gap, where a real zero and a gap
    // would be indistinguishable. A run of one point is a measurement of its own, so it gets a
    // dot rather than vanishing for want of a neighbour.
    let run = [];
    const flush = () => {
      if (run.length === 1) svg.append(h("svg:circle", { cx: run[0].split(",")[0], cy: run[0].split(",")[1], r: 2.2, class: `dot ${x.cls}` }));
      else if (run.length > 1) {
        if (x.area !== false)
          svg.append(h("svg:path", { d: `M${run[0].split(",")[0]},${py(0)} L${run.join(" L")} L${run[run.length - 1].split(",")[0]},${py(0)} Z`, class: `area ${x.cls}` }));
        svg.append(h("svg:polyline", { points: run.join(" "), class: `line ${x.cls}` }));
      }
      run = [];
    };
    for (const p of pts) { if (p == null) flush(); else run.push(p); }
    flush();
    // The over-the-rail points, drawn last so the line and its area cannot bury the mark.
    for (const at of ticks) svg.append(h("svg:line", { x1: at, x2: at, y1: T - 3, y2: T + 5, class: `clip ${x.cls}` }));
  }
  const wrap = h("div", { class: "dv-chart-wrap" }, svg);
  if (n === 0) {
    wrap.append(h("div", { class: "dv-chart-empty" }, "collecting history…"));
    return wrap;
  }
  const f = hover.get(id);
  if (f != null && n > 1) {
    const i = Math.round(f * (n - 1));
    svg.append(h("svg:line", { x1: px(i), x2: px(i), y1: T, y2: H - B, class: "cursor" }));
    for (const x of series) {
      const v = x.data[i - (n - x.data.length)];
      if (v != null) svg.append(h("svg:circle", { cx: px(i), cy: scale(x)(v), r: 3.5, class: `dot ${x.cls}` }));
    }
    const ago = (n - 1 - i) * secondsPerPoint;
    wrap.append(
      h(
        "div",
        { class: "dv-tip", style: { left: `${(px(i) / W) * 100}%` } },
        h("div", { class: "when" }, ago === 0 ? "now" : `${duration(ago)} ago`),
        series.map((x) => {
          const v = x.data[i - (n - x.data.length)];
          // `raw` is what the figure was measured from, aligned with data: for the throughput
          // charts the tokens and the seconds behind a point, so the number is auditable.
          const basis = x.raw?.[i - (n - x.data.length)];
          return h(
            "div",
            {},
            h("i", { class: x.cls }),
            `${x.name} `,
            h("b", {}, v == null ? "n/a" : `${v.toFixed(x.digits ?? 1)} ${x.unit}`),
            basis ? h("span", { class: "basis" }, ` ${basis}`) : null,
          );
        }),
      ),
    );
  }
  const track = (e) => {
    const r = svg.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * W;
    hover.set(id, Math.min(Math.max((x - L) / (W - L - R), 0), 1));
    schedule();
  };
  wrap.addEventListener("pointermove", track);
  wrap.addEventListener("pointerleave", () => (hover.delete(id), schedule()));
  chartEls.set(id, wrap);
  // Once laid out: slide the tip back inside its card (the tiles clip overflow, so a tip
  // centred on a late point is cut off at the right edge), and drop the hover if the
  // pointer has in fact left — a redraw cannot see a leave that happened between draws.
  requestAnimationFrame(() => {
    const tip = wrap.querySelector(".dv-tip");
    if (!tip) return;
    const b = wrap.getBoundingClientRect();
    if (!b.width) return;
    if (!(pointer.x >= b.left && pointer.x <= b.right && pointer.y >= b.top && pointer.y <= b.bottom)) {
      hover.delete(id);
      schedule();
      return;
    }
    const r = tip.getBoundingClientRect();
    const over_l = b.left + 6 - r.left;
    const over_r = r.right - (b.right - 6);
    if (over_l > 0) tip.style.translate = `calc(-50% + ${over_l.toFixed(0)}px) 0`;
    else if (over_r > 0) tip.style.translate = `calc(-50% - ${over_r.toFixed(0)}px) 0`;
  });
  return wrap;
}

/** The top of a y axis, from a ladder whose quarter steps stay readable (x/4 needs at most
 *  two decimals, so the gridline labels are never rounded into nonsense). */
function niceTop(v) {
  if (!(v > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 2, 4, 8, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}
/** Decimals needed to print the gridline step exactly: 20 -> 0, 0.5 -> 1, 0.25 -> 2. */
const tickDigits = (step) => {
  const s = String(Number(step.toPrecision(6)));
  const dot = s.indexOf(".");
  return dot < 0 ? 0 : Math.min(3, s.length - dot - 1);
};
const tickLabel = (v, digits) => (v >= 10000 ? `${(v / 1000).toFixed(0)}k` : v >= 1000 ? `${(v / 1000).toFixed(1)}k` : v.toFixed(digits));
const compact = (v) => (v >= 10000 ? `${(v / 1000).toFixed(0)}k` : v >= 1000 ? `${(v / 1000).toFixed(1)}k` : v >= 10 ? v.toFixed(0) : v.toFixed(1));

/** A horizontal meter: `frac` 0-1 filled, optional peak marker, coloured by load unless `cls`. */
function meter(frac, { cls, peak, title } = {}) {
  const f = Math.min(Math.max(frac ?? 0, 0), 1);
  const fill = h("div", { class: `fill ${cls ?? ""}`, style: { width: `${(f * 100).toFixed(1)}%` } });
  if (!cls) fill.style.background = loadColor(f);
  const m = h("div", { class: "dv-meter", title }, fill);
  if (peak != null) m.append(h("div", { class: "peak", style: { left: `${(Math.min(Math.max(peak, 0), 1) * 100).toFixed(1)}%` } }));
  return m;
}

function loadColor(frac) {
  const band = loadBand(frac);
  return `color-mix(in oklab, var(--load-${band.from}) ${((1 - band.t) * 100).toFixed(0)}%, var(--load-${band.to}))`;
}

// ---------- Cards ----------

function kpi(label, value, unit, sub, sparkData, cls, tip) {
  return h(
    "div",
    { class: `dv-kpi ${cls}` },
    h("div", { class: "label" }, label, tip ? info(tip) : null),
    h("div", { class: "value" }, h("b", {}, value), unit ? h("span", {}, unit) : null),
    h("div", { class: "sub" }, sub),
    sparkData ? spark(sparkData, cls) : null,
  );
}

function drawKpis(s) {
  if (!s) return slot("kpis").replaceChildren();
  const l = s.latency;
  const pm = (of, d) => `peak ${fixed(dash.peak(of), d)} · max ${fixed(dash.max(of), d)}`;
  const step = chartWindow === "minute" ? 1 : 10;
  // The line, the peaks and the headline are the same finished seconds read three ways: the
  // engine's own tokens over the engine's own phase seconds, so no panel shows an estimate the
  // others do not.
  const dec = dash.throughput("decode", chartWindow);
  const pre = dash.throughput("prefill", chartWindow);
  slot("kpis").replaceChildren(
    ratesKpi(dec, pre, step, pm("decode", 1), pm("prefill", 0)),
    ttftKpi(l),
    stepKpi(),
  );
}

/** The throughput tile: decode and prefill side by side, in one chart and under one time axis,
 *  because the two figures only mean anything next to each other — the seconds PP spends are the
 *  seconds TG is not earning. Each keeps its own scale (TG reads on the left axis, PP on the
 *  right, each labelled in its own colour) so the smaller of the two is not flattened, and each
 *  headline is the same quotient as its line over the last 10 s. */
function ratesKpi(dec, pre, step, subDec, subPre) {
  const figure = (cls, short, value, sub) =>
    h(
      "div",
      { class: `fig ${cls}` },
      h("div", { class: "value" }, h("b", {}, value), h("span", {}, "tok/s"), h("i", { class: `tag ${cls}` }, short)),
      h("div", { class: "sub" }, sub),
    );
  return h(
    "div",
    { class: "dv-kpi big rates" },
    h(
      "div",
      { class: "label" },
      "Throughput (TG · PP)",
      info(
        "One chart, two scales: TG (green, left axis) is generated tokens per second, all requests together — the engine's tokens over the seconds its own counters said a stream was decoding in. PP (blue, right axis) is prompt tokens per second over the seconds the engine charged for reading them. One point per second, so the two lines say what the engine was doing in the same second. A gap is a second that phase did not run in; a zero is a second it ran and brought nothing. Hover a point for the tokens and the seconds behind both figures, and the wall clock they sat in. Headlines are the same quotient over the last 10 s; peak is the highest in the last 10 s, max since this page opened. Each axis scales to the 95th percentile of its window when one point stands more than twice over it — a second that held a few hundredths of a second of a phase divides into a rate far above its neighbours, and scaling to it would flatten the window. Clipped points are drawn on the rail with a tick and the axis top carries a “+”; hovering one still gives its own tokens and seconds, and max stays the true highest. The 60 s / 10 min switch is shared by every chart on the page.",
      ),
    ),
    windowToggle(),
    h("div", { class: "dv-rates" }, figure("decode", "TG", fixed(dash.decodeRate(), 1), subDec), figure("prefill", "PP", fixed(dash.prefillRate(), 0), subPre)),
    h(
      "div",
      { class: "dv-bigchart" },
      h(
        "div",
        { class: "dv-chart-legend" },
        h("span", {}, h("i", { class: "decode" }), "Decode TG"),
        h("span", {}, h("i", { class: "prefill" }), "Prefill PP"),
      ),
      chart(
        "kpi-rate",
        [
          { name: "decode", cls: "decode", data: dec.map((p) => p.value), raw: dec.map((p) => p.basis), unit: "tok/s", digits: 1, clip: true },
          { name: "prefill", cls: "prefill", axis: "right", data: pre.map((p) => p.value), raw: pre.map((p) => p.basis), unit: "tok/s", digits: 0, clip: true },
        ],
        step,
        // A viewBox wider than the card's pixels: the drawn chart is flatter than the 170 unit
        // height would give at 1:1, which keeps the merged tile about the height of the two it
        // replaces instead of a full extra row.
        1150,
      ),
    ),
  );
}

/** The latency tile: the p50 as number and unit split, so the unit sits in the muted face
 *  like every other card instead of inside the mono headline. */
function ttftKpi(l) {
  // The headline is the request that finished last (it moves as requests land, like the
  // throughput tiles). A single request's time to first token spans orders of magnitude in a real
  // workload — a warm short turn and a cold deep prefill are seconds apart in kind, not in degree
  // (AC922 production measured 0.3 s to 125 s over 60 finished requests) — so the number rides
  // with the request it came from, and the sub line keeps the five-minute percentiles with the
  // count behind them: over a handful of requests a percentile moves a whole step per completion,
  // which is a fact about the window, not a reading to chase.
  const last = dash.lastFinished();
  const latest = last?.ttft_ms ?? null;
  const t = msParts(latest ?? l.ttft_p50_ms);
  const label = latest == null ? " p50" : last?.id == null ? "" : ` #${last.id}`;
  return h(
    "div",
    { class: "dv-kpi lat" },
    h("div", { class: "label" }, "Time to first token (TTFT)", info(`The request that finished last, named by its number; a deep prefill and a warm short turn differ by two orders of magnitude here, so read it against the window. The sub line is over the last 5 minutes: ${l.ttft_samples} requests, ${l.itl_samples} tokens.`)),
    h("div", { class: "value" }, h("b", {}, t.n), h("span", {}, `${t.u}${label}`)),
    h("div", { class: "sub" }, `n=${l.ttft_samples} · p50 ${ms(l.ttft_p50_ms)} · p95 ${ms(l.ttft_p95_ms)} · ITL p50 ${ms(l.itl_p50_ms)}`),
  );
}

/** The Engine step tile in the headline row: the host phases of one step as a share of its
 *  wall time (the queue side kept from the old Requests tile), replacing the grid card. */
function stepKpi() {
  const r = dash.rates;
  const parts = r ? stepParts(r.stepUs) : [];
  const total = parts.reduce((a, p) => a + p[1], 0);
  // The bar is always there, empty or not: the tile's height must not change when the
  // timings arrive, or every card in the headline row jumps once.
  const stack = h(
    "div",
    { class: "dv-stack kpi labelled" },
    total > 0
      ? parts.map(([name, us, cls]) => {
          const share = (us * 100) / total;
          return h("div", { class: `part ${cls}`, style: { flexGrow: us }, title: `${name}: ${((us / total) * 100).toFixed(0)}%` }, share >= 14 ? `${name} ${Math.round(share)}%` : "");
        })
      : h("div", { class: "part idle", style: { flexGrow: 1 } }),
  );
  const sub = total > 0 ? `${(1e6 / total).toFixed(0)} steps/s · mean over the window` : "no steps timed yet";
  const tip = "Wall time of one engine step split into host phases: the step body (kernels, attention and the TP exchange run inside it), the draft+verify pass, sampling and the host gaps between steps. The sub line is the step rate implied by the mean wall time.";
  return h(
    "div",
    { class: "dv-kpi step" },
    h("div", { class: "label" }, "Engine step", info(tip)),
    h("div", { class: "value" }, h("b", {}, total > 0 ? `${(total / 1000).toFixed(1)}` : "–"), h("span", {}, "ms")),
    h("div", { class: "sub" }, sub),
    stack,
  );
}

/** The wall-time bar: the phases of one finished request at their true proportions — the
 *  queue wait in amber, the cold-tier revive in violet, prefill in blue, decode in green and
 *  any preempted time in gray-violet. `queue_ms` is the whole wait before admission, so the
 *  revive (its `hydrate_ms` part) comes out of it; old servers that report neither field keep
 *  the three-phase bar. */
function wallBar(r) {
  const parts = wallSplit(r);
  const total = parts.reduce((s, [, v]) => s + v, 0);
  if (total <= 0) return h("div", { class: "dv-wall", title: "no phases reported" });
  return h(
    "div",
    { class: "dv-wall", title: `${duration(wallSeconds(r) ?? total)} wall` },
    parts.map(([name, v, cls]) => {
      const share = (v * 100) / total;
      const label = share >= 8 ? `${name} ${Math.round(share)}%` : "";
      return h("span", { class: cls, style: { flexGrow: String(v) }, title: `${name} ${duration(v)} (${share.toFixed(0)}%)` }, label);
    }),
  );
}

/** The finished requests, newest first, as the engine's own `request done` lines report them.
 *  The request view pages them RECENT_PAGE at a time (the pager sits on the Finished title row). */
const RECENT_PAGE = 10;
const RECENT_COLS = [
  ["#", ""],
  ["Prompt (cached)", ""],
  ["Gen", ""],
  ["PP/TG", "hide-narrow"],
  ["Wall s", "hide-narrow"],
  ["Split", ""],
];
const rcell = (text, cls = "") => h("span", { class: cls }, text);
const rnum = (v, fmt, cls = "") => rcell(v == null ? "n/a" : fmt(v), cls);

/** Wall seconds kept to a tenth: `7.9s`, `94.2s`, `2m05s` past a minute. */
const wallSec = (v) => (v == null ? "n/a" : v < 100 ? `${v.toFixed(1)}s` : duration(v));

function recentRows(rows) {
  const grid = (cls, cells) => h("div", { class: `dv-rrow ${cls}` }, cells.map(([t, c]) => rcell(t, c)));
  return h(
    "div",
    { class: "dv-recent dv-done" },
    grid("head", RECENT_COLS),
    ...rows.map((r) => {
      const cold = r.prompt - r.cached; // the tokens the prefix cache did not answer for
      const pp = r.prefill_s > 0 ? cold / r.prefill_s : null;
      return h(
        "div",
        { class: "dv-rrow" },
        rcell(`#${r.id}`),
        rcell(`${tokens(r.prompt)} (${pct(r.prompt > 0 ? (r.cached * 100) / r.prompt : null)})`),
        rnum(r.generated, (v) => String(Math.round(v))),
        rcell(`${pp == null ? "n/a" : compact(pp)}/${r.tg == null ? "n/a" : r.tg.toFixed(1)}`, "hide-narrow"),
        rnum(wallSeconds(r), wallSec, "hide-narrow"),
        wallBar(r),
      );
    }),
  );
}

function toggleSlotsView() {
  slotsView = slotsView === "slots" ? "requests" : "slots";
  finishedPage = 0; // each visit starts at the newest page
  schedule();
}

/** The live half of the request view: every in-flight and queued row of the snapshot. A queued
 *  row is not on a slot yet, so its row carries the wait; a running one carries its slot. */
const LIVE_COLS = [
  ["#", ""],
  ["State", ""],
  ["Endpoint", "hide-narrow"],
  ["Prompt", ""],
  ["Generated", ""],
  ["TTFT", "hide-narrow"],
  ["tok/s", "hide-narrow"],
  ["On screen", ""],
];

function liveRows(s) {
  const slotOf = new Map((s.slots ?? []).filter((x) => x.request != null).map((x) => [x.request, x]));
  const groups = new Set((s.slots ?? []).map((x) => x.group)).size;
  const rows = s.requests
    .slice()
    .sort((a, b) => (a.state === "queued") - (b.state === "queued") || a.id - b.id); // running first, then the queue in arrival order
  const grid = (cls, cells) => h("div", { class: `dv-rrow ${cls}` }, cells.map(([t, c]) => rcell(t, c)));
  return h(
    "div",
    { class: "dv-recent" },
    grid("head", LIVE_COLS),
    ...rows.map((r) => {
      const x = slotOf.get(r.id);
      const queued = r.state === "queued";
      return h(
        "div",
        { class: "dv-rrow" },
        rcell(r.id == null ? "n/a" : `#${r.id}`),
        h("span", {}, chip(queued ? "queued" : x ? `slot ${groups > 1 ? `${x.group}.${x.slot}` : x.slot}` : r.state, `st-${r.state}`, queued ? "waiting for a slot" : undefined)),
        rcell(r.endpoint ?? "n/a", "hide-narrow"),
        rnum(r.prompt_tokens, tokens),
        rnum(r.generated, (v) => String(Math.round(v))),
        rnum(r.ttft_ms, (v) => ms(v), "hide-narrow"),
        rnum(r.tok_s, (v) => v.toFixed(1), "hide-narrow"),
        rcell(queued ? `waiting ${duration(r.age_ms / 1e3)}` : duration(r.age_ms / 1e3)),
      );
    }),
  );
}

/** One row per context slot. Uses the server's slots when it reports them (#1406 r2), else
 *  places the running requests in order and shows the rest free. */
const hasSlots = (s) => Array.isArray(s.slots) && s.slots.length > 0;

/** The body of the Slots card's requests view: the live rows (in flight and queued), then the
 *  finished ones the engine logged, newest first. Both empty only on a server with no traffic. */
function requestsRows(s) {
  const live = s.requests.length ? liveRows(s) : empty("Nothing in flight or queued right now.");
  // Newest request first, by request number: the arrival order of the `request done` lines is
  // completion order, and with deep prefills in the batch that shuffles a row's neighbours every
  // time a request lands, which reads as the table jumping.
  const all = finishedByRequest(dash.finished());
  const pages = Math.max(1, Math.ceil(all.length / RECENT_PAGE));
  finishedPage = Math.min(Math.max(finishedPage, 0), pages - 1);
  const shown = all.slice(finishedPage * RECENT_PAGE, finishedPage * RECENT_PAGE + RECENT_PAGE);
  const done = all.length ? recentRows(shown) : empty("No request has finished since the logs were opened.");
  // The TG/PP line: what the engine has really computed (generated tokens, and prompt
  // tokens read — the server's counters exclude prefix-cache hits and revived chats) and
  // the same 10 s window the headline tiles use. This is the Decode/Prefill pair folded into
  // the request view.
  const e = s.engine ?? {};
  const sum = (k, v, tip) => h("span", { class: "s", title: tip }, h("b", {}, k), " ", v);
  const head = h(
    "div",
    { class: "dv-rhead" },
    h("h4", {}, `In flight · ${s.requests.filter((r) => r.state !== "queued").length} running, ${s.requests.filter((r) => r.state === "queued").length} queued`),
    h(
      "div",
      { class: "dv-rsum" },
      sum("TG", tokens(e.generated_tokens ?? 0), "Tokens generated since the server booted, all requests together."),
      sum("PP", tokens(e.prompt_tokens ?? 0), "Prompt tokens actually read since boot: prefix-cache hits and revived chats are not counted."),
      sum("TG/s", fixed(dash.decodeRate(), 1), "Aggregate decode rate over the last 10 s: the engine's tokens over the seconds a stream was decoding in."),
      sum("PP/s", fixed(dash.prefillRate(), 0), "Aggregate prefill rate over the last 10 s: prompt tokens over its prefill seconds."),
    ),
  );
  return h(
    "div",
    { class: "dv-rview" },
    head,
    live,
    h(
      "div",
      { class: "dv-rhead" },
      h("h4", {}, `Finished · ${all.length}`),
      pages > 1
        ? h(
            "div",
            { class: "dv-rfin-nav" },
            h("button", { type: "button", class: "dv-recent-btn", disabled: finishedPage === 0, title: "Newer finished requests", onclick: () => { finishedPage--; schedule(); } }, "‹"),
            h("span", {}, `${finishedPage + 1} / ${pages}`),
            h("button", { type: "button", class: "dv-recent-btn", disabled: finishedPage >= pages - 1, title: "Older finished requests", onclick: () => { finishedPage++; schedule(); } }, "›"),
          )
        : null,
    ),
    done,
  );
}

function slotRows(s) {
  if (hasSlots(s)) {
    const byId = new Map(s.requests.map((q) => [q.id, q]));
    const groups = new Set(s.slots.map((x) => x.group)).size;
    return s.slots.map((x) => ({
      slot: groups > 1 ? `${x.group}.${x.slot}` : x.slot,
      state: x.state,
      tokens: x.context_tokens,
      idle_s: x.state === "warm" && x.age_ms != null ? x.age_ms / 1e3 : null,
      req:
        x.request == null
          ? null
          : (byId.get(x.request) ?? { id: x.request, prompt_tokens: x.prompt_tokens, generated: x.generated ?? 0, tok_s: x.tok_s, ttft_ms: x.ttft_ms, age_ms: x.age_ms ?? 0 }),
    }));
  }
  const running = s.requests.filter((r) => r.state !== "queued");
  const rows = running.map((r, i) => ({ slot: null, state: r.state, req: r }));
  for (let i = rows.length; i < s.header.max_seqs; i++) rows.push({ slot: null, state: "free" });
  return rows;
}

function drawSlots(s) {
  if (!s) return setCard("slots", card("slots", "Slots", { cls: "wide" }));
  if (slotsView === "requests") {
    const right = h(
      "div",
      { class: "dv-slot-right" },
      h("button", { type: "button", class: "dv-recent-btn", onclick: toggleSlotsView, title: "Back to the context slots" }, "Slots View"),
    );
    return setCard("slots", card("slots", "Requests", { cls: "wide", right }, requestsRows(s)));
  }
  const rows = slotRows(s);
  const ctx = s.header.ctx_size;
  const count = (st) => rows.filter((r) => (st === "busy" ? r.state === "prefill" || r.state === "decode" : r.state === st)).length;
  const queued = s.requests.filter((r) => r.state === "queued");
  const tiles = rows.slice(0, 64).map((r, i) => {
    const q = r.req;
    const held = r.tokens ?? (q ? (q.prompt_tokens ?? 0) + q.generated : 0);
    // Every tile is numbered. From a server that reports its slots the number is the engine's;
    // from an older one the running requests are placed in order (the note says so).
    const label = r.slot ?? i;
    const body =
      r.state === "free"
        ? [h("div", { class: "dv-slot-free" }, "ready for a new request")]
        : [
            h("div", { class: "ctx" }, meter(ctx ? held / ctx : 0, { cls: `st-${r.state}`, title: `${held} of ${ctx} tokens` }), h("span", {}, `${tokens(held)} / ${tokens(ctx)}`)),
            r.state === "warm"
              ? h(
                  "div",
                  { class: "facts" },
                  h("span", {}, "kept for the next message"),
                  q?.prompt_tokens != null ? h("span", {}, h("b", {}, tokens(q.prompt_tokens)), " in · ", h("b", {}, String(q.generated ?? 0)), " out") : null,
                  r.idle_s != null ? h("span", {}, "idle ", h("b", {}, duration(r.idle_s))) : null,
                )
              : h(
                  "div",
                  { class: "facts" },
                  h("span", {}, h("b", {}, q?.tok_s == null ? "–" : q.tok_s.toFixed(1)), " tok/s"),
                  h("span", {}, "TTFT ", h("b", {}, ms(q?.ttft_ms))),
                  h("span", {}, h("b", {}, tokens(q?.prompt_tokens ?? 0)), " in · ", h("b", {}, String(q?.generated ?? 0)), " out"),
                  h("span", {}, duration((q?.age_ms ?? 0) / 1e3)),
                ),
          ];
    return h(
      "div",
      { class: `dv-slot st-${r.state}` },
      h("div", { class: "head" }, h("span", { class: "n" }, `slot ${label}`), chip(r.state, `st-${r.state}`), q ? h("span", { class: "req", title: "request number (also in the logs)" }, `#${q.id}`) : null),
      ...body,
    );
  });
  const right = h(
    "div",
    { class: "dv-slot-right" },
    h("div", { class: "dv-legend" }, chip(`${count("busy")} busy`, "st-decode"), chip(`${count("warm")} warm`, "st-warm"), chip(`${count("free")} free`, "st-free")),
    h("button", { type: "button", class: "dv-recent-btn", onclick: toggleSlotsView, title: "All requests: in flight and queued, then the finished ones with their wall-time split" }, "Requests View"),
  );
  setCard(
    "slots",
    card(
      "slots",
      "Slots",
      { cls: "wide", right },
      (() => { const g = h("div", { class: "dv-slots" }, tiles); g.style.setProperty("--n", String(evenCols(tiles.length))); return g; })(),
      queued.length ? h("div", { class: "dv-queue" }, `${queued.length} queued: `, queued.map((q) => chip(`#${q.id} ${duration(q.age_ms / 1e3)}`))) : null,
      hasSlots(s) ? null : h("p", { class: "dv-note" }, "This server does not report its slots yet, so requests are listed in order: the real slot numbers and warm chats appear with the server update."),
    ),
  );
}

/** The 60 s / 10 min switch shared by every card with a chart; all of them follow one window. */
function windowToggle() {
  return h(
    "div",
    { class: "dv-seg", role: "group", "aria-label": "Chart window" },
    [["minute", "60 s"], ["ten", "10 min"]].map(([k, t]) =>
      h("button", { type: "button", "aria-pressed": String(chartWindow === k), onclick: () => ((chartWindow = k), schedule()) }, t),
    ),
  );
}

function stat(label, value, sub) {
  return h("div", { class: "dv-stat" }, h("div", { class: "label" }, label), h("div", { class: "value" }, value), sub ? h("div", { class: "sub" }, sub) : null);
}

function drawKv(s) {
  if (!s) return setCard("kv", card("kv", "KV cache"));
  const hd = s.header, e = s.engine;
  const used = e.kv_blocks_total > 0 ? e.kv_blocks_used / e.kv_blocks_total : null;
  const all = e.prompt_tokens + e.prefix_cache_hit_tokens;
  const hit = all > 0 ? (e.prefix_cache_hit_tokens * 100) / all : null;
  const warm = s.engine.warm ?? (hasSlots(s) ? s.slots.filter((x) => x.state === "warm").length : null);
  setCard(
    "kv",
    card(
      "kv",
      "KV cache",
      {},
      h("div", { class: "dv-row" }, h("span", {}, "blocks in use"), h("b", {}, `${e.kv_blocks_used} / ${e.kv_blocks_total}`), h("span", { class: "dim" }, pct(used == null ? null : used * 100))),
      meter(used),
      h(
        "div",
        { class: "dv-stats" },
        stat("VRAM", `${tokens(hd.kv_device_tokens)} tok`),
        stat("host", `${tokens(hd.kv_host_tokens)} tok`),
        stat("prefix hits", pct(hit), `${tokens(e.prefix_cache_hit_tokens)} tok reused`),
        stat("warm chats", warm == null ? "n/a" : String(warm), hd.kv_types ?? null),
      ),
    ),
  );
}

function drawSpec(s) {
  if (!s) return setCard("spec", card("spec", "Speculative decoding"));
  const hd = s.header, sp = s.engine.spec;
  if (!hd.spec || hd.spec === "none") return setCard("spec", card("spec", "Speculative decoding", {}, empty("off (no --spec)")));
  // The headline is the acceptance rate: what share of the drafts the target kept. The per-step
  // token count follows from it and the depth, so it is not worth its own number.
  const live = dash.rates?.acceptRate ?? null;
  const drafted = sp.by_position.reduce((a, [d]) => a + d, 0);
  const all = drafted > 0 ? Math.min(sp.by_position.reduce((a, [, ac]) => a + ac, 0) / drafted, 1) : null;
  const pos = sp.by_position.map(([d, a]) => (d > 0 ? a / d : null));
  const bars = h(
    "div",
    { class: "dv-bars" },
    pos.map((f, i) =>
      h(
        "div",
        { class: "b", title: f == null ? `draft ${i + 1}: no drafts yet` : `draft ${i + 1}: ${(f * 100).toFixed(0)}% accepted` },
        h("div", { class: "col" }, h("div", { class: "fill", style: { height: `${((f ?? 0) * 100).toFixed(0)}%` } })),
        h("span", {}, String(i + 1)),
      ),
    ),
  );
  setCard(
    "spec",
    card(
      "spec",
      "Speculative decoding",
      { right: chip(`${hd.spec} ${specDepth(hd.spec_k)}`) },
      h("div", { class: "dv-row big" }, h("b", { class: "decode" }, pct(live == null ? null : live * 100)), h("span", {}, "accepted"), h("span", { class: "dim" }, `all ${pct(all == null ? null : all * 100)} · depth ${fixed(dash.rates?.draftedPerStep ?? (sp.steps > 0 ? sp.drafted / sp.steps : null), 1)}`)),
      pos.length ? [h("div", { class: "dv-caption" }, "accepted by draft position"), bars] : empty("no drafts yet"),
    ),
  );
}

function drawMoe(s) {
  if (!s) return setCard("moe", card("moe", "MoE experts"));
  const hd = s.header, e = s.engine;
  if (hd.expert_mode == null && e.expert_cache_slots === 0) return setCard("moe", card("moe", "MoE experts", {}, empty("dense model: no experts")));
  const all = e.expert_cache_hits + e.expert_cache_misses;
  const total = all > 0 ? e.expert_cache_hits / all : null;
  const r = dash.rates;
  const live = r?.expertHitRate ?? null;
  setCard(
    "moe",
    card(
      "moe",
      "MoE experts",
      { right: hd.expert_mode ? chip(hd.expert_mode) : null },
      e.expert_cache_slots > 0
        ? [
            h("div", { class: "dv-row" }, h("span", {}, "cache hit rate"), h("b", {}, pct(live == null ? null : live * 100)), h("span", { class: "dim" }, `all ${pct(total == null ? null : total * 100)}`)),
            meter(live ?? total ?? 0, { cls: "good" }),
            h("div", { class: "dv-stats" }, stat("resident", `${e.expert_cache_slots} slots`, `${e.expert_cache_layers} layers`), stat("read (model bytes)", `${gb(r?.expertStreamGbS ?? 0)} GB/s`)),
          ]
        : h("div", { class: "dv-stats" }, stat("resident", "all experts", "no expert cache")),
    ),
  );
}

function drawConv(s) {
  if (!s) return setCard("conv", card("conv", "Cold tier"));
  const c = s.engine.conv_tier;
  if (!c) return setCard("conv", card("conv", "Cold tier", {}, empty("no --conv-disk tier")));
  const r = dash.rates;
  const cr = r?.conv;
  const gib = (b) => `${(b / 2 ** 30).toFixed(1)} GiB`;
  const over = c.cap_bytes > 0 && c.held_bytes > c.cap_bytes;
  const frac = c.cap_bytes > 0 ? c.held_bytes / c.cap_bytes : null;
  const cacheAll = (c.state_cache_hit ?? 0) + (c.state_cache_miss ?? 0);
  const disk = s.header?.conv_disk_desc;
  const step = chartWindow === "minute" ? 1 : 10;
  const io = chart(
    "conv-io",
    [
      { name: "read", cls: "read", area: false, unit: "GB/s", digits: 2, data: dash.series((p) => p.disk?.read)[chartWindow] },
      { name: "write", cls: "write", area: false, unit: "GB/s", digits: 2, data: dash.series((p) => p.disk?.write)[chartWindow] },
    ],
    step,
    1200,
  );
  setCard(
    "conv",
    card(
      "conv",
      disk ? `Cold tier (${disk})` : "Cold tier",
      { right: over ? chip("over cap", "bad") : null },
      h(
        "div",
        { class: "dv-convbody" },
        h(
          "div",
          {},
          h(
            "div",
            { class: "dv-row" },
            h("span", {}, "index held"),
            h("b", {}, gib(c.held_bytes)),
            h("span", { class: "dim" }, `of ${gib(c.cap_bytes)}`),
          ),
          meter(frac ?? 0, { cls: over ? "bad" : null, title: over ? "over cap: the next trim evicts least-recently-used entries" : undefined }),
          h(
            "div",
            { class: "dv-stats" },
            stat("revives", String(c.walks), `${c.chains_present} found on disk`),
            stat("hydrate", cr?.hydrateGbS != null ? `${gb(cr.hydrateGbS)} GB/s` : "-", cr?.hydrateBytesPerWalk ? `${gib(cr.hydrateBytesPerWalk)} per walk` : null),
            stat("state cache", gib(c.state_cache_bytes), cacheAll ? `${pct(((c.state_cache_hit ?? 0) / cacheAll) * 100)} all` : null),
            stat("writer queue", gib(c.pending_bytes), c.dumps_backpressured ? `${c.dumps_backpressured} backpressured` : null),
          ),
        ),
        h(
          "div",
          { class: "dv-convio" },
          h("div", { class: "dv-caption dv-caption-toggle" }, "Disk read / write", windowToggle()),
          h(
            "div",
            { class: "dv-chart-legend" },
            h("span", {}, h("i", { class: "read" }), "read"),
            h("span", {}, h("i", { class: "write" }), "write"),
          ),
          io,
        ),
      ),
    ),
  );
}

function drawGpus(s) {
  const host = s?.host_gpus ?? [];
  const wide = (s?.gpus.length ?? 1) + host.length > 1 ? "wide" : "";
  if (!s) return setCard("gpus", card("gpus", "GPUs", { cls: wide }));
  const why = dash.hwMissing();
  if (why) return setCard("gpus", card("gpus", gpusTitle(s), { cls: wide }, empty(why)));
  const gib = (b) => (b / 2 ** 30).toFixed(1);
  const tile = (g, idle) => {
    const k = gpuKey(g);
    const sm = g.sm_busy_pct;
    const vram = g.vram_used != null && g.vram_total != null ? g.vram_used / g.vram_total : null;
    const pk = dash.peak(`sm:${k}`);
    return h(
      "div",
      { class: `dv-gpu${idle ? " idle" : ""}`, title: idle ? "The engine does not run on this GPU" : null },
      h(
        "div",
        { class: "head" },
        h("b", {}, gpuLabel(g)),
        g.numa_node == null ? null : h("span", { class: "dim", title: "NUMA node (sysfs)" }, `n${g.numa_node}`),
        h("span", { class: "name", title: g.name }, g.name ?? ""),
      ),
      h("div", { class: "dv-row" }, h("span", {}, "compute"), h("b", {}, pct(sm)), h("span", { class: "dim" }, pk == null ? "peak —" : `peak ${fixed(pk, 0)}%`)),
      meter(sm == null ? 0 : sm / 100, { peak: pk == null ? null : pk / 100 }),
      h(
        "div",
        { class: "dv-row" },
        h("span", {}, "VRAM"),
        h("b", {}, vram != null ? `${gib(g.vram_used)} / ${gib(g.vram_total)} GiB` : g.unified ? "unified" : "n/a"),
      ),
      vram == null
        ? null
        : g.vram_parts == null
          ? meter(vram, { cls: idle ? "other" : "noscale", title: idle ? "held by other processes" : "this engine reports no per-holder split" })
          : vramBar(g, gib),
      (() => {
        const pow = g.power_w == null ? "n/a" : `${g.power_w.toFixed(0)} W`;
        const max = fixed(dash.max(`power:${k}`), 0);
        const clk = g.sm_clock_mhz == null ? "n/a" : `${g.sm_clock_mhz} MHz`;
        const mem = g.mem_clock_mhz == null ? null : `mem ${g.mem_clock_mhz} MHz`;
        return h(
          "div",
          { class: "dv-gpuline" },
          h("span", { title: `power · max ${max} W since the page opened` }, pow),
          h("span", { class: "dim" }, "·"),
          h("span", { title: "share of time the memory did anything" }, `mem ${pct(g.mem_busy_pct)}`),
          h("span", { class: "dim" }, "·"),
          h("span", { title: mem ? `SM clock · ${mem}` : "SM clock" }, clk),
        );
      })(),
    );
  };
  const tiles = [...s.gpus.map((g) => tile(g, false)), ...host.map((g) => tile(g, true))];
  const grid = h("div", { class: "dv-gpus" }, tiles);
  grid.style.setProperty("--n", String(evenCols(tiles.length)));
  const split = s.gpus.some((g) => g.vram_parts != null);
  const toggle = h(
    "button",
    {
      type: "button",
      class: "dv-fold",
      "aria-pressed": String(linksOpen),
      onclick: () => {
        linksOpen = !linksOpen;
        prefWrite("legion.dash.links", linksOpen ? "1" : "0");
        schedule();
      },
    },
    linksOpen ? "links ▴" : "links ▾",
  );
  setCard(
    "gpus",
    card(
      "gpus",
      gpusTitle(s),
      { cls: wide, right: toggle },
      grid,
      split ? vramLegend() : null,
      linksOpen ? h("div", { class: "dv-gpulinks" }, h("div", { class: "dv-caption" }, "Links", windowToggle()), linkCharts()) : null,
    ),
  );
}

/** VRAM split by purpose: what Legion holds, what else holds, then the free track. */
const VRAM_PARTS = [
  ["weights", "w", "model weights"],
  ["kv", "kv", "KV cache"],
  ["states", "st", "recurrent states"],
  ["experts", "ex", "expert cache"],
  ["compute", "cp", "compute buffers"],
];
function vramBar(g, gib) {
  const used = g.vram_used;
  const p = g.vram_parts || {};
  const held = VRAM_PARTS.reduce((a, [k]) => a + (p[k] || 0), 0);
  const other = Math.max(used - held, 0);
  const total = g.vram_total;
  const seg = (cls, b, name) =>
    b > 0 ? h("div", { class: `seg ${cls}`, style: { flexGrow: b }, title: `${name}: ${gib(b)} GiB` }) : null;
  return h(
    "div",
    {
      class: "dv-vram",
      title: `Legion ${gib(held)} · other ${gib(other)} · free ${gib(Math.max(total - used, 0))} GiB of ${gib(total)}`,
    },
    [
      ...VRAM_PARTS.map(([k, cls, name]) => seg(cls, p[k] || 0, name)),
      seg("other", other, "other process"),
      seg("free", Math.max(total - used, 0), "free"),
    ]
  );
}
function vramLegend() {
  return h(
    "div",
    { class: "dv-chart-legend" },
    [
      ...VRAM_PARTS.map(([, cls, name]) => h("span", {}, h("i", { class: `v-${cls}` }), name)),
      h("span", {}, h("i", { class: "v-other" }), "other process"),
      h("span", {}, h("i", { class: "v-free" }), "free"),
    ]
  );
}

/** Host RAM split by holder: what Legion holds by use, what else holds, page cache, free.
 *  One row per NUMA node when sysfs reports them, one row for the host when it does not. */
const RAM_PARTS = [
  ["experts", "ex", "expert arena"],
  ["kv", "kv", "KV host tier"],
  ["states", "st", "saved states"],
  ["weights", "w", "host weights"],
  ["tp", "tp", "TP buffers"],
];
/** The RAM card: host memory split by holder (one row per NUMA node when sysfs reports them),
 *  then the memory-bandwidth chart — one card, RAM on top, bandwidth under it. */
function drawRam(s) {
  const rows = s?.ram ?? [];
  if (!s) return setCard("ram", card("ram", "RAM", { cls: "wide" }));
  if (!rows.length) return setCard("ram", card("ram", "RAM", { cls: "wide" }, empty("host RAM not reported"), memorySection()));
  const gib = (b) => (b / 2 ** 30).toFixed(1);
  const partTotal = (p) => RAM_PARTS.reduce((a, [k]) => a + (p?.[k] || 0), 0);
  const bar = (r) => {
    const legion = partTotal(r.legion);
    const other = Math.max(r.total - r.free - r.cache - legion, 0);
    const seg = (cls, b, name, label) =>
      b > 0
      ? h("div", { class: `seg ${cls}`, style: { flexGrow: String(b) }, title: `${name}: ${gib(b)} GiB` }, label)
      : null;
    const share = (b) => (b * 100) / Math.max(r.total, 1);
    const label = (cls, b, name) => (share(b) >= 8 ? `${cls} ${Math.round(share(b))}%` : "");
    return h(
      "div",
      { class: "dv-ram", title: `Legion ${gib(legion)} · free ${gib(r.free)} of ${gib(r.total)} GiB` },
      [
        ...RAM_PARTS.map(([k, cls, name]) => seg(cls, r.legion?.[k] || 0, name, label(cls, r.legion?.[k] || 0, name))),
        seg("other", other, "other process", label("other", other)),
        seg("cache", r.cache, "page cache", label("cache", r.cache)),
        seg("free", r.free, "free", label("free", r.free)),
      ]
    );
  };
  const lone = rows.length === 1 && rows[0].node == null; // a single-node host: the whole machine
  const nodeName = (n) => (n == null ? (lone ? "RAM" : "unbound") : `node ${n}`);
  const grid = h(
    "div",
    { class: "dv-ramgrid" },
    rows.map((r) =>
      h(
        "div",
        { class: "dv-ramrow" },
        h("span", { class: "dv-ramname", title: r.node == null ? "the whole host (no NUMA split reported)" : "memory node (sysfs)" }, nodeName(r.node)),
        bar(r),
        h("span", { class: "dv-ramnum" }, `Legion ${gib(partTotal(r.legion))} / ${gib(r.total)} GiB`),
      )
    ),
  );
  setCard("ram", card("ram", "RAM", { cls: "wide" }, grid, ramLegend(), memorySection()));
}
function ramLegend() {
  return h(
    "div",
    { class: "dv-chart-legend" },
    [
      ...RAM_PARTS.map(([, cls, name]) => h("span", {}, h("i", { class: `v-${cls}` }), name)),
      h("span", {}, h("i", { class: "v-other" }), "other process"),
      h("span", {}, h("i", { class: "r-cache" }), "page cache"),
      h("span", {}, h("i", { class: "r-free" }), "free"),
    ]
  );
}

function memorySection() {
  const s = dash.snap;
  if (!s) return null;
  const why = dash.hwMissing();
  if (why) return h("div", { class: "dv-memsec" }, h("div", { class: "dv-caption" }, "Memory bandwidth"), empty(why));
  const dials = dash.memoryDials();
  if (!dials.length) return h("div", { class: "dv-memsec" }, h("div", { class: "dv-caption" }, "Memory bandwidth"), empty("no local GPU"));
  const step = chartWindow === "minute" ? 1 : 10;
  const series = dials.map((d, i) => ({
    name: d.title,
    cls: `c${i % 8}`,
    area: false,
    unit: "GB/s",
    digits: 1,
    data: dash.series((p) => p.mem?.[d.key])[chartWindow],
  }));
  const legend = h(
    "div",
    { class: "dv-chart-legend" },
    series.map((x) => h("span", { title: dials.find((d) => d.title === x.name)?.gpm ? "measured (GPM)" : "estimated from Legion's bytes (no bandwidth counter on this GPU)" }, h("i", { class: x.cls }), x.name)),
  );
  return h(
    "div",
    { class: "dv-memsec" },
    h("div", { class: "dv-caption dv-caption-toggle" }, "Memory bandwidth", windowToggle()),
    legend,
    chart("mem-bw", series, step, 1200),
    h("p", { class: "dv-note" }, "One line per GPU. Measured where the counters exist (GPM); estimated from the bytes Legion's steps must read where the GPU exposes no bandwidth counter (NVIDIA added it on Hopper)."),
  );
}

/** The link charts (the old Links card's body): one chart per kind, one line per endpoint.
 *  Drawn at the bottom of the GPUs card, behind a toggle that keeps them off the page by
 *  default so the GPU grid stays compact. */
function linkCharts() {
  const links = dash.links();
  if (!links.length) return empty("no links reported");
  const step = chartWindow === "minute" ? 1 : 10;
  // One chart per link kind (NVLink CPU, PCIe, ...), one line per GPU endpoint.
  const groups = new Map();
  for (const l of links) {
    if (!groups.has(l.kind)) groups.set(l.kind, []);
    groups.get(l.kind).push(l);
  }
  const charts = [...groups.entries()].map(([kind, ls]) => {
    const series = ls.map((l, i) => ({
      name: l.name.replace(` ${kindLabel(kind)}`, ""),
      cls: `c${i % 8}`,
      area: false,
      unit: "GB/s",
      digits: 1,
      data: dash.series((p) => p.lk?.[l.key])[chartWindow],
    }));
    const scale = ls.find((l) => l.fullScale != null)?.fullScale;
    return h(
      "div",
      {},
      h("div", { class: "dv-link-head" }, h("b", {}, kindLabel(kind)), h("span", { class: "dim" }, scale == null ? "no full scale" : `${gb(scale)} GB/s each way`)),
      chart(`lk-${kind}`, series, step, groups.size === 1 ? 1200 : 600),
    );
  });
  return h(
    "div",
    {},
    h("div", { class: "dv-chart-pair" }, charts),
    h("p", { class: "dv-note" }, "Combined RX+TX per link, one line per endpoint. Where no hardware counter exists (C2C), the line is the model bytes Legion's steps must read over the link per second of step time; a remote rank's link has neither and draws no line."),
  );
}

// ---------- Logs ----------

/** The logs live in a drawer that slides in from the right as its own column: opening it takes
 *  the width from the dashboard rather than covering it. The floating button opens and closes
 *  it, and the choice survives reloads. */
function logsDrawer() {
  const chips = h(
    "div",
    { class: "dv-seg levels", role: "group", "aria-label": "Lowest log level shown" },
    LEVELS.map((name, i) =>
      h(
        "button",
        {
          type: "button",
          "data-level": i + 1,
          "aria-pressed": String(i + 1 === level),
          title: `${name} and more severe`,
          onclick: (e) => {
            level = i + 1;
            e.currentTarget.parentElement.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.level) === level)));
            logsDirty = logsRedraw = true;
            schedule();
          },
        },
        name,
      ),
    ),
  );
  const input = h("input", { type: "search", placeholder: "Search logs", "aria-label": "Search logs", oninput: (e) => ((search = e.target.value), (logsDirty = logsRedraw = true), schedule()) });
  input.value = search;
  const followBtn = h(
    "button",
    {
      type: "button",
      class: "follow",
      "aria-pressed": String(follow_),
      title: "Keep the newest line in view",
      onclick: (e) => {
        follow_ = !follow_;
        e.currentTarget.setAttribute("aria-pressed", String(follow_));
        logsDirty = logsRedraw = true;
        schedule();
      },
    },
    "Follow",
  );
  return h(
    "aside",
    { class: `dv-logs-drawer${logsOpen ? "" : " closed"}`, "data-card": "logs" },
    h("header", {}, h("h3", {}, "Logs"), h("span", { class: "dim", "data-slot": "logcount" })),
    h("div", { class: "dv-log-tools" }, chips, input, followBtn),
    h("div", { class: "dv-log", "data-slot": "logs", tabindex: "0", role: "log", "aria-label": "Server log" }),
  );
}

const clock = (t) => new Date(t).toLocaleTimeString([], { hour12: false });

function drawLogs() {
  logsDirty = logsRedraw = false;
  const list = logsDrawerEl?.querySelector('[data-slot="logs"]') ?? null;
  if (!list) return;
  const lines = dash.visibleLogs(level, search);
  const shown = lines.slice(-LOG_SHOWN);
  list.replaceChildren(
    ...shown.map((l) =>
      h(
        "div",
        { class: "dv-line", "data-level": levelRank(l.level) },
        h("span", { class: "t" }, clock(l.time_ms)),
        h("span", { class: "lv" }, l.level),
        h("span", { class: "tg", title: l.target }, l.target.split("::").pop()),
        h("span", { class: "msg" }, l.message),
      ),
    ),
  );
  const count = logsDrawerEl.querySelector('[data-slot="logcount"]');
  if (count) count.textContent = lines.length > shown.length ? `newest ${shown.length} of ${lines.length}` : `${lines.length} lines`;
  if (follow_) list.scrollTop = list.scrollHeight;
}

// ---------- Help ----------

function helpCard() {
  const items = [
    "Peak: the highest value in the last 10 seconds. Max: the highest since this page opened (a server restart keeps it; Reset max clears it).",
    "Reset: the view starts now — the charts, the log lines and the finished list show only what happened after it, and the maxes and peaks start over. Nothing is thrown away: the server keeps ten minutes of snapshots and every reload pulls from them, so a reload of a reset view shows the minutes since the reset, not an empty page.",
    "A reload never loses the charts: the history behind them lives on the server (GET /v1/stats/history), and this page pulls it when it opens, when a dropped stream reconnects and when the view resumes. Pause freezes the drawing only.",
    "Slots: one per --max-seqs. Busy slots run a request; warm slots keep a finished chat's context so its next message starts instantly; free slots are empty.",
    "Slots · Requests View: the card switches to all requests — every in-flight and queued row of the snapshot (a queued row carries its wait), then the finished ones newest request first, numbered by the engine rather than by the order they happened to finish in (a deep prefill finishes after the requests admitted behind it), with queue, revive, prefill, decode and preempt splitting the wall-time bar (revive and preempt need an engine that logs them; older servers show the three-phase split).",
    "Memory bandwidth: measured where the GPU has bandwidth counters (Hopper and newer, via GPM). Elsewhere it is estimated from the bytes Legion's steps read. “Memory busy” is the share of time the memory did anything, not a share of its bandwidth.",
    "Links: RX and TX against the link's speed each way; without a counter one bar shows Legion's own bytes. TP net counts Legion's own frames (no NIC counters).",
    "Hardware cards say n/a when NVML is missing or sees no GPU; unified memory (GB10) has no VRAM of its own.",
    "Access: this page reads /v1/stats/stream and /v1/logs/stream with the server's --admin-key, set in the settings dialog next to the chat's API key; a server without one answers only its own machine.",
  ];
  return h("details", { class: "dv-card wide help" }, h("summary", {}, "How to read this page"), h("ul", {}, items.map((t) => h("li", {}, t))));
}
