// Render guard for the monitoring panel: runs tick() over synthetic payloads so the tile
// branches (request median present / absent, ITL hole, drafting switched off, quota
// exceeded, stale sample) are exercised without a live engine.
//
//   node tools/ac922/test_panel_render.js          # needs node, run from the repo root
//
// It fails loudly on a ReferenceError - the class of mistake that a syntax-only check
// (`node --check`) cannot see, since the tiles read fields added on the python side.
const fs = require("fs");
const path = require("path");

const html = fs.readFileSync(path.join(__dirname, "perf_panel.html"), "utf8");
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
if (scripts.length !== 1) throw new Error("expected one script block, found " + scripts.length);

const ctxStub = new Proxy({}, { get: (t, k) => (k === "canvas" ? {} : () => ({})) });
/* CSS invariants the JS render cannot see.  The host bar drew as a hairline because a span
   is inline and an inline box ignores height - the payload was complete, the markup was
   right, and only the stylesheet was wrong, so the shape tests would never have caught it. */
const STYLE = (html.match(/<style>([\s\S]*?)<\/style>/) || [, ""])[1];
const CSS = [
  [/#hostplan \.bar\s*\{[^}]*display:block/, "the host bar must be a block or its height is ignored"],
  [/#gpus \.vrow\s*\{[^}]*display:(flex|grid)/, "the per-card row must be flex or grid or its bar height is ignored"],
  [/--m-weights:[^;]*light-dark\(/, "plan colours resolve in both schemes, not one"],
];
let cssBad = CSS.filter(([re]) => !re.test(STYLE));
if (cssBad.length) {
  console.log("CSS-FAIL: " + cssBad.map(m => m[1]).join(" | "));
  process.exit(1);
}
const els = {};
function el(id) {
  if (!els[id]) els[id] = { id, innerHTML: "", textContent: "", className: "", hidden: false,
    style: {}, clientWidth: 600, width: 0, height: 0,
    getContext: () => ctxStub, insertAdjacentHTML: (pos, s) => { els[id].innerHTML += s; },
    appendChild() {}, setAttribute() {} };
  return els[id];
}
global.document = { getElementById: el, createElement: () => el("dyn" + Math.random()),
  body: el("body"), documentElement: { style: {} }, querySelectorAll: () => [],
  addEventListener() {} };
global.localStorage = { getItem: () => null, setItem() {} };
global.addEventListener = () => {};
global.devicePixelRatio = 1;
global.location = { pathname: "/monitoring/", port: "8090", protocol: "http:", hostname: "ac922" };
// Distinct colours per CSS variable, so a colour-class assertion (a starved row in red) can
// actually distinguish the branches instead of seeing one grey for everything.
const PAL = { acc: "rgb(34, 197, 94)", amb: "rgb(245, 158, 11)", err: "rgb(239, 68, 68)",
              dim: "rgb(136, 136, 136)", line: "rgb(60, 60, 60)",
              "amb": "rgb(255, 178, 63)", "acc": "rgb(111, 240, 134)", "err": "rgb(239, 68, 68)", "dim": "rgb(136, 136, 136)",
              "m-weights": "rgb(201, 168, 255)", "m-kv": "rgb(86, 217, 234)",
              "m-expert": "rgb(111, 240, 134)", "m-compute": "rgb(127, 178, 255)",
              "m-other": "rgb(147, 164, 184)", "m-drift": "rgb(240, 160, 255)" };
global.getComputedStyle = (e) => ({
  color: e && e.style && e.style.color
    ? (e.style.color.replace(/var\(--([\w-]+)\)/, (m, n) => PAL[n] || "") || e.style.color)
    : "" });
const timers = [];
global.setInterval = (fn, ms) => { timers.push(fn); return 1; };

let payload = null;
global.fetch = async () => ({ json: async () => payload });

/* The engine's own boot memory plan, transcribed from a production log rather than invented,
   because a fixture written from imagination tests the imagination.  part CUDA{n} maps to
   CUDA_VISIBLE_DEVICES read left to right, so CUDA3 is physical card 4. */
const MEMPLAN = {
  ts: "2026-12-01T07:19:59Z", parts: ["CUDA0", "CUDA1", "CUDA2", "CUDA3"],
  cuda: "0,1,3,4", cards: 4,
  // read off this box: two CPU nodes of DDR, plus the six CPU-less nodes that are V100 HBM
  // mapped into the address space.  MemTotal counts both; the bar may only divide by one.
  mem: { ddr_mib: 453895.7, hmm_mib: 92160.0,
    nodes: [[0, 192169.4, true], [8, 261726.3, true], [250, 15360.0, false],
      [251, 15360.0, false], [252, 15360.0, false], [253, 15360.0, false],
      [254, 15360.0, false], [255, 15360.0, false]] },
  host: { expert_host_mib: 76000, kv_host_tier_mib: 23904, ngram_table_mib: 27465,
    host_weights_mib: 644, saved_states_mib: 453, compute_spill_max_mib: 2150,
    tp_buffers_mib: 0, kv_spill_max_mib: 0, host_available_mib: 170852 }
};
const PLAN = {
  CUDA0: { weights: 979, kv: 1808, expert: 7297, compute: 772, other: 3260, free: 2013 },
  CUDA1: { weights: 946, kv: 1792, expert: 8941, compute: 123, other: 2312, free: 1367 },
  CUDA2: { weights: 946, kv: 1792, expert: 8918, compute: 123, other: 2336, free: 1366 },
  CUDA3: { weights: 1694, kv: 2315, expert: 7638, compute: 123, other: 2357, free: 1354 }
};
// the exact wire shape attach_plan() emits: [[label, MiB, colour key], …] plus its totals
function planOf(part) {
  const seg = [["weights", part.weights, "weights"], ["KV pool", part.kv, "kv"],
    ["expert cache", part.expert, "expert"], ["compute", part.compute, "compute"],
    ["other", part.other, "other"]].filter(s => s[1] > 0);
  return { seg: seg, free: part.free, total: 15360, ts: MEMPLAN.ts,
    used: seg.reduce((a, s) => a + s[1], 0) };
}

// ---- shapes the panel must survive, each one a case that has been wrong before ----
const SHAPES = {
  "live fleet with deep-window starvation": {
    last: {
      t: 1000, inflight: 6, running: 4, waiting: 2, engine_up: true, stages: 4,
      decode_tps: 41.5, dec_ev: 2490, pp_tps: 512.3, pp_ev: 20480,
      itl_ms: 24.0, itl_n: 118, ttft_ms: 812.4, ttft_n: 6,
      rate_win: 60, tg_win: 300,
      tg_req: { n: 12, med: 2.1, mean: 9.4, lo: 0.18, hi: 31.2 },
      pp_req: { n: 12, med: 507.1, mean: 520.0, lo: 25.0, hi: 1400.0 },
      ttft_req: { n: 12, med: 16829.5, mean: 9000, lo: 600, hi: 40000 },
      link_req: { n: 12, med: 132.4, mean: 120, lo: 23.2, hi: 270.0 },
      acceptance: 0.74, acc_win: null, acc_n: 0, acc_min: 20, acc_len: 2.9, mean_k: 3,
      spec: { mode: "mtp", k: 2, depth_stop: "65536", groups: "4", min_group: "1",
              cuda: "0,1,3,4", port: 8090, name: "bin-rq :8090", pid: 3057519 },
      link_decode: 132.4, link_prefill: 31.2, bw_window: 20, bw_decode: 270, bw_prefill: 46,
      caps_link: { 0: 294 }, caps: { 0: 850 }, busy: { 0: 0.6 }, busy_prefill: { 0: 0.1 },
      ngram_hit: 0.31, prefix_hit: 1e6, kv_used: 900, kv_total: 4096, kv_preempt: 3,
      pre_rate_min: 0.4, pre_n: 2, pre_win: 300,
      tier: { gib: 664.5, quota_gib: 746, files: 12345, age: 34, rate_mibs: 71,
              medium: "NVMe", dev: "dm-0", dir: "/data/cache/conv-tier-prod", src: "engine" },
      // field names taken from a captured /api/live body, not invented: the row carries
      // idx / sm / vmem / watt, and a fixture using another name proves nothing.
      // Card 0 measures below its plan (the bar must scale in and admit it); the rest grew
      // past theirs (that surplus is a segment, not a rounding error); every row leaves
      // ~1.2 GiB unclaimed, which is the context reservation and stays grey.
      gpus: [[0, 13900], [1, 14796], [3, 14770], [4, 14908]].map(function (c, n) {
        return { idx: c[0], used: c[1] + 1188, total: 16384, sm: 55, vmem: 40, temp: 70,
          watt: 250, pcie_ok: false, rx: 0, tx: 0, own: true, other: false,
          own_mib: c[1], other_mib: 0, unclaimed: false,
          procs: [[3057519, c[1], "bin-rq :8090"]], plan: planOf(PLAN["CUDA" + n]) };
      }),
      plan: MEMPLAN,
      pcie_ok: false, disk_rd: 12, disk_wr: 71, disk_dev: "dm-0", disk_medium: "NVMe",
      disk_dir: "/data/cache/conv-tier-prod", disk_src: "engine",
      recent: [
        { t: 999, pt: 232603, cached: 4096, ct: 3699, ttft: 475600, tg: 3.22, wall: 1605.7,
          pp: 507.1, queue_ms: 16829.4, dlink: 23.2 },
        { t: 998, pt: 410, cached: 0, ct: 49, ttft: 29040, tg: 0.176, wall: 288.9,
          pp: 25.0, queue_ms: 13690.5, dlink: 132.4 },
        { t: 997, pt: 1024, cached: 192, ct: 1, ttft: 4100, tg: 0, wall: 3.4,
          pp: 300, queue_ms: 678, dlink: 0 }]
    },
    hist: { decode_tps: { t: [], v: [null, 30, 41.5, null] }, pp_tps: { t: [], v: [500, 512] },
      itl_ms: { t: [], v: [null, 24] }, acceptance: { t: [], v: [null, null] },
      acc_len: { t: [], v: [2.9] }, ttft_ms: { t: [], v: [800] }, running: { t: [], v: [4] },
      inflight: { t: [], v: [6] }, waiting: { t: [], v: [2] }, ngram_hit: { t: [], v: [0.3] } }
  },
  "idle boot, nothing has finished": {
    last: { t: 1000, inflight: 0, running: 0, waiting: 0, engine_up: true,
      decode_tps: null, dec_ev: 0, pp_tps: null, pp_ev: 0, itl_ms: null, itl_n: 0,
      ttft_ms: null, ttft_n: 0, rate_win: 60, tg_win: 300,
      tg_req: { n: 0, med: null, mean: null, lo: null, hi: null },
      pp_req: { n: 0, med: null }, ttft_req: { n: 0 }, link_req: { n: 0 },
      acceptance: null, acc_win: null, acc_n: 0, spec: {}, gpus: [], recent: [] },
    hist: {}
  },
  "over quota + stale tier + foreign cards": {
    last: { t: 1000, inflight: 3, running: 3, waiting: 0, engine_up: true,
      decode_tps: 12, dec_ev: 30, pp_tps: 40, pp_ev: 1200, itl_ms: 80, itl_n: 2,
      ttft_ms: 1200, ttft_n: 2, rate_win: 60, tg_win: 300,
      tg_req: { n: 2, med: 12, mean: 12, lo: 11, hi: 13 }, pp_req: { n: 2, med: 400 },
      acceptance: 0.9, acc_win: 0.9, acc_n: 400, acc_min: 20, spec: { groups: "2" },
      tier: { gib: 812, quota_gib: 746, files: 999, age: 600, medium: "SSD", src: "env" },
      gpus: [0, 2].map(i => ({ idx: i, used: 15800, total: 16384, sm: 0, vmem: 0,
        temp: 65, watt: 180, pcie_ok: true, rx: 120, tx: 90, own: i === 0, other: i !== 0,
        own_mib: i === 0 ? 15800 : 0, other_mib: i === 0 ? 0 : 15800,
        unclaimed: false, procs: i === 0 ? [] : [[7, 15800, "python3"]] })),
      pcie_ok: true, recent: [] },
    hist: {}
  },
  "deep window: streams running, nothing finishing": {
    last: { t: 1000, inflight: 4, running: 4, waiting: 0, engine_up: true,
      decode_tps: null, dec_ev: 0, pp_tps: null, pp_ev: 0, itl_ms: null, itl_n: 0,
      rate_win: 60, tg_win: 300,
      tg_req: { n: 6, med: 2.1, mean: 8.0, lo: 0.18, hi: 31.2 },
      acceptance: 0.6, acc_win: null, acc_n: 0, spec: { depth_stop: "65536" },
      gpus: [], recent: [] },
    hist: {}
  },
  "no NVML, no config at all": { last: { t: 1000, gpus: null, recent: [] }, hist: {} },
  /* The engine's own step clock, `/v1/stats`'s `engine.step_phases` differenced by the
     collector.  Numbers transcribed from the AC922 §60.3 round table (a 12.81 ms step on the
     present shape: launch inside `exec`, the device wait at its tail), because the whole point
     of the band is the ratio between them. */
  "engine step wall from the host clock": {
    last: { t: 1000, inflight: 2, running: 2, waiting: 0, engine_up: true, stages: 6,
      decode_tps: 47.9, dec_ev: 281, pp_tps: 1130, pp_ev: 261376, itl_ms: 20.9, itl_n: 41,
      ttft_ms: 900, ttft_n: 2, rate_win: 60, tg_win: 300,
      tg_req: { n: 2, med: 47.9, mean: 47, lo: 46, hi: 49 }, pp_req: { n: 2, med: 1130 },
      acceptance: 0.62, acc_win: 0.62, acc_n: 120, acc_min: 20, spec: { groups: "6" },
      caps: { 0: 895 }, busy: {}, busy_prefill: {},
      gpus: [], recent: [],
      /* A pipelined-shape reading, which is what every AC922 boot actually looks like: the
         seven laps account for 45 % of the step wall, and the rest is the round in flight,
         which pipe.rs never laps.  So the band must show a remainder and call it unlapped. */
      phases: { names: ["loop", "plan", "pack", "exec", "sample", "device", "finish"],
        us_step: [640, 38, 26, 3843, 205, 820, 192],
        share: [0.05, 0.003, 0.002, 0.30, 0.016, 0.064, 0.015],
        lapped: 0.45, unlapped: 0.55, steps: 452, win_s: 5.8, wall_us_step: 12810,
        stage_busy: [0.61, 0.44, 0.4, 0.52, 0.6, 0.35] } },
    hist: {}
  },

  /* The same band on a lane that just went quiet, read off the live panel: 11 steps over 1.6 s
     make the period 151 ms while the step itself billed 35 ms.  Without the period/billed split
     the panel would report a 151 ms step, i.e. a 12x regression that never happened. */
  "engine step clock over a sparse window": {
    last: { t: 1000, inflight: 0, running: 0, waiting: 0, engine_up: true, stages: 6,
      decode_tps: null, dec_ev: 0, pp_tps: null, pp_ev: 0, itl_ms: null, itl_n: 0,
      ttft_ms: null, ttft_n: 0, rate_win: 60, tg_win: 300,
      tg_req: null, pp_req: null, acceptance: null, acc_win: null, acc_n: 0, acc_min: 20,
      spec: { groups: "6" }, caps: { 0: 895 }, busy: {}, busy_prefill: {},
      gpus: [], recent: [],
      phases: { names: ["loop", "plan", "pack", "exec", "sample", "device", "finish"],
        us_step: [399, 5, 1, 30315, 18, 4555, 7],
        share: [0.0026, 0.00003, 0.000007, 0.2008, 0.00012, 0.0302, 0.00005],
        lapped: 0.233, unlapped: 0.767, steps: 11, win_s: 1.6, wall_us_step: 151000,
        stage_busy: [0.035, 0.031, 0.031, 0.031, 0.031, 0.038] } },
    hist: {}
  }
};

/* What the tiles must actually say. A panel that renders but prints "0.0 tok/s" over a busy
   box, or a stale "since boot 100%" where drafting is switched off, is the failure this file
   exists to catch, so the assertions are on the text rather than on the absence of a crash. */
const EXPECT = {
  "live fleet with deep-window starvation": [
    [/Aggregate decode[\s\S]{0,160}?41\.5 tok\/s/, "aggregate decode from the window"],
    [/2490 tokens completed/, "completion-token sample count"],
    [/Per-stream rate[\s\S]{0,160}?2\.1 tok\/s/, "per-stream = request median, not 1000/ITL"],
    [/median recomputed 507\.1 tok\/s \(n=12\)/, "prefill cross-ruler, recomputed basis"],
    [/drafting off past 65536 tok/, "depth gate stated when nothing drafted"],
    [/since boot 74%/, "cumulative gauge labelled as such"],
    [/request median 132\.4 GB\/s \(n=12\)/, "link cross-check from the log"],
    [/0\.4 \/ min[\s\S]{0,60}?2 in 300s · 3 since boot/, "preemptions as a rate, cum kept as caption"],
    [/ngram since boot 31%/, "the cumulative hit gauge is labelled"],
    [/>#0</, "card index drawn from NVML idx"],
    [/<td>55<\/td>/, "SM utilisation from x.sm"],
    [/u40%/, "VRAM controller utilisation from x.vmem"],
    [/median of 12 finished requests · 300s window · 0\.18–31\.2 · mean 9\.4/, "median names n, window, spread"],
    [/class="tl"[\s\S]{0,1600}?background:rgb\(239, 68, 68\)/, "starved decode bands are red inside the timeline"],
    [/>1605\.7</, "wall time keeps its own column (1605.7 s row)"],
    [/>288\.9</, "and every row shows one (288.9 s row)"],
    [/VRAM by use/, "the per-use legend names its source"],
    [/boot plan at .*:07:19:59|boot plan at [0-9:]+/, "each segment carries the plan's timestamp"],
    [/expert cache <b>32<\/b>/, "expert cache summed across the planned cards, in GiB"],
    [/grew since plan <b>2\.1<\/b>/, "the surplus over the plan is its own figure"],
    [/scaled to the measured MiB/, "a plan larger than the card admits it scaled"],
    [/host RAM the engine planned at load/, "the RAM side is broken down too"],
    [/expert host tier 74\.2 GiB/, "host figures come from the same plan line"],
    [/443 GiB CPU-attached DDR \(node 0 188 \+ node 8 256\)/,
      "the denominator is DDR per node, not the inflated MemTotal"],
    [/90 GiB HBM mapped in by ATS\/HMM is not counted/, "and the mapped GPU memory is named, not silently summed"],
    [/left:0%;top:0;bottom:0;width:[\d.]+%;background:rgb\(201, 168, 255\)/,
      "the first segment is drawn in the weights colour, not the engine's green"],
    [/background:rgb\(111, 240, 134\)/, "expert cache keeps the engine colour so the bar still reads"],
    [/Wall-time share/, "the request table is a 100%-share timeline, not a digit wall"],
    [/class="tl"[^]*left:0%;width:[\d.]+%;background:rgb\(255, 178, 63\)/, "queue segment in the amber colour"],
    [/title="[^"]*prefill [^"]*decode [^"]*wall [^"]*"/, "the bar tooltip carries queue/prefill/decode/wall"],
  ],
  "idle boot, nothing has finished": [
    [/Per-stream rate[\s\S]{0,200}?no request finished in 300s/, "idle says so, not 0.0"],
    [/Aggregate decode[\s\S]{0,160}?— tok\/s|Aggregate decode[\s\S]{0,160}?—/, "unknown decode is a dash"],
    [/no completion in 60s/, "ITL hole is not zero"],
  ],
  "deep window: streams running, nothing finishing": [
    [/Aggregate decode[\s\S]{0,220}?—/, "unmeasurable aggregate is a dash"],
    [/no request finished in 60s \u00b7 \u22488\.4 estimated \(4 \u00d7 2\.1\)/,
      "and says what it would take to guess"],
  ],
  "over quota + stale tier + foreign cards": [
    [/\+66 GiB over quota|over quota/, "quota overrun is called out"],
    [/12 tok\/s/, "decode window value"],
    [/80\.0ms[\s\S]{0,60}?2 samples|2 samples/, "ITL sample count"],
    [/no boot memory plan in the log/, "a card with no plan is not split into guesswork"],
    [/this boot printed no memory plan/, "and the legend says the same thing out loud"],
  ],
  "engine step wall from the host clock": [
    [/billed <b>5\.76 ms<\/b>\/step/, "the headline is what the host clock billed for a step"],
    [/45% of the 12\.81 ms period/, "and the window-divided-by-steps number is named a period"],
    [/452 steps \/ 6 s/, "and says how many steps its window covers"],
    [/title="exec: 3843/, "each segment's tooltip carries its own microseconds"],
    [/width:30%[\s\S]{0,120}?exec 30%/, "the laps that exist are drawn in proportion"],
    [/<\/b>device 820/, "the legend lists every phase with its per-step cost"],
    [/>61%/, "stage busy ratio falls back to the engine's own per-stage seconds"],
    [/unlapped 55 %/, "the remainder is drawn as unlapped, never as idle"],
    [/pipe\.rs bills no lap/, "and its tooltip says why that is not an idle lane"],
  ],
  /* The trap this fixture exists for: a quiet lane reads a long period, and a panel that prints
     only the period invents a slowdown.  billed (the sum of the phases) must stay the headline. */
  "engine step clock over a sparse window": [
    [/billed <b>35\.18 ms<\/b>\/step/, "the step's own billed cost, not the window divided by steps"],
    [/23% of the 151 ms period/, "the period is shown as a ruler with its gap share named"],
    [/11 steps \/ 2 s/, "and the window is small enough that a reader can see why"],
    [/title="exec: 30315/, "the launch-plus-device phase still carries its microseconds"],
    [/unlapped 77 %/, "the tail is still labelled unlapped, never idle"],
  ]
};

/* A real payload is worth more than any synthetic one: `PANEL_LIVE_JSON=/tmp/live.json
   node tools/ac922/test_panel_render.js` renders whatever the collector is serving right
   now, so a field the python side forgot to send shows up here instead of on the page. */
/* Rules that hold for any real boot, whatever it happened to be doing when captured.  The
   point is not the numbers but that every number arrives with its ruler, and that the old
   failure shapes (a bare 0.0 for a window with no events, an undefined leaking through)
   cannot reappear unnoticed. */
const CAPTURED = [
  [/Aggregate decode[\s\S]{0,280}?(60s window|no request finished)/,
    "aggregate decode states its window or its emptiness"],
  [/Per-stream rate[\s\S]{0,300}?(median of \d+ finished requests|from ITL|no request finished)/,
    "per-stream states median-n, ITL fallback, or nothing"],
  [/MTP acceptance[\s\S]{0,400}?(drafts|no drafts|too few)/, "acceptance carries its sample"],
  [/>#\d+</, "every card row is indexed"],
  [/u\d+%/, "per-card VRAM ruler present"],
  [/VRAM by use[\s\S]{0,400}(boot plan at|printed no memory plan)/,
    "the per-use split either names the boot plan it came from or says there was none"],
  [/conv-tier|Tier held/, "capacity row present"],
];
const FORBID = [
  [/undefined/, "no undefined reaching the page"],
  [/NaN/, "no NaN reaching the page"],
  [/class="bar" style="width:/, "the stacked bar must not carry a fixed pixel width"],
  [/PCIe rx MiB\/s/, "rx and tx share one column now"],
  [/>\s*0\.0 tok\/s/, "an idle window is a dash, never a measured 0.0"],
  [/\bcum[\s\d.]*%/, "no bare \"cum\" gauge: cumulative values say since boot"],
];

// Every captured payload in fixtures/ is a test input by default: the shapes a live boot
// produced are worth more than the ones we think of while writing the fixture.
const dir = path.join(__dirname, "fixtures");
for (const f of (fs.existsSync(dir) ? fs.readdirSync(dir).filter(x => x.endsWith(".json")) : [])) {
  const name = "captured " + f;
  SHAPES[name] = JSON.parse(fs.readFileSync(path.join(dir, f), "utf8"));
  EXPECT[name] = CAPTURED;
}

if (process.env.PANEL_LIVE_JSON) {
  const live = JSON.parse(fs.readFileSync(process.env.PANEL_LIVE_JSON, "utf8"));
  SHAPES["live payload " + process.env.PANEL_LIVE_JSON] = live;
  EXPECT["live payload " + process.env.PANEL_LIVE_JSON] = [
    [/Aggregate decode|Per-stream rate/, "tiles rendered"],
  ];
}

let bad = 0;
async function main() {
for (const [name, body] of Object.entries(SHAPES)) {
  for (const k of Object.keys(els)) delete els[k];
  payload = body;
  try {
    const run = new Function("return (async () => {" + scripts[0] +
      "\nawait tick();return true})()");
    await run();
    const cells = Object.entries(els).filter(([k, v]) => v.innerHTML.length)
      .map(([k, v]) => k).length;
    const all = Object.values(els).map(v => v.innerHTML).join("\n");
    if (process.env.PANEL_DEBUG) console.log("--- " + name + "\n" + all.replace(/<\/div>/g, "</div>\n"));
    const missing = (EXPECT[name] || []).filter(([re, why]) => !re.test(all));
    const leaked = (name.indexOf("captured") === 0 ? FORBID : [])
      .filter(([re]) => re.test(all));
    if (leaked.length) {
      bad++;
      console.log("  FAIL " + name + "  forbidden shapes: " +
        leaked.map(m => m[1]).join(" | "));
    } else if (missing.length) {
      bad++;
      console.log("  FAIL " + name + "  text assertions: " +
        missing.map(m => m[1]).join(" | "));
    } else {
      console.log("  ok   " + name + "  (" + cells + " regions, " +
        (EXPECT[name] || []).length + " assertions)");
    }
  } catch (e) {
    bad++;
    console.log("  FAIL " + name + "  " + e.constructor.name + ": " + e.message);
    if (e.stack) console.log(e.stack.split("\n").slice(1, 4).join("\n"));
  }
}
console.log(bad ? "RENDER-FAIL (" + bad + " shapes)" : "RENDER-OK");
process.exit(bad ? 1 : 0);
}
main();
