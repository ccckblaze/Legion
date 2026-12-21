#!/usr/bin/env python3
"""AC922 Legion performance panel: real bandwidth + concurrency telemetry.

Single-file stdlib-only collector + web UI. Sources:
  - engine /metrics (Prometheus): concurrency gauges, token counters
    (deltas = true aggregate tok/s), spec acceptance, KV usage, engine-metered
    per-stage HBM GB/s and NVLink GB/s, model bytes delivered;
  - NVML via ctypes: per-GPU PCIe rx/tx KB/s (the host-reach channel),
    SM/mem utilization, VRAM, temp, power;
  - /proc/diskstats: conv-tier traffic, measured on whichever block device
    actually holds the conv-tier directory (resolved at runtime, LVM/MD/
    partition/direct-disk agnostic);
  - engine log tail: recent "request done" lines (per-request ttft/tg/spec).

Run on the server:  python3 perf_panel.py  (env: LB_URL, LB_API_KEY,
LEGION_LOG_GLOB, PANEL_PORT).  UI: http://<host>:8077/
"""
import ctypes
import glob
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer
try:
    from http.server import ThreadingHTTPServer
except ImportError:            # python 3.6 (RHEL8 base)
    from socketserver import ThreadingMixIn
    class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
        daemon_threads = True

LB_URL = os.environ.get("LB_URL", "http://127.0.0.1:8090").rstrip("/")
LB_API_KEY = os.environ.get("LB_API_KEY", "").strip()
LOG_GLOB = os.environ.get("LEGION_LOG_GLOB", "/data/work/legion/logs/legion-4-*.log")
CONV_TIER_DIR = os.environ.get("CONV_TIER_DIR", "").strip()
CONV_TIER_GIB = os.environ.get("CONV_TIER_GIB", "").strip()
CONV_TIER_TTL_MIN = os.environ.get("CONV_TIER_TTL_MIN", "").strip()
PORT = int(os.environ.get("PANEL_PORT", "8077"))
BIND = os.environ.get("PANEL_BIND", "127.0.0.1")
HIST = int(os.environ.get("PANEL_HIST", "1800"))  # seconds of history kept
# Drafts a 60 s acceptance window must contain before the ratio is worth printing.
# The boot's own quality gate answers verbatim, so two drafts there score 100%.
ACC_MIN_DRAFTS = max(1, int(os.environ.get("PANEL_ACC_MIN_DRAFTS", "20")))
# Counter windows.  The engine's token counters step when a request *finishes*, so a
# 1-second slope is a spike train whose baseline is zero: on a live deep-window fleet a
# tile reading one tick reports "0.0 tok/s" while the box is decoding at full tilt.
# Every rate the panel prints is therefore a slope over RATE_WIN, and every per-request
# rate is a median over TG_WIN of completed requests.  Both carry their sample count.
RATE_WIN = max(5.0, float(os.environ.get("PANEL_RATE_WIN", "60")))
TG_WIN = max(30.0, float(os.environ.get("PANEL_TG_WIN", "300")))

# ---------------------------------------------------------------- metrics ---

def parse_prom(body):
    out = {}
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([a-zA-Z_:][\w.:]*)(\{[^}]*\})?\s+(\S+)$", line.strip())
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", m.group(3)
        try:
            out[(name, labels)] = float(val)
        except ValueError:
            pass
    return out


def lbl(labels, key):
    m = re.search(key + r'="([^"]*)"', labels)
    return m.group(1) if m else None


def fetch_metrics():
    req = urllib.request.Request(LB_URL + "/metrics")
    if LB_API_KEY:
        req.add_header("Authorization", "Bearer " + LB_API_KEY)
    with urllib.request.urlopen(req, timeout=4) as r:
        return parse_prom(r.read().decode("utf-8", "replace"))


ENVC = {"pid": 0, "t": 0.0, "v": {}}


def engine_env(pid, ttl=30.0):
    """The watched boot's `/proc/<pid>/environ`, cached.  The decode-wall gates live in the
    environment rather than in `/metrics`, so the only way to say "this boot runs share=90"
    is to read it off the process.  Cached because the kernel re-reads the file per call and
    a poll per tick buys nothing."""
    now = time.time()
    if not pid:
        return {}
    if ENVC["pid"] == pid and now - ENVC["t"] < ttl:
        return ENVC["v"]
    v = {}
    try:
        with open("/proc/%d/environ" % pid, "rb") as f:
            raw = f.read()
    except OSError:
        raw = b""
    for item in raw.split(b"\0"):
        if b"=" in item:
            k, val = item.split(b"=", 1)
            v[k.decode("utf-8", "replace")] = val.decode("utf-8", "replace")
    ENVC["pid"], ENVC["t"], ENVC["v"] = pid, now, v
    return v


def wall_ledger(M, pid):
    """The decode-wall budget's own bookkeeping: totals since boot, their slope over the poll
    window, and the gates the boot actually runs.

    The window is the whole point.  A tile showing only the boot total cannot separate "share
    configured, rounds firing" from "share configured, never fired once", and on a lane whose
    shape keeps prompt rows and decode rows out of the same step those two read identically for
    hours.  The engine counts the cold gate alone in `wall_blocked`, so a grant total of zero
    with a blocked total of zero says the two sets were never both non-empty - the early return
    above the gates in `src/engine/lm.rs` - which is a different diagnosis from a gate that
    refused.
    """
    cur = {}
    for name, key in (("legion_engine_wall_grants", "grants"),
                      ("legion_engine_wall_rounds", "rounds"),
                      ("legion_engine_wall_ms", "ms"),
                      ("legion_engine_wall_blocked", "blocked"),
                      ("legion_engine_wall_max_budget_ms", "max_budget_ms"),
                      ("legion_engine_wall_max_rows", "max_rows")):
        v = M.get((name, ""))
        if v is not None:
            cur[key] = v
    if not cur:
        return None
    now = time.time()
    win = {}
    prev = S.wall_prev
    if prev and now > S.wall_prev_t:
        dt = now - S.wall_prev_t
        for key, v in cur.items():
            d = v - prev.get(key, v)
            # Backwards means the engine restarted under the panel: the window is unknown,
            # and unknown is not the same answer as zero.
            win[key] = None if d < 0 else int(round(d))
        win["dt"] = round(dt, 1)
        if win.get("ms") is not None and dt > 0:
            win["pct"] = round(win["ms"] / (dt * 1000.0) * 100.0, 1)
    S.wall_prev, S.wall_prev_t = cur, now
    env = engine_env(pid)
    cfg = {}
    for key, var in (("share", "LEGION_DECODE_WALL_SHARE"),
                     ("min_rows", "LEGION_DECODE_WALL_MIN_ROWS"),
                     ("cold_min_tokens", "LEGION_DECODE_WALL_COLD_MIN_TOKENS"),
                     ("cap_ms", "LEGION_DECODE_WALL_CAP_MS"),
                     ("share_file", "LEGION_DECODE_WALL_SHARE_FILE")):
        if var in env:
            cfg[key] = env[var]
    return {"boot": {k: int(v) for k, v in cur.items()}, "win": win, "cfg": cfg}


def fetch_stats():
    """The engine's per-request table: `/v1/stats` carries `requests[]` with `state`
    (queued/prefill/decode), `age_ms`, `prompt_tokens`, `ttft_ms` and `tok_s`.

    /metrics can only ever say *how many* are waiting; this says *which ones and for how
    long*, which is what the queue row needs.  When the watched port has no engine but
    another lane does (a test boot on :8099 while production is down), ask that one: a
    stale port must not turn the live table off.  {} on any failure - the caller falls
    back to the count-only row.
    """
    ports = [watched_port()]
    w = watched_engine()
    if w.get("port") and w["port"] not in ports:
        ports.append(w["port"])
    for port in ports:
        if not port:
            continue
        url = "http://127.0.0.1:%s/v1/stats" % port
        try:
            req = urllib.request.Request(url)
            if LB_API_KEY:
                req.add_header("Authorization", "Bearer " + LB_API_KEY)
            with urllib.request.urlopen(req, timeout=4) as r:
                d = json.loads(r.read().decode("utf-8", "replace"))
            rows = d.get("requests")
            if isinstance(rows, list):
                # `engine.step_phases` (us, cumulative since boot) is the engine thread's own
                # clock: loop / plan / pack / exec / sample / device / finish.  The engine only
                # fills it while a dashboard is attached, which this poll is (hub::wanted), so
                # the panel is both the reader and the thing that turns the ruler on.
                eng = d.get("engine") or {}
                ph = eng.get("step_phases") or []
                return {"rows": rows, "port": port, "uptime": d.get("uptime_s"),
                        # Cumulative-since-boot token counters that step per token (not per
                        # request completion): the fallback ruler for the aggregate tiles when
                        # a deep-window fleet decodes for minutes without finishing anything.
                        "gen_tokens": eng.get("generated_tokens"),
                        "prompt_tokens": eng.get("prompt_tokens"),
                        "phases": [[p.get("name"), p.get("us")] for p in ph
                                   if isinstance(p, dict) and p.get("name")],
                        "phase_steps": eng.get("steps"),
                        "stage_secs": [s.get("seconds") for s in (eng.get("stages") or [])
                                       if isinstance(s, dict)]}
        except Exception:
            continue
    return {}


PHASE_MIN_WIN = 1.5


def phase_split(st, t):
    """Where one engine step's wall time went, over the panel's window.

    `step_phases` is cumulative, so this differs two polls the way `S.rates` already differs
    the bandwidth counters: us per phase per step, plus each phase's share of the elapsed
    wall.  A step's phases do not sum to the wall - `exec` holds the device wait, and the
    loop sleeps between steps when nothing runs - so whatever is left is reported as `unlapped`
    rather than hidden, because "the engine thread was not the bottleneck" is an answer.
    A big `unlapped` is not always an idle lane: `src/engine/lm/pipe.rs` carries no `clock.lap`
    at all, so on the pipelined shape (every AC922 lane) a round's launch and device wait are
    never lapped - Plan/Pack/Exec only fill on steps that go through `Worker::step`.  The split
    of a round lives in the line that does bill it (`piped round timing`: submit_ms/round_ms),
    so this band says where the host clock sees the step, and the remainder points at that line.
    None until two polls with a step between them exist; a counter going backwards (a new
    boot) drops the baseline instead of printing a negative bar.
    """
    cur = st.get("phases") or []
    steps = st.get("phase_steps")
    if not cur or steps is None:
        S.live_cum = None
        return None
    base = S.live_cum
    if base is None or steps < base[2]:
        # First read, or a counter that went backwards = a new boot: this poll becomes the
        # baseline, and a boot's leftover shares from the previous process are dropped with it.
        S.live_cum = (t, dict(cur), steps, st.get("stage_secs") or [])
        return None
    dt = t - base[0]
    if dt < PHASE_MIN_WIN:
        # Keep the OLD baseline: the collector polls once a second, so re-anchoring on every
        # short poll would pin the window at ~1 s and the band would never appear at all.
        return None
    dsteps = steps - base[2]
    S.live_cum = (t, dict(cur), steps, st.get("stage_secs") or [])
    if not dsteps:
        # No step between the two polls: there is no per-step wall to split, and dividing by
        # zero would draw a bar of "None" segments.  An idle lane is a fact about the moment,
        # not a measurement of a step, so the band says "no step clock yet" until one happens.
        return None
    prev = base[1]
    names, us, share = [], [], []
    total = 0.0
    for name, v in cur:
        dus = max(0.0, v - prev.get(name, v))
        names.append(name)
        us.append(dus / dsteps if dsteps else None)
        share.append(dus / (dt * 1e6))
        total += dus
    busy = [max(0.0, b - a) / dt for a, b in zip(base[3], st.get("stage_secs") or [])]
    return {"names": names, "us_step": us, "share": share,
            "lapped": total / (dt * 1e6), "unlapped": max(0.0, 1.0 - total / (dt * 1e6)),
            "steps": dsteps, "win_s": dt, "wall_us_step": (dt * 1e6 / dsteps) if dsteps else None,
            "stage_busy": busy}


# ------------------------------------------------------------------- nvml ---

class Nvml:
    def __init__(self):
        self.ok = False
        self.lock = threading.Lock()
        try:
            self.lib = ctypes.CDLL("libnvidia-ml.so.1")
            if self.lib.nvmlInit_v2() != 0:
                return
            n = ctypes.c_uint()
            if self.lib.nvmlDeviceGetCount_v2(ctypes.byref(n)) != 0:
                return
            self.h = []
            for i in range(n.value):
                d = ctypes.c_void_p()
                if self.lib.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(d)) != 0:
                    break
                self.h.append(d)
            self.ok = len(self.h) > 0
        except OSError:
            self.ok = False

    def sample(self):
        if not self.ok:
            return None
        with self.lock:
            rows = []
            for d in self.h:
                rx = ctypes.c_uint()
                tx = ctypes.c_uint()
                # counters: 0 = RX bytes/s, 1 = TX bytes/s (KB/s units)
                e1 = self.lib.nvmlDeviceGetPcieThroughput(d, 0, ctypes.byref(rx))
                e2 = self.lib.nvmlDeviceGetPcieThroughput(d, 1, ctypes.byref(tx))
                class Util(ctypes.Structure):
                    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]
                u = Util()
                self.lib.nvmlDeviceGetUtilizationRates(d, ctypes.byref(u))
                class Mem(ctypes.Structure):
                    _fields_ = [("total", ctypes.c_ulonglong),
                                ("free", ctypes.c_ulonglong),
                                ("used", ctypes.c_ulonglong)]
                mm = Mem()
                self.lib.nvmlDeviceGetMemoryInfo(d, ctypes.byref(mm))
                temp = ctypes.c_uint()
                self.lib.nvmlDeviceGetTemperature(d, 0, ctypes.byref(temp))
                pw = ctypes.c_uint()
                self.lib.nvmlDeviceGetPowerUsage(d, ctypes.byref(pw))
                rows.append({
                    "pcie_ok": e1 == 0 and e2 == 0,
                    "rx": rx.value / 1024.0 if e1 == 0 else 0.0,   # MiB/s
                    "tx": tx.value / 1024.0 if e2 == 0 else 0.0,
                    "sm": u.gpu, "vmem": u.memory,
                    "used": mm.used >> 20, "total": mm.total >> 20,
                    "temp": temp.value, "watt": pw.value / 1000.0,
                })
            return rows


# ------------------------------------------------------ conv-tier device ---
# One mechanism for "how fast is the conv-tier disk": find the directory the
# running engine actually writes to, ask the kernel which block device backs
# that filesystem, collapse LVM/MD/partition indirection down to the physical
# disks, then read their counters.  Nothing here assumes NVMe, a drive letter
# or a mount point -- moving conv-tier to another disk (or another medium)
# needs no panel change.

FALLBACK_DISKS = ("nvme0n1", "nvme1n1", "nvme2n1")  # only if resolution fails
ENGINE_HINTS = ("bin-bump", "legion")               # argv[0] fallback only
DISK_CACHE = {"t": 0.0, "dir": None, "devs": None, "kind": None, "src": None}


# ------------------------------------------------------------- engines ----
# Two questions a shared box keeps asking, and both start from the live argv: which
# cards does the engine I am watching actually hold (a second lane and a co-tenant's
# job both light up "active"), and why does the acceptance number look wrong (a depth
# gate switches drafting off past a window depth, while the engine's rate gauge counts
# from boot, so a ten-step sample of trivially repetitive warm-up text reads 100%).

ENGINE_FLAGS = {"--conv-disk": "dir", "--conv-disk-gib": "gib",
                "--conv-disk-ttl-min": "ttl", "--port": "port",
                "--spec": "spec", "--spec-k": "spec_k",
                "--spec-depth-stop": "spec_depth",
                "--pipeline-groups": "groups", "--pipeline-min-group": "min_group",
                "--resident-window-budget": "window_budget",
                # Which weights this page describes. A box that swaps between a UD pack, an
                # NVFP4 pack and a looped core has identical gauges and different numbers.
                # Exact `arg == flag` matching, so `--model` cannot swallow `--model-name`.
                "--model": "model", "--model-name": "model_name",
                "--served-model-name": "served", "--ctx-size": "ctx",
                "--loop": "loop", "--loop-depth": "loop_depth"}
ENGINES = {"t": 0.0, "rows": None}


def watched_port():
    m = re.search(r":(\d+)$", LB_URL)
    return m.group(1) if m else None


def is_engine(argv):
    """Is this process a Legion engine, whatever someone renamed its binary to?

    Lanes boot from versioned copies (`bin-ctfix`, `bin-rq`), and a basename
    allow-list loses those silently: no engine found means no watched process,
    which means every card falls to "other process" and the conv-tier sampler
    loses the directory it walks.  `serve --port N` is what an engine is.
    """
    if "serve" in argv:
        return any(a == "--port" or a.startswith("--port=") for a in argv)
    return any(h in os.path.basename(argv[0]) for h in ENGINE_HINTS)


def engines(ttl=5.0):
    """Every live engine on this host: pid, port and the argv the panel explains.
    Cached, because a /proc walk per tick buys nothing - a lane boots once a day."""
    now = time.time()
    if ENGINES["rows"] is not None and now - ENGINES["t"] < ttl:
        return ENGINES["rows"]
    rows = []
    for path in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            pid = int(path.split("/")[2])
            with open(path, "rb") as f:
                raw = f.read()
        except (OSError, ValueError):
            continue
        if not raw:
            continue
        argv = [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]
        if not argv or not is_engine(argv):
            continue
        cfg = {"pid": pid, "argv0": os.path.basename(argv[0])}
        try:
            # the binary as it is really running, not as the shell was told to call it
            cfg["name"] = os.path.basename(os.readlink("/proc/%d/exe" % pid))
        except OSError:
            cfg["name"] = cfg["argv0"]
        for i, arg in enumerate(argv):
            for flag, key in ENGINE_FLAGS.items():
                if arg == flag and i + 1 < len(argv):
                    cfg[key] = argv[i + 1]
                elif arg.startswith(flag + "="):
                    cfg[key] = arg.split("=", 1)[1]
        # The card assignment lives in the environment, not in argv, and a lane
        # without it sees every card in the box - worth knowing on its own.
        try:
            with open("/proc/%d/environ" % pid, "rb") as f:
                env = f.read().split(b"\0")
            cfg["cuda"] = next((e.decode("utf-8", "replace").split("=", 1)[1]
                                for e in env if e.startswith(b"CUDA_VISIBLE_DEVICES=")), "")
        except OSError:
            cfg["cuda"] = ""
        rows.append(cfg)
    ENGINES["t"], ENGINES["rows"] = now, rows
    return rows


def watched_engine():
    """The engine behind LB_URL; if nothing answers that port, the first live one,
    so the captions describe a running process rather than nothing."""
    rows = engines()
    want = watched_port()
    for e in rows:
        if want and e.get("port") == want:
            return e
    return rows[0] if rows else {}


TREE = {"t": 0.0, "root": None, "set": frozenset()}


def descendants(root, ttl=5.0):
    """`root` plus every process whose parent chain reaches it: a lane that forks
    workers holds its cards through the children.  Cached on the same clock as the
    card map - a full /proc walk per tick buys nothing while the lane is up."""
    now = time.time()
    if TREE["root"] == root and TREE["set"] and now - TREE["t"] < ttl:
        return TREE["set"]
    kids = {}
    for path in glob.glob("/proc/[0-9]*/stat"):
        try:
            pid = int(path.split("/")[2])
            with open(path, "r") as f:
                line = f.read()
            # comm is parenthesised and may hold spaces: parse after the last ')'
            ppid = int(line[line.rfind(")") + 1:].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(pid)
    out, stack = set(), [root]
    while stack:
        p = stack.pop()
        if p in out:
            continue
        out.add(p)
        stack.extend(kids.get(p, []))
    TREE["t"], TREE["root"], TREE["set"] = now, root, frozenset(out)
    return out


COMPUTE = {"t": 0.0, "map": {}}


def compute_map(ttl=5.0):
    """GPU index -> [(pid, MiB)] holding a compute context.

    NVML's process-list calls take a struct whose members grew between driver
    releases, and one wrong stride reads a neighbour's pid; `nvidia-smi --query`
    costs 60 ms here and cannot get the layout wrong, so the panel asks it - on a
    cache, because a card changes hands when a lane boots and not more often.
    """
    now = time.time()
    if COMPUTE["map"] and now - COMPUTE["t"] < ttl:
        return COMPUTE["map"]
    idx, pids = {}, {}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
            timeout=8).decode("utf-8", "replace")
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 2:
                try:
                    idx[parts[1]] = int(parts[0])
                except ValueError:
                    pass
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
             "--format=csv,noheader,nounits"], timeout=8).decode("utf-8", "replace")
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) < 2 or parts[0] not in idx:
                continue
            try:
                p, mib = int(parts[1]), int(parts[2]) if len(parts) > 2 else 0
            except ValueError:
                continue
            pids.setdefault(idx[parts[0]], []).append([p, mib])
    except Exception:
        return COMPUTE["map"]
    COMPUTE["t"], COMPUTE["map"] = now, pids
    return pids


def proc_labels(pids):
    """pid -> short label, so a card can say who holds it rather than leave the cell
    to the reader's imagination. Engines get binary + port; anything else its name."""
    known = {}
    for e in engines():
        known[e["pid"]] = "%s :%s" % (e.get("name") or e.get("argv0", "?"),
                                      e.get("port") or "?")
    out = {}
    for pid in pids:
        if pid in known:
            out[pid] = known[pid]
            continue
        try:
            with open("/proc/%d/comm" % pid) as f:
                out[pid] = f.read().strip() or "?"
        except OSError:
            out[pid] = "?"
    return out


RESV = {}        # card size in MiB -> measured driver reservation in MiB (see gpu_ownership)
_GPU_NODES = [None]


def gpu_nodes():
    """GPU index -> the NUMA node that owns its slot, read from the PCI device's sysfs entry.

    nvidia-smi's index order is this panel's card order, and its bus id carries an eight-digit
    domain where sysfs uses four, so the domain is renormalised instead of matched by eye
    ("00000004:04:00.0" -> "0004:04:00.0").  A card whose entry is missing reports nothing:
    guessing a node would move an arena onto the wrong socket's bar.  Topology is fixed at
    boot, so it is read once.  Here, cards 0-2 sit on node 0 and 3-5 on node 8 - the lane's
    0,1 + 3,4 pairing is one pair per socket, which is what the host-tier placement argues about.
    """
    if _GPU_NODES[0] is None:
        out = {}
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id",
                                "--format=csv,noheader"], capture_output=True,
                               text=True, timeout=15)
            for line in q.stdout.strip().splitlines():
                idx, _, bus = line.partition(",")
                dom, _, rest = bus.strip().partition(":")
                if not rest:
                    continue
                try:
                    dev = "%04x:%s" % (int(dom, 16), rest)
                    with open("/sys/bus/pci/devices/%s/numa_node" % dev) as f:
                        n = int(f.read().strip())
                    if n >= 0:
                        out[int(idx)] = n
                except (OSError, ValueError):
                    continue
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
        _GPU_NODES[0] = out
    return _GPU_NODES[0]


def gpu_ownership(rows):
    """Tag every card: `own` = held by the engine this panel watches, `other` = held
    by someone else (a second lane, a co-tenant's job), neither = free. "active"
    cannot tell the two apart, and on a shared box that difference is the whole
    meaning of the row."""
    w = watched_engine()
    mine = descendants(w["pid"]) if w.get("pid") else set()
    who = compute_map()
    names = proc_labels(set(p for ps in who.values() for p, _ in ps))
    for i, r in enumerate(rows):
        ps = who.get(i, [])
        r["idx"] = i
        r["node"] = gpu_nodes().get(i)
        r["procs"] = [[p, m, names.get(p, "?")] for p, m in ps]
        # NVML's `used` carries a per-model driver reservation that `nvidia-smi`'s used
        # column excludes: measured on this box as exactly 1024 MiB per card (NVML used
        # minus the compute-apps sum on a card no process holds, and the same 1024 delta
        # on every busy one). `nvmlDeviceGetMemoryInfo_v2`, which would name it, is not
        # in this driver (rc=13), so the card that is idle at some point teaches the
        # number and cards of the same size share it - a reservation is a driver
        # constant, not per-slot state. Without it an empty card reads as 1024 MiB
        # "committed to no process" and the row flashes the unattributed colour.
        if not ps and r.get("used"):
            prev = RESV.get(r["total"])
            RESV[r["total"]] = r["used"] if prev is None else min(prev, r["used"])
        base = RESV.get(r["total"], 0)
        if base and r.get("used", 0) >= base:
            r["used"] -= base
            r["resv"] = base
        r["own"] = any(p in mine for p, _ in ps)
        r["other"] = bool(ps) and not r["own"]
        # A neighbour that is itself an engine is a lane, not an intruder: say which, so the
        # row reads "lane :8099" rather than the alarming "other process".
        r["other_lanes"] = sorted({e["port"] for e in engines()
                                   if e.get("pid") in {p for p, _ in ps} and e.get("port")})
        # Split the MiB by owner, not the card by verdict: one card can carry the
        # watched engine and a stranger at the same time, and a bar has to add up.
        r["own_mib"] = sum(m for p, m in ps if p in mine)
        r["other_mib"] = sum(m for p, m in ps if p not in mine)
        # VRAM committed but the compute-apps list named nobody: the driver hides
        # other users' processes unless the panel runs privileged. Say so.
        r["unclaimed"] = (not ps) and (r.get("used", 0) > 0)
    return rows


def attach_plan(rows):
    """Hang the boot memory plan on the cards it describes, in NVML's numbering.

    Only the watched engine publishes a plan, so a card held by another lane keeps its
    single amber segment: splitting that one would mean inventing the neighbour's books.
    The plan is the engine's own accounting at load; the measured NVML total rides beside
    it, and any real drift between the two gets a segment of its own rather than being
    silently absorbed into "other".
    """
    parts = (S.memplan or {}).get("parts") or {}
    if not parts:
        return rows
    order = cuda_order(watched_engine())
    ts = S.memplan.get("ts")
    for r in rows:
        q = plan_for_card(r.get("idx", -1), order, parts) if order else None
        if not q:
            r["plan"] = None
            continue
        seg = [("weights", q.get("weights_mib", 0.0)),
               ("KV pool", q.get("kv_vram_mib", 0.0) + q.get("kv_lent_mib", 0.0)),
               ("expert cache", q.get("expert_cache_mib", 0.0)),
               ("compute", q.get("compute_mib", 0.0)),
               ("other", q.get("other_mib", 0.0))]
        keys = ["weights", "kv", "expert", "compute", "other"]
        seg = [[n, round(v, 1), k] for (n, v), k in zip(seg, keys) if v and v > 0]
        r["plan"] = {"seg": seg,
                     "free": round(q.get("free_mib", 0.0), 1),
                     "total": round(q.get("total_mib", 0.0), 1),
                     "used": round(sum(s[1] for s in seg), 1), "ts": ts}
    return rows


def model_label(e):
    """The served name the API selects, plus what the weights actually are.

    `--served-model-name` is what a client sends and says nothing about the file; the file says
    nothing about what clients may ask for.  Split GGUFs carry a `-00001-of-00004` tail that is
    noise, and a looped boot is the same file with a different graph, so `--loop` joins the label
    when present.
    """
    src = os.path.basename((e.get("model") or "").rstrip("/"))
    src = re.sub(r"-\d{5}-of-\d{5}$", "", re.sub(r"\.gguf$", "", src))
    bits = [b for b in ((e.get("served") or e.get("model_name") or ""), src) if b]
    if e.get("loop"):
        bits.append("loop %s x%s" % (os.path.basename(e["loop"].rstrip("/")),
                                     e.get("loop_depth") or "?"))
    return " · ".join(bits) or None


def spec_caption():
    """The draft shape in force, because an acceptance figure means nothing without
    it: `--spec-depth-stop` switches drafting off past a window depth, so most of a
    deep-window fleet simply never drafts."""
    e = watched_engine()
    return {"mode": e.get("spec"), "k": e.get("spec_k"),
            "depth_stop": e.get("spec_depth"), "groups": e.get("groups"),
            "min_group": e.get("min_group"), "cuda": e.get("cuda"),
            "port": e.get("port"), "name": e.get("name"), "pid": e.get("pid"),
            "model": model_label(e), "model_path": e.get("model"), "ctx": e.get("ctx")}


def acceptance_window(hist, span=60.0, min_drafts=None):
    """Acceptance over the last `span` seconds, with the sample it rests on.

    The engine's own gauge is cumulative since boot: with a depth gate it is a sum
    over whatever shallow traffic the boot happened to see, and it moves only when a
    deep session ends. This is the rate actually in force, and `None` (rather than a
    carried-over number) when nothing drafted in the window.

    A window holding two drafts, both verbatim echoes from the boot's own quality
    gate, reads as a perfect acceptance rate and is worthless. Below `min_drafts` the
    ratio is withheld and only the sample count is returned, so the panel prints the
    evidence rather than a confident number.

    Returns `(ratio, drafts, accepted)`. The two counts travel with the ratio on
    purpose: a percentage that cannot be reduced to `accepted/drafted` on screen is
    the failure mode we were asked about once ("acceptance is always 100%"), and the
    raw pair is what makes that answerable or refutable without re-running anything.
    """
    pts = list(hist)
    if len(pts) < 2:
        return None, None, None
    floor = ACC_MIN_DRAFTS if min_drafts is None else min_drafts
    t1, a1, d1 = pts[-1]
    base = None
    for p in pts:
        if t1 - p[0] <= span:
            base = p
            break
    if base is None or a1 < base[1] or d1 < base[2]:
        return None, None, None      # a restart reset the counters
    dd = d1 - base[2]
    aa = a1 - base[1]
    # Both figures are counters, so they arrive as floats; rounding once, here, is what
    # lets the printed pair be *the* arithmetic behind the printed percentage.
    dd, aa = int(round(dd)), int(round(aa))
    if dd < floor:
        return None, dd, aa
    return aa / dd, dd, aa


def _conv_dir_from_proc():
    """The conv-tier settings (--conv-disk / -gib / -ttl-min) of the live engine.
    When a dev lane runs beside production, prefer the lane serving the port this
    panel watches."""
    want = watched_port()
    rows = engines()
    for e in rows:
        if want and e.get("port") == want and "dir" in e:
            return e
    for e in rows:
        if "dir" in e:
            return e
    return None


def _block_name(st_dev):
    try:
        return os.path.basename(
            os.readlink("/sys/dev/block/%d:%d" % (os.major(st_dev), os.minor(st_dev))))
    except OSError:
        return None


def _strip_partition(name):
    m = re.match(r"^(nvme\d+n\d+|mmcblk\d+|loop\d+|ubiblock\d+)p\d+$", name)
    if m:
        return m.group(1)
    m = re.match(r"^([a-z]{2,4})\d+$", name)       # sda1 / vdb2 -> sda / vdb
    if m:
        return m.group(1)
    return name


def _slaves(name):
    """dm/md member devices -- a flat file on older kernels, a directory of
    symlinks on newer ones.  Both shapes exist in the wild."""
    path = "/sys/block/%s/slaves" % name
    try:
        with open(path) as f:
            return f.read().split()
    except IsADirectoryError:
        try:
            return sorted(os.listdir(path))
        except OSError:
            return []
    except OSError:
        return []


def _phys_disks(name, depth=0):
    """dm-/md- indirection -> the physical disks actually carrying the data."""
    if not name or depth > 4:
        return []
    if name.startswith("dm-") or name.startswith("md"):
        slaves = _slaves(name)
        out = []
        for slave in slaves:
            for dev in (_phys_disks(slave, depth + 1) or [slave]):
                if dev not in out:
                    out.append(dev)
        return out
    return [_strip_partition(name)]


def _counted_disks():
    try:
        with open("/proc/diskstats") as f:
            return set(line.split()[2] for line in f if len(line.split()) >= 14)
    except OSError:
        return set()


def _medium(devs):
    if not devs:
        return "unknown"
    if any(d.startswith("nvme") for d in devs):
        rot = False
        for d in devs:
            try:
                with open("/sys/block/%s/queue/rotational" % d) as f:
                    rot = rot or f.read().strip() == "1"
            except OSError:
                pass
        return "NVMe HDD" if rot else "NVMe"
    if len(devs) > 1:
        return "disk array"
    try:
        with open("/sys/block/%s/queue/rotational" % devs[0]) as f:
            return "HDD" if f.read().strip() == "1" else "SSD"
    except OSError:
        return "block device"


def conv_tier(ttl=30.0):
    """Where the conv-tier lives and what it is bounded by: directory, the
    physical devices behind it, medium, quota and TTL.  Cached, because the
    /proc walk and the sysfs reads are not free at a 1 s tick."""
    now = time.time()
    if DISK_CACHE.get("cfg") is not None and now - DISK_CACHE["t"] < ttl:
        return DISK_CACHE["cfg"]
    cfg = _conv_dir_from_proc() or {}
    d, src = cfg.get("dir"), ("engine" if cfg.get("dir") else None)
    if CONV_TIER_DIR:
        d, src = CONV_TIER_DIR, "env"
    quota, qsrc = _num(CONV_TIER_GIB) or _num(cfg.get("gib")), None
    if CONV_TIER_GIB:
        qsrc = "CONV_TIER_GIB env"
    elif quota is not None:
        qsrc = "engine argv --conv-disk-gib"
    tmin = _num(CONV_TIER_TTL_MIN) or _num(cfg.get("ttl"))
    devs, probed = [], d
    for _ in range(8):                       # nearest existing ancestor
        if not probed:
            break
        try:
            name = _block_name(os.stat(probed).st_dev)
        except OSError:
            name = None
            parent = os.path.dirname(probed)
            if parent == probed:
                break
            probed = parent
            continue
        if name:
            devs = _phys_disks(name)
        break
    if devs:
        counted = _counted_disks()
        if counted:
            devs = [d_ for d_ in devs if d_ in counted]
    if not devs:
        devs = list(FALLBACK_DISKS)
        src = "fallback"
    out = {"dir": d, "devs": devs, "kind": _medium(devs), "src": src,
           "quota_gib": quota, "ttl_min": tmin, "quota_src": qsrc}
    DISK_CACHE.update(t=now, cfg=out)
    return out


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def disk_sample(devs):
    want = set(devs)
    rd = wr = 0
    hit = False
    try:
        with open("/proc/diskstats") as f:
            for line in f:
                p = line.split()
                if len(p) >= 14 and p[2] in want:
                    rd += int(p[5])
                    wr += int(p[9])
                    hit = True
    except OSError:
        return None
    return (rd * 512, wr * 512) if hit else None      # read, write bytes


# ----------------------------------------------------------- conv-tier fill ---
# How much of the --conv-disk-gib quota the tier is holding.  A full walk of
# ~125k files costs ~0.8 s on this box, so it runs on its own thread at a
# 60 s cadence instead of inside the 1 s tick.  The delta between samples is
# the net fill/drain rate: positive while sessions park, negative while TTL
# or quota eviction reclaims them.

TIER_SAMPLE_S = float(os.environ.get("PANEL_TIER_SAMPLE_S", "60"))


def tier_walk(root):
    total = 0
    files = 0
    newest = 0.0
    stack = [root]
    while stack:
        path = stack.pop()
        try:
            it = os.scandir(path)
        except OSError:
            continue
        with it:
            for entry in it:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
                        continue
                    st = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                total += st.st_size
                files += 1
                if st.st_mtime > newest:
                    newest = st.st_mtime
    return total, files, newest


def tier_sample():
    cfg = conv_tier()
    root = cfg["dir"]
    if not root:
        return
    total, files, newest = tier_walk(root)
    t = time.time()
    # Hand the sample to the tick thread through a mailbox: series deques are
    # built lazily, and adding keys from two threads would race with the
    # snapshot the web handler takes.
    with S.lock:
        prev = S.tier_prev
        S.tier_prev = (t, total)
        rate = None
        if prev and t > prev[0]:
            rate = (total - prev[1]) / (t - prev[0]) / 1048576.0
        S.tier_pending = {
            "t": t, "gib": total / 1073741824.0, "files": files,
            "rate_mibs": rate, "quota_gib": cfg["quota_gib"],
            "ttl_min": cfg["ttl_min"], "quota_src": cfg["quota_src"],
            "dev": "+".join(cfg["devs"]),
            "medium": cfg["kind"], "dir": root,
            "newest_age_s": (t - newest) if newest else None}


def tier_thread():
    while True:
        try:
            tier_sample()
        except Exception:
            pass                      # a missing dir mid-restart is not fatal
        time.sleep(TIER_SAMPLE_S)


# ------------------------------------------------------------------ log ---

REQ_DONE = re.compile(r"INFO request done (.*)$", re.M)
# From `cb0dec6` the engine bills every pop-side stop it made: three `Fit::Blocked` gates plus
# the two head conditions that end an admit pass before any row is picked. One INFO per second
# while anything landed, so the tail of it is a live attribution for the queue the panel shows
# as a number (`waiting`). Older boots simply print nothing here and the panel says so.
REQ_LED = re.compile(r"INFO admission ledger (.*)$", re.M)
# The engine prints its memory budget once, at load: one line per GPU part, plus a "host"
# line for the RAM side and a "context" line for the pool geometry.  /metrics carries no
# memory gauges at all, so these lines are the only place the split into weights / KV /
# expert cache / compute exists.  It is a plan, not a measurement, and the panel says so
# wherever it draws one.
MEM_PLAN = re.compile(r"INFO memory plan part=(\"?\w+\"?)(.*)$")


def memory_plan(path):
    """Parse every `memory plan part=CUDA…` line; the last boot of each part wins.

    Returns {"parts": {"CUDA0": {k: MiB}, "host": {…}, "context": {…}},
    "ts": "2026-12-01T07:19:59Z"} or {} when the log has no plan (a lane that crashed
    before load, or an older engine that never printed one).  The timestamp is the log's own
    UTC instant so the reader can render local time instead of guessing at it.

    A CUDA part is kept only when it carries total_mib, so a truncated line cannot yield a
    bar that adds up to nothing; the host and context parts have no total of their own and
    are kept on their field count.
    """
    parts, ts = {}, None
    try:
        with open(path, "r", errors="replace") as f:
            for line in f:
                m = MEM_PLAN.search(line)
                if not m:
                    continue
                name = m.group(1).strip('"')
                q = {}
                for k, v in re.findall(r"(\w+)=([\d.]+)", m.group(2)):
                    try:
                        q[k] = float(v)
                    except ValueError:
                        pass
                if name.startswith("CUDA"):
                    if "total_mib" not in q:
                        continue
                elif len(q) < 2:
                    continue
                parts[name] = q
                ts = line[:19] + "Z"
    except OSError:
        return {}
    return {"parts": parts, "ts": ts} if parts else {}


_HOST_TOPO = [None]
_NUMA = [0.0, None]

# Fields the node's meminfo carries that we can name without interpretation.
NODE_FIELDS = {"MemTotal": "total", "MemFree": "free", "FilePages": "file",
               "AnonPages": "anon", "Shmem": "shmem", "Slab": "slab",
               "Mapped": "mapped", "Mlocked": "mlocked"}


def _host_topo():
    """The NUMA map - node id, MiB, whether a CPU owns it.  Fixed at boot, so read once.

    On AC922 the V100 HBM enters the address space as CPU-less nodes (ATS/HMM) and the
    kernel counts it: MemTotal here reads 533 GiB against 443 GiB of DIMMs.  Dividing a host
    bar by that would hide 90 GiB of GPU behind the denominator, so only the nodes owning
    CPUs are DDR, and the rest is reported separately.
    """
    if _HOST_TOPO[0] is None:
        nodes = []
        base = "/sys/devices/system/node"
        try:
            names = sorted((d for d in os.listdir(base)
                            if d.startswith("node") and d[4:].isdigit()),
                           key=lambda d: int(d[4:]))
        except OSError:
            names = []
        for d in names:
            try:
                mib = 0.0
                with open(os.path.join(base, d, "meminfo")) as f:
                    for line in f:
                        if "MemTotal" in line:
                            mib = float(line.split()[-2]) / 1024.0
                            break
                with open(os.path.join(base, d, "cpulist")) as f:
                    cpus = f.read().strip() != ""
            except (OSError, ValueError, IndexError):
                continue
            nodes.append([int(d[4:]), round(mib, 1), cpus])
        _HOST_TOPO[0] = nodes
    return _HOST_TOPO[0]


def _node_counts(nid):
    """One CPU node's own counters, MiB.  Machine-wide: every process in it, not ours alone."""
    out = {}
    try:
        with open("/sys/devices/system/node/node%d/meminfo" % nid) as f:
            for line in f:
                q = line.split()
                if len(q) < 4:
                    continue
                n = NODE_FIELDS.get(q[2].rstrip(":"))
                if n:
                    try:
                        out[n] = round(float(q[3]) / 1024.0, 1)
                    except ValueError:
                        pass
    except OSError:
        return {}
    return out


def numa_maps(pid):
    """The engine's resident bytes per NUMA node - opt-in, because reading it is not free.

    /proc/pid/numa_maps walks the page tables under mmap_read_lock.  The watched engine is
    ~124 GiB resident, so a poll of it can stall the engine mid-step: hence off unless
    PANEL_NUMA_MAPS=1, and rate-limited (PANEL_NUMA_TTL, default 60 s).

    The page unit is derived, never assumed: ppc64le kernels run on 64 KiB base pages while
    glibc still reports 4 KiB, so we divide the kernel's own Rss by the page count and accept
    the answer only if it lands on 4 or 64 KiB.  A wrong unit here would misplace a whole
    socket's worth of memory on the bar.
    """
    now = time.time()
    if now < _NUMA[0]:
        return _NUMA[1]
    _NUMA[0] = now + float(os.environ.get("PANEL_NUMA_TTL", "60"))
    per, rss = {}, None
    try:
        with open("/proc/%d/numa_maps" % pid) as f:
            # `N8=13` on a line is 13 of that VMA's pages on node 8.  The line's own `pages=`
            # field is the sum of those, so adding both would double the total and derive a
            # page unit of 2x the truth.
            for line in f:
                for tok in line.split():
                    if tok.startswith("N") and len(tok) > 1 and tok[1].isdigit() and "=" in tok:
                        k, _, v = tok.partition("=")
                        try:
                            p = int(v)
                        except ValueError:
                            continue
                        per[k[1:]] = per.get(k[1:], 0) + p
    except OSError:
        _NUMA[1] = None
        return None
    total = sum(per.values())
    try:
        with open("/proc/%d/status" % pid) as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss = float(line.split()[1])
                    break
    except (OSError, ValueError, IndexError):
        rss = None
    out = None
    if total and rss:
        unit = rss / total                       # kB per page
        for cand in (4.0, 64.0):
            if abs(unit - cand) / cand < 0.05:
                out = {"unit_kb": cand, "rss_mib": round(rss / 1024.0, 1),
                       "nodes": {k: round(v * cand / 1024.0, 1) for k, v in per.items()}}
                break
    _NUMA[1] = out
    return out


def _proc_ram():
    """What the watched engine holds in host RAM, from its own task struct.

    RssAnon + RssFile + RssShmem equals VmRSS by definition, so unlike the boot plan - one
    line printed once, at load - this is a measured additive split.  VmLck rides beside it:
    locked pages are unreclaimable, which is the number that decides whether the tier can
    grow at all.
    """
    pid = (watched_engine() or {}).get("pid")
    if not pid:
        return None
    want = {"VmRSS": "rss", "RssAnon": "anon", "RssFile": "file", "RssShmem": "shmem",
            "VmLck": "locked", "VmSwap": "swap", "VmSize": "vsz"}
    out = {}
    try:
        with open("/proc/%d/status" % pid) as f:
            for line in f:
                n = want.get(line.split(":", 1)[0])
                if n:
                    try:
                        out[n] = round(float(line.split()[-2]) / 1024.0, 1)
                    except ValueError:
                        pass
    except (OSError, IndexError):
        return None
    if not out:
        return None
    if os.environ.get("PANEL_NUMA_MAPS") == "1":
        q = numa_maps(pid)
        if q:
            out["by_node"] = q
    return out


def host_ram():
    """CPU-attached DDR: capacity, and the engine's place in it.

    Deliberately NOT a machine-wide composition bar.  The kernel's per-node counters do not
    reconcile on this box: of node0's 184.5 GiB "used", 85.7 GiB sits on no LRU list and in
    no named bucket (driver/HMM allocations are off-LRU and uncounted), and Mapped there
    reads 114.1 GiB against 95.8 GiB of file+anon pages, which is impossible as a
    decomposition of the same memory.  Those fields can size a bar; they cannot split one.
    So the split comes from the process, where the fields do add up, and the node figures
    are carried only as capacity and occupancy.
    """
    nodes = _host_topo()
    ddr = sum(n[1] for n in nodes if n[2])
    hmm = sum(n[1] for n in nodes if not n[2])
    usage = []
    for nid, _total, cpus in nodes:
        if not cpus:
            continue
        q = _node_counts(nid)
        if q:
            usage.append([nid, q])
    if not nodes:
        # No NUMA view at all: fall back to MemTotal, but never call it DDR.
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        ddr = float(line.split()[1]) / 1024.0
                        break
        except (OSError, ValueError, IndexError):
            ddr = 0.0
    return {"ddr_mib": round(ddr, 1), "hmm_mib": round(hmm, 1), "nodes": nodes,
            "usage": usage, "proc": _proc_ram(),
            "numa_probe": os.environ.get("PANEL_NUMA_MAPS") == "1",
            "numa_ttl": float(os.environ.get("PANEL_NUMA_TTL", "60"))}


def plan_for_card(idx, order, parts):
    """Which engine part sits on physical card `idx`.

    The plan is written in the engine's own numbering (CUDA0..CUDA{n-1}), which is
    CUDA_VISIBLE_DEVICES read left to right.  Mapping it wrong would put one card's
    expert cache on another's bar, so an out-of-range index returns nothing at all.
    """
    if idx not in order:
        return None
    return parts.get("CUDA%d" % order.index(idx))


def cuda_order(cfg):
    try:
        return [int(x) for x in (cfg.get("cuda") or "").split(",") if x.strip() != ""]
    except ValueError:
        return []


def kv_pairs(text):
    out = {}
    for m in re.finditer(r"(\w+)=([\d.]+)", text):
        try:
            out[m.group(1)] = float(m.group(2))
        except ValueError:
            pass
    return out


def tail_requests(path, prev_off):
    """Return (new_offset, [request rows], [ledger rows]) parsed since prev_off.

    A ledger row is `[budget, park, hydrate, stop_slots, stop_seqs]` for that one-second bill.
    """
    try:
        size = os.path.getsize(path)
    except OSError:
        return prev_off, []
    if size < prev_off:      # rotated
        prev_off = 0
    start = max(prev_off, size - 262144)
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read()
    rows = []
    for m in REQ_DONE.finditer(data.decode("utf-8", "replace")):
        q = kv_pairs(m.group(1))
        if "prompt_tokens" not in q:
            continue
        ct = int(q.get("completion_tokens", 0))
        ttft = q.get("queue_ms", 0.0) + q.get("prefill_seconds", 0.0) * 1000.0
        psec = q.get("prefill_seconds", 0.0)
        rows.append({
            "pt": int(q["prompt_tokens"]),
            "cached": int(q.get("cached_tokens", 0)),
            "ct": ct,
            "ttft": round(ttft, 1),
            "tg": round(q.get("decode_tok_s", 0.0), 2),
            "wall": round(q.get("seconds", 0.0), 2),
            # The engine measures each request itself.  Prefill is counted on the tokens it
            # actually recomputed, not the prompt: a cache-hit request would otherwise read
            # as 300k tok/s, which measures the cache rather than the machine.
            "pp": round((q["prompt_tokens"] - q.get("cached_tokens", 0)) / psec, 1)
                  if psec > 0.001 else None,
            "queue_ms": round(q.get("queue_ms", 0.0), 1),
            "dlink": round(q.get("decode_link_gb_s", 0.0), 2),
            "t": int(time.time()),
        })
    led = []
    for m in REQ_LED.finditer(data.decode("utf-8", "replace")):
        q = kv_pairs(m.group(1))
        led.append([int(q.get(k, 0) or 0) for k in ("block_budget", "block_park",
                    "block_hydrate", "stop_prefill_slots", "stop_max_seqs")])
    nl = data.rfind(b"\n")
    return (start + nl + 1 if nl >= 0 else size), rows, led


LED_NAMES = ("budget", "prefix park", "hydration", "prefill slots", "max seqs")


def ledger_window(led_deque, sec=60.0):
    """Sum the per-second bills over the last `sec`: who is holding the queue right now.

    Counts are blocked *attempts* and head-stopped passes, so they answer "which gate does the
    waiting queue keep hitting", not "how many requests waited" - the second is `waiting`.
    Returns None when the boot predates the instrument, {} when it simply has nothing to say.
    """
    if not led_deque:
        return None
    now = led_deque[-1][0]
    cut = now - sec
    kept = [(t, v) for t, v in led_deque if t >= cut]
    if not kept:
        return {}
    tot = [0] * 5
    for _, v in kept:
        for i in range(5):
            tot[i] += v[i]
    span = kept[-1][0] - kept[0][0]
    top = max(range(5), key=lambda i: tot[i])
    return {"n": len(kept), "sec": round(min(span, sec), 1), "tot": tot,
            "names": list(LED_NAMES), "top": LED_NAMES[top] if tot[top] else None,
            "sum": sum(tot)}


# ------------------------------------------------------- window estimators ---

class Win:
    """Slope of one monotonic counter over a sliding window.

    Kept as (t, value) samples rather than a single previous reading so the denominator
    is the real elapsed time inside the window, and so a counter moving backwards - the
    engine restarted - gives `None` instead of a negative rate on the chart.
    """

    def __init__(self, win):
        self.win = win
        self.h = deque(maxlen=int(win) + 8)
        self.span = 0.0

    def add(self, t, v):
        if v is None:
            return
        self.h.append((t, v))
        floor = t - self.win
        # Drop samples that fell out of the window, but keep one anchor just outside it: the
        # slope is (latest - anchor) / (latest_t - anchor_t), so a burst that leaves the window
        # stops contributing without the denominator collapsing back onto a single tick.
        while len(self.h) > 2 and self.h[1][0] < floor:
            self.h.popleft()
        self.span = self.h[-1][0] - self.h[0][0]

    def slope(self):
        if len(self.h) < 2 or self.span < 1.0:
            return None
        d = self.h[-1][1] - self.h[0][1]
        if d < 0:
            return None                # reset: reseed on the next tick
        return d / self.span

    def events(self):
        return int(self.h[-1][1] - self.h[0][1]) if len(self.h) > 1 else 0


class WinRatio:
    """Δsum / Δcount over a window: the mean of what the engine observed inside it.

    A Prometheus summary only advances when a request completes, so the count delta *is*
    the sample size.  Printing the mean without it is how a panel ends up claiming a 25 s
    inter-token time off one straggler.
    """

    def __init__(self, win):
        self.win = win
        self.h = deque(maxlen=int(win) + 8)

    def add(self, t, s, c):
        if s is None or c is None:
            return
        self.h.append((t, s, c))
        floor = t - self.win
        while len(self.h) > 2 and self.h[1][0] < floor:
            self.h.popleft()          # same anchor rule as Win

    def mean(self):
        if len(self.h) < 2:
            return None, 0
        ds = self.h[-1][1] - self.h[0][1]
        dc = self.h[-1][2] - self.h[0][2]
        if ds < 0 or dc <= 0:
            return None, max(0, int(dc))
        return ds / dc, int(dc)


def req_stats(hist, key, span, now=None):
    """Median / mean / spread of a per-request field over the last `span` seconds."""
    now = now or time.time()
    vals = sorted(r[key] for r in hist
                  if r.get(key) and now - r["t"] <= span and r[key] > 0)
    n = len(vals)
    if not n:
        return {"n": 0, "med": None, "mean": None, "lo": None, "hi": None}
    mid = n // 2
    med = vals[mid] if n % 2 else (vals[mid - 1] + vals[mid]) / 2.0
    return {"n": n, "med": round(med, 2),
            "mean": round(sum(vals) / n, 2),
            "lo": round(vals[0], 2), "hi": round(vals[-1], 2)}


# ------------------------------------------------------------- collector ---

class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.series = {}       # key -> deque[(t, v)]
        self.gpus = deque(maxlen=HIST)      # (t, rows)
        self.recent = deque(maxlen=24)
        self.spec_hist = deque(maxlen=600)   # (t, accepted, drafted) totals
        self.boot = {}
        self.last = {}         # last instantaneous row for tiles
        self.engine_up = False
        self.prev = {}         # counter snapshot
        self.prev_t = 0.0
        # Windowed views of the same counters: what the tiles and charts read.  The
        # one-tick deltas are kept only to detect a counter reset.
        self.w_dec = Win(RATE_WIN)
        self.w_pp = Win(RATE_WIN)
        self.w_acc = Win(RATE_WIN)
        self.w_drf = Win(RATE_WIN)
        # Fallback rulers for the aggregate tiles, fed from /v1/stats' per-token counters.
        # The /metrics completion counters need a request to *finish* inside RATE_WIN; on a
        # deep-window fleet (262K prompts, minutes-long decode) that is often false, and the
        # tiles then print a dash while the box is at full tilt. These windows measure the
        # same throughput off counters that advance every accepted token.
        self.w_cdec = Win(RATE_WIN)
        self.w_cpp = Win(RATE_WIN)
        self.stats_uptime = None
        self.cont_dec = self.cont_pp = None
        # Preemptions are rare events, so the same 60 s ruler that suits tokens would show
        # mostly zeros: "is the box evicting right now" needs a wider window.
        self.w_pre = Win(max(300.0, RATE_WIN * 5))
        self.w_itl = WinRatio(RATE_WIN)
        self.w_ttft = WinRatio(RATE_WIN)
        self.req = deque(maxlen=4096)     # parsed "request done" rows
        self.memplan = {}        # the engine's own per-card VRAM budget, from its boot log
        self.disk_prev = None
        self.disk_key = None
        self.disk_last = (None, None)
        self.tier = None       # last conv-tier capacity sample
        self.tier_prev = None
        self.tier_pending = None
        self.log_off = 0
        self.log_path = None
        self.led = deque(maxlen=180)     # (t, [budget, park, hydrate, stop_slots, stop_seqs])
        self.stages = 0
        self.busy_prev = {}
        self.live_cum = None   # baseline of /v1/stats' cumulative step clocks (see phase_split)
        # Interval slopes of the engine's cumulative counters.  The engine also publishes
        # model_gb_per_second / stage_memory_gb_per_second, but those are lifetime averages
        # since boot: on a box booted an hour ago they draw a flat line however hard the last
        # window worked, which is the wrong ruler for a live panel.
        self.cum = None            # last snapshot of the cumulative counters
        self.rates = {}            # key -> GB/s over the panel's bandwidth window
        self.bw_win = max(5.0, float(os.environ.get("PANEL_BW_WIN", "20")))
        self.bw_hist = deque(maxlen=int(self.bw_win) + 2)
        # The decode-wall ledger (`LEGION_DECODE_WALL_SHARE`), refreshed from /metrics per poll.
        self.wall = None
        self.wall_prev = None
        self.wall_prev_t = 0.0


S = State()
CAPS = {}  # static per-stage caps

# The engine's byte counters partition exactly: model_bytes{phase} equals the sum of
# model_kind_bytes{phase,kind} over these two sets (verified against a live /metrics body).
DEV_KINDS = ("dense", "experts_device", "kv")        # read from GPU memory
LINK_KINDS = ("experts_host", "kv_host", "staged")   # moved over the host link
BW_PHASES = ("decode", "prefill", "draft")


def push(key, t, v, gap=False):
    """Append one chart sample.

    `gap` leaves an unknown as a hole instead of a zero.  For a bandwidth or token rate
    measured off completion events, "no event yet" and "the box moved nothing" are
    different claims, and drawing the first as the second is the bug this revision fixes.
    """
    d = S.series.get(key)
    if d is None:
        d = S.series[key] = deque(maxlen=HIST)
    if v is None:
        d.append((t, None if gap else 0.0))
    else:
        d.append((t, v))


def newest_log():
    c = sorted(glob.glob(LOG_GLOB), key=lambda p: os.path.getmtime(p))
    return c[-1] if c else None


def collect_hardware(nv, t):
    """The engine-independent half of a tick: cards, tier, log tail, live request table.

    Used when the engine behind LB_URL is down. It reuses the same collectors as the full tick,
    so the two views cannot disagree about what a colour means; only the Prometheus-derived rates
    are missing, and the page prints em dashes for those instead of inventing zeros.
    """
    rows = nv.sample()
    if rows:
        gpu_ownership(rows)
        attach_plan(rows)
        with S.lock:
            S.gpus.append((t, rows))
    with S.lock:
        pend, S.tier_pending = S.tier_pending, None
    if pend:
        push("tier_gib", pend["t"], pend["gib"])
        S.tier = pend
    p = follow_log()
    if p:
        if p != S.log_path:
            S.log_path, S.log_off = p, 0
            S.led.clear()          # a new boot's bills are not the old boot's
        S.log_off, rows2, led2 = tail_requests(p, S.log_off)
        for r in rows2:
            S.recent.appendleft(r)
            S.req.append(r)
        for v in led2:
            S.led.append((time.time(), v))
    tier_cfg = conv_tier()
    cdir, cdevs, ckind, csrc = (tier_cfg["dir"], tier_cfg["devs"],
                                tier_cfg["kind"], tier_cfg["src"])
    ds = disk_sample(cdevs)
    if ds:
        key = ",".join(cdevs)
        if key != S.disk_key:
            S.disk_key, S.disk_prev, S.disk_last = key, None, (None, None)
        dt = t - getattr(S, "hw_t", t)
        if S.disk_prev and dt > 0.2:
            ddr = (ds[0] - S.disk_prev[0]) / dt
            ddw = (ds[1] - S.disk_prev[1]) / dt
            push("disk_rd", t, max(ddr, 0) / 1048576.0)
            push("disk_wr", t, max(ddw, 0) / 1048576.0)
            S.disk_last = (max(ddr, 0) / 1048576.0, max(ddw, 0) / 1048576.0)
        S.disk_prev = ds
    S.hw_t = t
    S.last = {
        "t": t, "engine_down": True, "port": watched_port(),
        "live": (fetch_stats() or {}),
        "phases": None,
        "spec": spec_caption(),
        "rate_win": int(RATE_WIN), "tg_win": int(TG_WIN),
        "gpus": list(rows) if rows else None,
        "plan": {"ts": (S.memplan or {}).get("ts"),
                 "parts": sorted(k for k in (S.memplan or {}).get("parts", {})
                                 if k.startswith("CUDA")),
                 "cuda": (watched_engine().get("cuda") or ""),
                 "cards": len([k for k in (S.memplan or {}).get("parts", {})
                               if k.startswith("CUDA")]),
                 "host": (S.memplan or {}).get("parts", {}).get("host"),
                 "mem": host_ram()},
        "pcie_ok": (any(r["pcie_ok"] for r in rows) if rows else None),
        "disk_dir": cdir, "disk_dev": "+".join(cdevs),
        "disk_medium": ckind, "disk_src": csrc,
        "disk_rd": S.disk_last[0], "disk_wr": S.disk_last[1],
        "tier": S.tier,
        "wall": S.wall,
        "recent": list(S.recent)[:10],
        "ledger": ledger_window(S.led),
        "stages": S.stages,
        "boot": S.boot,
        "engine_up": False,
    }
    # (There used to be a `S.hist["last"] = S.last` here. `State` never had a `hist` - the
    # history lives in `S.series`, and `snap_arrays` reads that - so the line raised
    # AttributeError on every hardware-only tick, which `loop` then published as `last.err`
    # while the cards, the tier and the request table it was trying to keep had already been
    # written. The card history is appended above, in `S.gpus`; nothing else to do at the end.)


def collect_once(nv):
    t = time.time()
    try:
        M = fetch_metrics()
        S.engine_up = True
    except Exception:
        # The watched engine is not answering - but the box still is. "Who holds GPU3 right
        # now, and how full is the conv-tier" is precisely what an operator asks while a lane
        # is between boots, and blanking the whole page made a restart look like an outage of
        # the monitor. Publish the hardware view and mark the engine as down.
        S.engine_up = False
        collect_hardware(nv, t)
        return

    # ---- bandwidth, measured over the window instead of since boot ----
    # Every figure below is a slope of two cumulative counters over the same interval, so it
    # is the engine's own arithmetic restricted to the last ~bw_win seconds.  A counter going
    # backwards means the engine restarted: reseed rather than print a negative rate.
    cum = {"mb": {}, "ms": {}, "kd": {}, "skd": {}, "sb": {}}
    for (name, labels), v in M.items():
        if name == "legion_engine_model_bytes":
            ph = lbl(labels, "phase")
            if ph: cum["mb"][ph] = v
        elif name == "legion_engine_model_seconds":
            ph = lbl(labels, "phase")
            if ph: cum["ms"][ph] = v
        elif name == "legion_engine_model_kind_bytes":
            d = dict(re.findall(r'(\w+)="([^"]*)"', labels))
            if d.get("phase") and d.get("kind"):
                cum["kd"][(d["phase"], d["kind"])] = v
        elif name == "legion_engine_stage_model_kind_bytes":
            d = dict(re.findall(r'(\w+)="([^"]*)"', labels))
            if d.get("phase") and d.get("stage") is not None and d.get("kind"):
                cum["skd"][(d["phase"], d["stage"], d["kind"])] = v
                S.stages = max(S.stages, int(d["stage"]) + 1)
        elif name == "legion_engine_stage_busy_seconds":
            d = dict(re.findall(r'(\w+)="([^"]*)"', labels))
            if d.get("phase") and d.get("stage") is not None:
                cum["sb"][(d["phase"], d["stage"])] = v
    S.bw_hist.append((t, cum))
    prev = None
    for tt, cc in S.bw_hist:
        if t - tt <= S.bw_win:
            prev = (tt, cc)
            break
    if prev is not None and (t - prev[0]) >= 3.0:
        a = prev[1]
        if (any(v < a["mb"].get(k, v) for k, v in cum["mb"].items()) or
                any(v < a["ms"].get(k, v) for k, v in cum["ms"].items())):
            S.bw_hist.clear()
        else:
            dtb = t - prev[0]
            for ph in BW_PHASES:
                dev = sum(cum["kd"].get((ph, k), 0.0) - a["kd"].get((ph, k), 0.0)
                          for k in DEV_KINDS)
                lnk = sum(cum["kd"].get((ph, k), 0.0) - a["kd"].get((ph, k), 0.0)
                          for k in LINK_KINDS)
                dsec = cum["ms"].get(ph, 0.0) - a["ms"].get(ph, 0.0)
                # GB/s per step-second (what the steps actually moved) and per wall-second
                # (what the machine moved for that phase, idle included).  The panel charts
                # the first; the wall figure is what a capacity budget is spent against.
                S.rates[("bw", ph)] = dev / dsec / 1e9 if dsec > 0.05 else 0.0
                S.rates[("link", ph)] = lnk / dsec / 1e9 if dsec > 0.05 else 0.0
                S.rates[("wall", ph)] = (dev + lnk) / dtb / 1e9
            for st in range(S.stages):
                k = str(st)
                d = sum(cum["skd"].get(("decode", k, kk), 0.0) - a["skd"].get(("decode", k, kk), 0.0)
                        for kk in DEV_KINDS)
                b = cum["sb"].get(("decode", k), 0.0) - a["sb"].get(("decode", k), 0.0)
                S.rates[("hbm", k)] = d / b / 1e9 if b > 0.05 else 0.0

    S.wall = wall_ledger(M, (watched_engine() or {}).get("pid"))
    infl = M.get(("legion_requests_in_flight", ""))
    run = M.get(("legion_engine_running", ""))
    wait = M.get(("legion_engine_waiting", ""))
    # Ms gauge added for the queue-age row: an engine predating it reads absent, and the
    # panel then shows the queued count without an age instead of a fake zero.
    wait_old = M.get(("legion_engine_waiting_oldest_ms", ""))
    # Token gauges added for the budget gate (4d6e463): resident window vs the cap.  An
    # engine predating them reads absent and the caption simply omits the window clause.
    win_res = M.get(("legion_engine_window_resident_tokens", ""))
    win_budget = M.get(("legion_engine_window_budget_tokens", ""))
    comp = M.get(("legion_completion_tokens_total", ""))
    prom = M.get(("legion_prompt_tokens_total", ""))
    acc_t = M.get(("legion_engine_spec_accepted_tokens", ""))
    drf_t = M.get(("legion_engine_spec_draft_tokens", ""))
    kvu = M.get(("legion_engine_kv_blocks_used", ""))
    kvt = M.get(("legion_engine_kv_blocks_total", ""))
    pre = M.get(("legion_engine_kv_preemptions", ""))
    arate = M.get(("legion_engine_spec_acceptance_rate", ""))
    mlen = M.get(("legion_engine_spec_mean_accepted_length", ""))
    itk = M.get(("legion_engine_spec_mean_k", ""))
    pch = M.get(("legion_engine_prefix_cache_hit_tokens", ""))
    ngram = M.get(("legion_engine_ngram_cache_hit_rate", ""))
    itl_s = M.get(("legion_inter_token_latency_seconds_sum", ""))
    itl_c = M.get(("legion_inter_token_latency_seconds_count", ""))
    tt_s = M.get(("legion_time_to_first_token_seconds_sum", ""))
    tt_c = M.get(("legion_time_to_first_token_seconds_count", ""))

    dt = t - S.prev_t if S.prev_t else 0.0
    if dt > 0.2 and S.prev:
        def delta(name, cur):
            a = S.prev.get(name)
            return None if (a is None or cur is None or cur < a) else (cur - a) / dt
        reset = any(S.prev.get(k) is not None and v is not None and v < S.prev[k]
                    for k, v in ((("legion_completion_tokens_total", ""), comp),
                                 (("legion_prompt_tokens_total", ""), prom),
                                 (("legion_inter_token_latency_seconds_count", ""), itl_c),
                                 (("legion_time_to_first_token_seconds_count", ""), tt_c)))
        if reset:                 # the engine restarted: a window spanning it is poison
            for w in (S.w_dec, S.w_pp, S.w_acc, S.w_drf, S.w_itl, S.w_ttft):
                w.h.clear()
    S.prev = {("legion_completion_tokens_total", ""): comp,
              ("legion_prompt_tokens_total", ""): prom,
              ("legion_engine_spec_accepted_tokens", ""): acc_t,
              ("legion_engine_spec_draft_tokens", ""): drf_t,
              ("legion_inter_token_latency_seconds_sum", ""): itl_s,
              ("legion_inter_token_latency_seconds_count", ""): itl_c,
              ("legion_time_to_first_token_seconds_sum", ""): tt_s,
              ("legion_time_to_first_token_seconds_count", ""): tt_c}
    S.prev_t = t

    # ---- rates: windowed slopes, each with the number of events behind it ----
    # These counters only step when a request finishes.  Read one tick apart they are a
    # spike train sitting on zero, which is why the old tiles showed "0.0 tok/s" while the
    # box decoded at full tilt and "25733 ms" of ITL off a single straggler.  Slopes over
    # RATE_WIN are the same arithmetic restricted to a window a request can actually fill.
    S.w_dec.add(t, comp)
    S.w_pp.add(t, prom)
    S.w_acc.add(t, acc_t)
    S.w_drf.add(t, drf_t)
    S.w_pre.add(t, pre)
    S.w_itl.add(t, itl_s, itl_c)
    S.w_ttft.add(t, tt_s, tt_c)
    dec_rate = S.w_dec.slope()
    dec_ev = S.w_dec.events()
    pp_rate = S.w_pp.slope()
    pp_ev = S.w_pp.events()
    # Nothing finished inside the window is not the same claim as the box moved nothing.
    # A deep-window fleet can decode for minutes without completing a request, and a
    # measured rate of exactly zero there would be the "0.0 tok/s flatline" all over again.
    if dec_ev == 0:
        dec_rate = None
    if pp_ev == 0:
        pp_rate = None
    # Which ruler produced the number shown: "finish" = tokens of completed requests,
    # "live" = per-token counter slope from the previous /v1/stats poll (one tick stale by
    # construction - the fetch runs after the push site). A live-window slope still needs
    # two polls with a step between them, so it stays None right after boot.
    dec_src = pp_src = None
    if dec_rate is None and S.cont_dec is not None:
        dec_rate, dec_src = S.cont_dec, "live"
    if pp_rate is None and S.cont_pp is not None:
        pp_rate, pp_src = S.cont_pp, "live"
    spec_acc_rate = S.w_acc.slope()
    spec_drf_rate = S.w_drf.slope()
    pre_rate = S.w_pre.slope()
    pre_n = S.w_pre.events()
    if pre_n == 0:
        pre_rate = None
    itl, itl_n = S.w_itl.mean()
    itl = itl * 1000.0 if itl is not None else None
    ttft, ttft_n = S.w_ttft.mean()
    ttft = ttft * 1000.0 if ttft is not None else None
    # Second ruler, independent of the counters: what the engine itself timed per request.
    # The median is over completed requests, so a fleet stuck in rider mode shows up as
    # "30 / 2 / 0.4 tok/s across 12 requests" instead of one plausible-looking average.
    tg_req = req_stats(S.req, "tg", TG_WIN, t)
    pp_req = req_stats(S.req, "pp", TG_WIN, t)
    ttft_req = req_stats(S.req, "ttft", TG_WIN, t)
    link_req = req_stats(S.req, "dlink", TG_WIN, t)
    busy_req = sum(1 for r in S.req if t - r["t"] <= TG_WIN)
    if acc_t is not None and drf_t is not None:
        S.spec_hist.append((t, acc_t, drf_t))
    acc_win, acc_n, acc_a = acceptance_window(S.spec_hist)

    push("inflight", t, infl)
    push("running", t, run)
    push("waiting", t, wait)
    push("decode_tps", t, dec_rate, gap=True)
    push("pp_tps", t, pp_rate, gap=True)
    push("spec_acc_tps", t, spec_acc_rate)
    push("spec_drf_tps", t, spec_drf_rate)
    push("acceptance", t, acc_win, gap=True)
    push("acc_len", t, mlen)
    push("kv_used", t, kvu)
    push("kv_preempt", t, pre)          # cumulative, kept for the counter table
    push("preempt_min", t, pre_rate * 60.0 if pre_rate is not None else None, gap=True)
    push("itl_ms", t, itl, gap=True)
    push("ttft_ms", t, ttft, gap=True)
    push("ngram_hit", t, ngram)

    prev_b = S.busy_prev
    # Engine-metered bandwidth, from the slopes above.  The lifetime gauges are kept only as
    # "since boot" captions; the series the charts draw must be able to move.
    for (name, labels), v in M.items():
        if name == "legion_engine_model_gb_per_second":
            ph = lbl(labels, "phase") or "x"
            S.rates[("cum", ph)] = v
        elif name == "legion_engine_stage_memory_gb_per_second":
            st = lbl(labels, "stage")
            if st is not None:
                S.rates[("cumhbm", st)] = v
                S.stages = max(S.stages, int(st) + 1)
        elif name == "legion_engine_roofline_memory_gb_per_second":
            st = lbl(labels, "stage")
            if st is not None:
                CAPS["hbm_" + st] = v
        elif name == "legion_engine_roofline_link_gb_per_second":
            st = lbl(labels, "stage")
            if st is not None:
                CAPS["link_" + st] = v
        elif name == "legion_engine_model_link_gb_per_second":
            ph = lbl(labels, "phase")
            S.rates[("cumlink", ph or "x")] = v
    for ph in BW_PHASES:
        push("bw_" + ph, t, S.rates.get(("bw", ph), 0.0))
        push("link_" + ph, t, S.rates.get(("link", ph), 0.0))
    for st in range(S.stages):
        push("hbm_" + str(st), t, S.rates.get(("hbm", str(st)), 0.0))
    # busy ratio over the interval: slope of cumulative busy seconds, by phase
    cur_b = {}
    for (name, labels), v in M.items():
        if name != "legion_engine_stage_busy_seconds":
            continue
        st = lbl(labels, "stage")
        ph = lbl(labels, "phase")
        if st is None or not ph:
            continue
        cur_b[(ph, st)] = v
        pk = prev_b.get((ph, st))
        if pk is not None and dt > 0.2:
            push("busy_" + ph + "_" + st, t, max(0.0, (v - pk) / dt))
        if ph == "decode":
            S.stages = max(S.stages, int(st) + 1)
    S.busy_prev = cur_b

    # NVML
    rows = nv.sample()
    if rows:
        gpu_ownership(rows)
        attach_plan(rows)
        with S.lock:
            S.gpus.append((t, rows))
        # NVML's PCIe throughput counters are not implemented on every board - a SXM2 V100
        # answers UNSUPPORTED - so a carried-over 0 would put a made-up figure on a bandwidth
        # panel.  When the counters are absent the series stays empty and the page says why.
        if any(r["pcie_ok"] for r in rows):
            push("pcie_rx", t, sum(r["rx"] for r in rows))
            push("pcie_tx", t, sum(r["tx"] for r in rows))

    # conv-tier disk (device resolved from where the tier actually lives)
    tier_cfg = conv_tier()
    cdir, cdevs, ckind, csrc = (tier_cfg["dir"], tier_cfg["devs"],
                                tier_cfg["kind"], tier_cfg["src"])
    ds = disk_sample(cdevs)
    if ds:
        key = ",".join(cdevs)
        if key != S.disk_key:
            # counter basis changed (disk swap / tier move): drop the stale rate
            S.disk_key, S.disk_prev, S.disk_last = key, None, (None, None)
        if S.disk_prev:
            ddr = (ds[0] - S.disk_prev[0]) / dt if dt > 0 else 0
            ddw = (ds[1] - S.disk_prev[1]) / dt if dt > 0 else 0
            push("disk_rd", t, max(ddr, 0) / 1048576.0)
            push("disk_wr", t, max(ddw, 0) / 1048576.0)
            S.disk_last = (max(ddr, 0) / 1048576.0, max(ddw, 0) / 1048576.0)
        S.disk_prev = ds

    # conv-tier capacity, walked on its own thread and drained here
    with S.lock:
        pend, S.tier_pending = S.tier_pending, None
    if pend:
        push("tier_gib", pend["t"], pend["gib"])
        if pend["rate_mibs"] is not None:      # first sample has no baseline
            push("tier_rate", pend["t"], pend["rate_mibs"])
        S.tier = pend

    # log tail: recent requests
    p = follow_log()
    if p:
        if p != S.log_path:
            S.log_path, S.log_off = p, 0
            S.led.clear()          # a new boot's bills are not the old boot's
        S.log_off, rows2, led2 = tail_requests(p, S.log_off)
        for r in rows2:
            S.recent.appendleft(r)
            S.req.append(r)
        for v in led2:
            S.led.append((time.time(), v))

    tot_bytes = None
    _stats = fetch_stats() or {}
    # Compute the fallback slopes every tick, including while the finish-event ruler still
    # answers, so the numbers are current the moment the primary goes quiet. A boot swap
    # lowers uptime: drop the baseline rather than slope across the restart.
    S.cont_dec = S.cont_pp = None
    up = _stats.get("uptime")
    gt, pt = _stats.get("gen_tokens"), _stats.get("prompt_tokens")
    if up is not None and S.stats_uptime is not None and up < S.stats_uptime:
        S.w_cdec.h.clear()
        S.w_cpp.h.clear()
    S.stats_uptime = up
    if gt is not None:
        S.w_cdec.add(t, gt)
    if pt is not None:
        S.w_cpp.add(t, pt)
    S.cont_dec = S.w_cdec.slope()
    S.cont_pp = S.w_cpp.slope()
    S.last = {
        "t": t, "inflight": infl, "running": run, "waiting": wait, "wait_old_ms": wait_old,
        "win_res": win_res, "win_budget": win_budget,
        # Per-request live rows, straight from the engine's own table (see fetch_stats).
        "live": _stats, "phases": phase_split(_stats, t),
        "decode_tps": dec_rate, "pp_tps": pp_rate,
        "dec_src": dec_src, "pp_src": pp_src,
        "acceptance": arate, "acc_len": mlen,
        "acc_win": acc_win, "acc_n": acc_n, "acc_a": acc_a, "acc_min": ACC_MIN_DRAFTS,
        "spec": spec_caption(),
        "mean_k": itk, "itl_ms": itl, "ttft_ms": ttft,
        # Every rate here names its window and its sample, because a number without the
        # sample size is not a measurement (the standing rule for this box).
        "dec_ev": dec_ev, "pp_ev": pp_ev, "itl_n": itl_n, "ttft_n": ttft_n,
        "rate_win": int(RATE_WIN), "tg_win": int(TG_WIN),
        "pre_rate_min": pre_rate * 60.0 if pre_rate is not None else None,
        "pre_n": pre_n, "pre_win": int(S.w_pre.win),
        "tg_req": tg_req, "pp_req": pp_req, "ttft_req": ttft_req,
        "link_req": link_req, "req_done": busy_req,
        "ngram_hit": ngram, "prefix_hit": pch,
        "spec_acc_tps": spec_acc_rate, "spec_drf_tps": spec_drf_rate,
        "kv_used": kvu, "kv_total": kvt, "kv_preempt": pre,
        "bw_prefill": S.rates.get(("bw", "prefill")),
        "bw_decode": S.rates.get(("bw", "decode")),
        "bw_draft": S.rates.get(("bw", "draft")),
        "bw_cum": {ph: S.rates.get(("cum", ph)) for ph in BW_PHASES},
        "bw_wall": {ph: S.rates.get(("wall", ph)) for ph in BW_PHASES},
        "bw_window": round(S.bw_win),
        "link_decode": S.rates.get(("link", "decode")),
        "link_prefill": S.rates.get(("link", "prefill")),
        "link_cum": {ph: S.rates.get(("cumlink", ph)) for ph in BW_PHASES},
        "gpus": list(rows) if rows else None,
        # What the per-card split rests on: the engine's own load-time plan, its timestamp,
        # and which part number maps to which physical card. Without this the bar segments
        # are unattributable colours.  "host" is the same bookkeeping for RAM, which the
        # engine prints on one line and nothing else on this page reports.
        "plan": {"ts": (S.memplan or {}).get("ts"),
                 "parts": sorted(k for k in (S.memplan or {}).get("parts", {})
                                 if k.startswith("CUDA")),
                 "cuda": (watched_engine().get("cuda") or ""),
                 "cards": len([k for k in (S.memplan or {}).get("parts", {})
                               if k.startswith("CUDA")]),
                 "host": (S.memplan or {}).get("parts", {}).get("host"),
                 "mem": host_ram()},
        "pcie_ok": (any(r["pcie_ok"] for r in rows) if rows else None),
        "disk_dir": cdir, "disk_dev": "+".join(cdevs),
        "disk_medium": ckind, "disk_src": csrc,
        "disk_rd": S.disk_last[0], "disk_wr": S.disk_last[1],
        "tier": S.tier,
        "wall": S.wall,
        "recent": list(S.recent)[:10],
        "ledger": ledger_window(S.led),
        "stages": S.stages,
        "caps": {k.split("_", 1)[1]: v for k, v in CAPS.items() if k.startswith("hbm_")},
        "caps_link": {k.split("_", 1)[1]: v for k, v in CAPS.items() if k.startswith("link_")},
        "busy": {st: (list(S.series.get("busy_decode_" + st, []))[-1][1]
                     if S.series.get("busy_decode_" + st) else None)
                 for st in [str(i) for i in range(S.stages)]},
        "busy_prefill": {st: (list(S.series.get("busy_prefill_" + st, []))[-1][1]
                     if S.series.get("busy_prefill_" + st) else None)
                 for st in [str(i) for i in range(S.stages)]},
        "boot": S.boot,
        "engine_up": S.engine_up,
    }


def read_boot():
    p = newest_log()
    if not p:
        return
    try:
        with open(p, "r", errors="replace") as f:
            ver = None
            for line in f:
                m = re.search(r'legion starting version="([^"]+)"', line)
                if m:
                    ver = m.group(1)
                m = re.search(r"host tier past.*host_gib=([\d.]+)", line)
                if m:
                    S.boot["host_gib"] = float(m.group(1))
                m = re.search(r"expert_host_mib=(\d+)", line)
                if m:
                    S.boot["expert_host_mib"] = int(m.group(1))
        if ver:
            S.boot["version"] = ver
            S.boot["log"] = os.path.basename(p)
        S.memplan = memory_plan(p)
        if S.memplan:
            S.boot["plan_ts"] = S.memplan.get("ts")
            S.boot["plan_parts"] = sorted(k for k in S.memplan.get("parts", {}) if k.startswith("CUDA"))
    except OSError:
        pass


# read_boot() ran from main() once, and nothing else ever refreshed S.boot.
_boot_read_at = [0.0]


def follow_log():
    """The log to tail now, with the boot block that belongs to it.

    `read_boot` used to run once at startup, so after every `legion-lane.sh restart` the panel went on
    describing the boot it had been started against - version, host_gib, expert_host_mib and the log
    name a reader uses to answer "which boot am I looking at" (measured 2026-12-10: the panel born at
    the 14:04 boot still claimed 140430 while the 19:04 boot was serving). Re-reading whenever the boot
    block names another file than the newest log also survives the other failure mode, where the switch
    happens before the engine has printed its version line: `read_boot` leaves `log` alone then, so the
    next tick tries again, bounded by 30 s because the scan is over the whole file.
    """
    p = newest_log()
    if not p:
        return None
    if S.boot.get("log") != os.path.basename(p) and time.time() - _boot_read_at[0] > 30:
        _boot_read_at[0] = time.time()
        read_boot()
    return p


def loop(nv):
    while True:
        try:
            collect_once(nv)
        except Exception as e:
            S.last["err"] = repr(e)
        time.sleep(1.0)


# ------------------------------------------------------------------- web ---

def snap_arrays():
    out = {}
    with S.lock:
        items = list(S.series.items())
    for k, d in items:
        vals = list(d)
        out[k] = {"t": [v[0] for v in vals[-360:]],
                  "v": [None if v[1] is None else round(v[1], 3) for v in vals[-360:]]}
    return out


HTML = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "perf_panel.html")).read()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, ctype, body):
        b = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/index"):
            self._send(200, "text/html; charset=utf-8", HTML)
        elif self.path.startswith("/api/live"):
            # snap_arrays takes the lock itself; nesting it here would deadlock
            # (plain Lock is not reentrant).  S.last is replaced wholesale each
            # tick, so a shallow copy is a safe snapshot to serialise.
            with S.lock:
                last = dict(S.last)
            body = json.dumps({"last": last, "hist": snap_arrays()})
            self._send(200, "application/json", body)
        elif self.path.startswith("/healthz"):
            self._send(200, "text/plain", "ok")
        else:
            self._send(404, "text/plain", "no")


def main():
    nv = Nvml()
    read_boot()
    threading.Thread(target=loop, args=(nv,), daemon=True).start()
    threading.Thread(target=tier_thread, daemon=True).start()
    srv = ThreadingHTTPServer((BIND, PORT), H)
    print("panel on :%d nvml=%s lb=%s" % (PORT, nv.ok, LB_URL), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
