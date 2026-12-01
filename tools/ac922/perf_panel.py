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
                "--resident-window-budget": "window_budget"}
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
        r["procs"] = [[p, m, names.get(p, "?")] for p, m in ps]
        r["own"] = any(p in mine for p, _ in ps)
        r["other"] = bool(ps) and not r["own"]
        # Split the MiB by owner, not the card by verdict: one card can carry the
        # watched engine and a stranger at the same time, and a bar has to add up.
        r["own_mib"] = sum(m for p, m in ps if p in mine)
        r["other_mib"] = sum(m for p, m in ps if p not in mine)
        # VRAM committed but the compute-apps list named nobody: the driver hides
        # other users' processes unless the panel runs privileged. Say so.
        r["unclaimed"] = (not ps) and (r.get("used", 0) > 0)
    return rows


def spec_caption():
    """The draft shape in force, because an acceptance figure means nothing without
    it: `--spec-depth-stop` switches drafting off past a window depth, so most of a
    deep-window fleet simply never drafts."""
    e = watched_engine()
    return {"mode": e.get("spec"), "k": e.get("spec_k"),
            "depth_stop": e.get("spec_depth"), "groups": e.get("groups"),
            "min_group": e.get("min_group"), "cuda": e.get("cuda"),
            "port": e.get("port"), "name": e.get("name"), "pid": e.get("pid")}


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
    """
    pts = list(hist)
    if len(pts) < 2:
        return None, None
    floor = ACC_MIN_DRAFTS if min_drafts is None else min_drafts
    t1, a1, d1 = pts[-1]
    base = None
    for p in pts:
        if t1 - p[0] <= span:
            base = p
            break
    if base is None or a1 < base[1] or d1 < base[2]:
        return None, None            # a restart reset the counters
    dd = d1 - base[2]
    if dd < floor:
        return None, int(dd)
    return (a1 - base[1]) / dd, int(dd)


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


def kv_pairs(text):
    out = {}
    for m in re.finditer(r"(\w+)=([\d.]+)", text):
        try:
            out[m.group(1)] = float(m.group(2))
        except ValueError:
            pass
    return out


def tail_requests(path, prev_off):
    """Return (new_offset, [rows]) parsing 'request done' lines since prev_off."""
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
        rows.append({
            "pt": int(q["prompt_tokens"]),
            "cached": int(q.get("cached_tokens", 0)),
            "ct": ct,
            "ttft": round(ttft, 1),
            "tg": round(q.get("decode_tok_s", 0.0), 2),
            "wall": round(q.get("seconds", 0.0), 2),
            "t": int(time.time()),
        })
    nl = data.rfind(b"\n")
    return (start + nl + 1 if nl >= 0 else size), rows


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
        self.disk_prev = None
        self.disk_key = None
        self.disk_last = (None, None)
        self.tier = None       # last conv-tier capacity sample
        self.tier_prev = None
        self.tier_pending = None
        self.log_off = 0
        self.log_path = None
        self.stages = 0
        self.busy_prev = {}
        # Interval slopes of the engine's cumulative counters.  The engine also publishes
        # model_gb_per_second / stage_memory_gb_per_second, but those are lifetime averages
        # since boot: on a box booted an hour ago they draw a flat line however hard the last
        # window worked, which is the wrong ruler for a live panel.
        self.cum = None            # last snapshot of the cumulative counters
        self.rates = {}            # key -> GB/s over the panel's bandwidth window
        self.bw_win = max(5.0, float(os.environ.get("PANEL_BW_WIN", "20")))
        self.bw_hist = deque(maxlen=int(self.bw_win) + 2)


S = State()
CAPS = {}  # static per-stage caps

# The engine's byte counters partition exactly: model_bytes{phase} equals the sum of
# model_kind_bytes{phase,kind} over these two sets (verified against a live /metrics body).
DEV_KINDS = ("dense", "experts_device", "kv")        # read from GPU memory
LINK_KINDS = ("experts_host", "kv_host", "staged")   # moved over the host link
BW_PHASES = ("decode", "prefill", "draft")


def push(key, t, v):
    d = S.series.get(key)
    if d is None:
        d = S.series[key] = deque(maxlen=HIST)
    d.append((t, v if v is not None else 0.0))


def newest_log():
    c = sorted(glob.glob(LOG_GLOB), key=lambda p: os.path.getmtime(p))
    return c[-1] if c else None


def collect_once(nv):
    t = time.time()
    try:
        M = fetch_metrics()
        S.engine_up = True
    except Exception:
        S.engine_up = False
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

    infl = M.get(("legion_requests_in_flight", ""))
    run = M.get(("legion_engine_running", ""))
    wait = M.get(("legion_engine_waiting", ""))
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
    dec_rate = pp_rate = spec_acc_rate = spec_drf_rate = None
    itl = ttft = None
    if dt > 0.2 and S.prev:
        def delta(name, cur):
            a = S.prev.get(name)
            return None if (a is None or cur is None or cur < a) else (cur - a) / dt
        dec_rate = delta(("legion_completion_tokens_total", ""), comp)
        pp_rate = delta(("legion_prompt_tokens_total", ""), prom)
        spec_acc_rate = delta(("legion_engine_spec_accepted_tokens", ""), acc_t)
        spec_drf_rate = delta(("legion_engine_spec_draft_tokens", ""), drf_t)
        # mean ITL / TTFT over the interval: slope-of-slopes
        ds, dc = delta(("legion_inter_token_latency_seconds_sum", ""), itl_s), \
                 delta(("legion_inter_token_latency_seconds_count", ""), itl_c)
        if ds is not None and dc and dc > 0:
            itl = ds / dc * 1000.0
        ts, tc = delta(("legion_time_to_first_token_seconds_sum", ""), tt_s), \
                 delta(("legion_time_to_first_token_seconds_count", ""), tt_c)
        if ts is not None and tc and tc > 0:
            ttft = ts / tc * 1000.0
    S.prev = {("legion_completion_tokens_total", ""): comp,
              ("legion_prompt_tokens_total", ""): prom,
              ("legion_engine_spec_accepted_tokens", ""): acc_t,
              ("legion_engine_spec_draft_tokens", ""): drf_t,
              ("legion_inter_token_latency_seconds_sum", ""): itl_s,
              ("legion_inter_token_latency_seconds_count", ""): itl_c,
              ("legion_time_to_first_token_seconds_sum", ""): tt_s,
              ("legion_time_to_first_token_seconds_count", ""): tt_c}
    S.prev_t = t
    if acc_t is not None and drf_t is not None:
        S.spec_hist.append((t, acc_t, drf_t))
    acc_win, acc_n = acceptance_window(S.spec_hist)

    push("inflight", t, infl)
    push("running", t, run)
    push("waiting", t, wait)
    push("decode_tps", t, dec_rate)
    push("pp_tps", t, pp_rate)
    push("spec_acc_tps", t, spec_acc_rate)
    push("spec_drf_tps", t, spec_drf_rate)
    push("acceptance", t, acc_win)
    push("acc_len", t, mlen)
    push("kv_used", t, kvu)
    push("kv_preempt", t, pre)
    push("itl_ms", t, itl)
    push("ttft_ms", t, ttft)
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
    p = newest_log()
    if p:
        if p != S.log_path:
            S.log_path, S.log_off = p, 0
        S.log_off, rows2 = tail_requests(p, S.log_off)
        for r in rows2:
            S.recent.appendleft(r)

    tot_bytes = None
    S.last = {
        "t": t, "inflight": infl, "running": run, "waiting": wait,
        "decode_tps": dec_rate, "pp_tps": pp_rate,
        "acceptance": arate, "acc_len": mlen,
        "acc_win": acc_win, "acc_n": acc_n, "acc_min": ACC_MIN_DRAFTS,
        "spec": spec_caption(),
        "mean_k": itk, "itl_ms": itl, "ttft_ms": ttft,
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
        "gpus": rows[-6:] if rows else None,
        "pcie_ok": (any(r["pcie_ok"] for r in rows) if rows else None),
        "disk_dir": cdir, "disk_dev": "+".join(cdevs),
        "disk_medium": ckind, "disk_src": csrc,
        "disk_rd": S.disk_last[0], "disk_wr": S.disk_last[1],
        "tier": S.tier,
        "recent": list(S.recent)[:10],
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
    except OSError:
        pass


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
                  "v": [round(v[1], 3) for v in vals[-360:]]}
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
