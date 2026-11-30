#!/usr/bin/env python3
"""AC922 Legion performance panel: real bandwidth + concurrency telemetry.

Single-file stdlib-only collector + web UI. Sources:
  - engine /metrics (Prometheus): concurrency gauges, token counters
    (deltas = true aggregate tok/s), spec acceptance, KV usage, engine-metered
    per-stage HBM GB/s and NVLink GB/s, model bytes delivered;
  - NVML via ctypes: per-GPU PCIe rx/tx KB/s (the host-reach channel),
    SM/mem utilization, VRAM, temp, power;
  - /proc/diskstats: conv-tier NVMe read/write bytes/s;
  - engine log tail: recent "request done" lines (per-request ttft/tg/spec).

Run on the server:  python3 perf_panel.py  (env: LB_URL, LB_API_KEY,
LEGION_LOG_GLOB, PANEL_PORT).  UI: http://<host>:8077/
"""
import ctypes
import glob
import json
import os
import re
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
PORT = int(os.environ.get("PANEL_PORT", "8077"))
BIND = os.environ.get("PANEL_BIND", "127.0.0.1")
HIST = int(os.environ.get("PANEL_HIST", "1800"))  # seconds of history kept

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


# ------------------------------------------------------------------ disk ---

def disk_sample():
    try:
        with open("/proc/diskstats") as f:
            for line in f:
                p = line.split()
                if len(p) >= 14 and p[2] in ("nvme0n1", "nvme1n1", "nvme2n1"):
                    return (int(p[5]) * 512, int(p[9]) * 512)  # read, write bytes
    except OSError:
        pass
    return None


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
        self.boot = {}
        self.last = {}         # last instantaneous row for tiles
        self.engine_up = False
        self.prev = {}         # counter snapshot
        self.prev_t = 0.0
        self.disk_prev = None
        self.log_off = 0
        self.log_path = None
        self.stages = 0
        self.busy_prev = {}


S = State()
CAPS = {}  # static per-stage caps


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

    push("inflight", t, infl)
    push("running", t, run)
    push("waiting", t, wait)
    push("decode_tps", t, dec_rate)
    push("pp_tps", t, pp_rate)
    push("spec_acc_tps", t, spec_acc_rate)
    push("spec_drf_tps", t, spec_drf_rate)
    push("acceptance", t, arate)
    push("acc_len", t, mlen)
    push("kv_used", t, kvu)
    push("kv_preempt", t, pre)
    push("itl_ms", t, itl)
    push("ttft_ms", t, ttft)
    push("ngram_hit", t, ngram)

    prev_b = S.busy_prev
    # engine-metered bandwidth: per-phase effective + per-stage HBM/link
    for (name, labels), v in M.items():
        if name == "legion_engine_model_gb_per_second":
            ph = lbl(labels, "phase") or "x"
            push("bw_" + ph, t, v)
        elif name == "legion_engine_stage_memory_gb_per_second":
            st = lbl(labels, "stage")
            if st is not None:
                push("hbm_" + st, t, v)
                S.stages = max(S.stages, int(st) + 1)
        elif name == "legion_engine_roofline_memory_gb_per_second":
            st = lbl(labels, "stage")
            if st is not None:
                CAPS["hbm_" + st] = v
        elif name == "legion_engine_model_link_gb_per_second":
            ph = lbl(labels, "phase")
            push("link_" + (ph or "x"), t, v)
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
        with S.lock:
            S.gpus.append((t, rows))
        push("pcie_rx", t, sum(r["rx"] for r in rows))
        push("pcie_tx", t, sum(r["tx"] for r in rows))

    # disk
    ds = disk_sample()
    if ds:
        if S.disk_prev:
            ddr = (ds[0] - S.disk_prev[0]) / dt if dt > 0 else 0
            ddw = (ds[1] - S.disk_prev[1]) / dt if dt > 0 else 0
            push("disk_rd", t, max(ddr, 0) / 1048576.0)
            push("disk_wr", t, max(ddw, 0) / 1048576.0)
        S.disk_prev = ds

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
        "mean_k": itk, "itl_ms": itl, "ttft_ms": ttft,
        "ngram_hit": ngram, "prefix_hit": pch,
        "spec_acc_tps": spec_acc_rate, "spec_drf_tps": spec_drf_rate,
        "kv_used": kvu, "kv_total": kvt, "kv_preempt": pre,
        "bw_prefill": M.get(("legion_engine_model_gb_per_second", '{phase="prefill"}')),
        "bw_decode": M.get(("legion_engine_model_gb_per_second", '{phase="decode"}')),
        "bw_draft": M.get(("legion_engine_model_gb_per_second", '{phase="draft"}')),
        "link_decode": M.get(("legion_engine_model_link_gb_per_second", '{phase="decode"}')),
        "link_prefill": M.get(("legion_engine_model_link_gb_per_second", '{phase="prefill"}')),
        "gpus": rows[-6:] if rows else None,
        "recent": list(S.recent)[:10],
        "stages": S.stages,
        "caps": {k.split("_", 1)[1]: v for k, v in CAPS.items() if k.startswith("hbm_")},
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
    for k, d in S.series.items():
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
            with S.lock:
                body = json.dumps({"last": S.last, "hist": snap_arrays()})
            self._send(200, "application/json", body)
        elif self.path.startswith("/healthz"):
            self._send(200, "text/plain", "ok")
        else:
            self._send(404, "text/plain", "no")


def main():
    nv = Nvml()
    read_boot()
    threading.Thread(target=loop, args=(nv,), daemon=True).start()
    srv = ThreadingHTTPServer((BIND, PORT), H)
    print("panel on :%d nvml=%s lb=%s" % (PORT, nv.ok, LB_URL), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
