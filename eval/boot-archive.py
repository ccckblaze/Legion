#!/usr/bin/env python3
"""Archive one production boot: config + time window + raw log, nothing model-facing on stdout."""
import gzip, hashlib, json, os, re, subprocess, sys, time, pathlib

CARDS = sys.argv[1] if len(sys.argv) > 1 else "4"
LOGD = pathlib.Path("/data/work/legion/logs")
ARCH = pathlib.Path("/data/work/lane-archive")
PAT = re.compile(r"conv tier|memory plan part=|KV pool sizing|KV cache:|model loaded|VRAM after load|expert cache|listening|warmup shapes|sampling defaults|WARN|ERROR")

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

logs = sorted(LOGD.glob(f"legion-{CARDS}-*.log"))
if not logs:
    print("ARCHIVE-FAIL no-log"); sys.exit(1)
log = logs[-1]
boot = re.search(r"(\d{8})-(\d{6})", log.name)
bootstamp = f"{boot.group(1)}T{boot.group(2)}" if boot else "unknown"
# The pidfile is only a hint: /tmp/legion-lane-4.pid survived its own process on 2026-12-01 and
# pointed the archive at a dead pid, which printed flag_count of all zeros and an empty start
# without saying that the attribution had failed. Resolve by evidence - a pidfile whose process
# is actually serving this lane's port - and never trust a pid that cannot be checked.
port = os.environ.get("LEGION_PORT", "8090")


def serving(pid):
    try:
        cmd = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return ""
    return cmd.strip() if " serve" in " " + cmd.strip() + " " and f"--port {port}" in cmd else ""


pid, argv = "", ""
for cand in (f"/data/work/legion/logs/lane-{CARDS}.pid", f"/tmp/legion-lane-{CARDS}.pid"):
    p = pathlib.Path(cand)
    if not p.exists():
        continue
    try:
        n = int(p.read_text().strip())
    except ValueError:
        continue
    cmd = serving(n)
    if cmd:
        pid, argv = n, cmd
        break
if not pid:
    found = subprocess.Popen(["pgrep", "-f", f"serve.*--port {port}"], stdout=subprocess.PIPE
                             ).communicate()[0].decode().split()
    if found:
        pid = int(found[0])
        argv = serving(pid)
started = ""
if pid and os.path.exists("/proc/%s/stat" % pid):
    ticks = float(open("/proc/%s/stat" % pid).read().split()[21]) / os.sysconf("SC_CLK_TCK")
    btime = int([l for l in open("/proc/stat") if l.startswith("btime")][0].split()[1])
    started = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(btime + ticks))
health = subprocess.Popen(["curl", "-s", "-m", "5", "http://127.0.0.1:%s/health" % port],
                          stdout=subprocess.PIPE).communicate()[0].decode(errors="replace")
try:
    h = json.loads(health)
except Exception:
    h = {"raw_len": len(health)}
raw = log.read_bytes()
lines = [l for l in raw.decode(errors="replace").splitlines() if PAT.search(l)]
nwarn = sum(1 for l in raw.decode(errors="replace").splitlines() if " WARN " in l or " ERROR " in l)
binsha = ""
if pid:
    out = subprocess.Popen(["sha256sum", f"/proc/{pid}/exe"], stdout=subprocess.PIPE
                           ).communicate()[0].decode(errors="replace").split()
    binsha = out[0][:12] if out else ""
now = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
same = sorted(ARCH.glob(f"*-{CARDS}c-legionboot{bootstamp}"))
if same:
    d = same[-1]
else:
    d = ARCH / ("%s-%sc-legionboot%s" % (now, CARDS, bootstamp))
    d.mkdir(parents=True, exist_ok=False)
(d / "engine.log.gz").write_bytes(gzip.compress(raw, 6))
(d / "cmdline.txt").write_text(argv + "\n")
(d / "boot.lines").write_text("\n".join(lines) + "\n")
fc = {f: len(re.findall("(?:^|\s)" + re.escape(f) + "(?:\s|$)", argv)) for f in ["--undeclared-tool-calls", "--conv-disk", "--mmproj", "--max-batch-tokens", "--qsa-scores-tc", "--weights-fp16 load", "--pipeline-groups"]}
lane = pathlib.Path("/data/work/legion/lane.env")
if lane.exists():
    (d / "lane.env.redacted").write_text(re.sub(r"sk-[A-Za-z0-9_.:-]{8,}", "REDACTED", lane.read_text()))
man = {"archived_utc": now, "cards": CARDS, "log": str(log), "log_bytes": len(raw), "log_sha256": sha(log),
       "boot_stamp": bootstamp, "process_start": started, "pid": pid, "exe_sha12": binsha, "health": h,
       "flag_count": fc, "warn_error_lines": nwarn, "boot_lines": len(lines),
       "archive_sha256": sha(d / "engine.log.gz")}
(d / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
print("ARCHIVE-OK", d.name)
print("  log_bytes=%d boot_lines=%d warn_err=%d gzip=%d" % (len(raw), len(lines), nwarn, (d / "engine.log.gz").stat().st_size))
print("  flags=%s" % json.dumps(fc, sort_keys=True))
print("  health: status=%s git=%s models=%s" % (h.get("status"), h.get("git"), len(h.get("models", []))))
print("  window: start=%s pid=%s exe=%s logsha12=%s" % (started, pid or "-", binsha or "-", man["log_sha256"][:12]))
