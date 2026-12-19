#!/bin/bash
# gate.sh <cards> <note>: the standing boot gate for the AC922 lane (docs/ac922-production-shape.md)
#
# One command, four claims, each with its evidence printed beside it: which binary is actually
# running, that the cold tier sits inside its wall, that the six quality fixtures are byte-stable,
# and that the window they ran in belonged to the gate alone.
set -uo pipefail
C=${1:-4}; NOTE=${2:-boot}
. /data/work/legion/lane.env
export LB_URL="http://127.0.0.1:${LEGION_PORT:-8090}"
export PROBE_BASE="$LB_URL"
[ -n "$PROBE_KEY" ] && [ -n "$LB_API_KEY" ] || { echo "GATE-ENV-FAIL keys"; exit 1; }
L=$(ls -t /data/work/legion/logs/legion-$C-*.log | head -1)
echo "GATE-START $(date +%H:%M:%S) $NOTE"
echo "LOG $(basename "$L") bytes=$(wc -c < "$L") warnerr=$(grep -acE ' WARN | ERROR ' "$L")"

# Provenance from behaviour, not from a banner: `legion --version` bakes the hash in build.rs with
# no rerun-if-changed on .git, so a tree moved forward still prints the old stamp. The digest of
# the executable held open by the pid serving this lane's --port cannot lag, and cannot be wrong.
PID=$(pgrep -f "serve.*--port ${LEGION_PORT:-8090}" | head -1)
WANT=${LEGION_BIN:-}
if [ -n "$PID" ] && [ -r "/proc/$PID/exe" ]; then
    echo "BIN pid=$PID running=$(sha256sum /proc/$PID/exe | cut -c1-12) lane.env=${WANT:-?} $(sha256sum "$WANT" 2>/dev/null | cut -c1-12)"
    if [ -n "$WANT" ] && [ "$(sha256sum /proc/$PID/exe | cut -c1-12)" != "$(sha256sum "$WANT" | cut -c1-12)" ]; then
        echo "BIN-MISMATCH the lane is not running the binary lane.env names: the swap needs a restart"
    fi
else
    echo "BIN-UNKNOWN nothing serves --port ${LEGION_PORT:-8090}"
fi
grep -aE 'conv tier: live|VRAM after load|memory plan part="host"' "$L" | sed -e 's/^.*INFO //' | cut -c1-95
cd /data/work/legion/eval || exit 1
# The tier's cap is a wall around the directory; a stranded blob is disk the wall cannot see, and
# /data full fails manifest writes, which strands more. One line, read-only, ~2 s.
TIER=$(printf '%s' "$LEGION_EXTRA" | sed -n 's/.*--conv-disk \([^ ]*\).*/\1/p')
if [ -n "$TIER" ]; then
    echo "DISK $(df -h /data | awk 'NR==2 {print $4 " free (" $5 " used)"}')"
    timeout 180 python3 ct-sweep.py "$TIER" --quiet 2>&1 | tail -1
fi

# A lane key belongs in `lane.env`, which is not tracked. This branch is a public fork, and 20 of our
# own files carried the live production key into it (#60.10h), so the claim is now checked beside the
# others: a boot is not "clean" while the tree can hand a credential to anyone who can read it.
echo "SECRET $(bash ../tools/ac922/lbkey.sh --check 2>&1 | tail -1)"

# The fixture is 18 short requests: two rounds of six whose hashes must match, then six for the
# accuracy pass. A foreign request inside that window joins the decode steps, and shared steps
# change the sums (#49) - so on a busy lane `det_same: false` measures the traffic, not the build.
# 2026-12-01: two of our own 2-token probes, answering an unrelated question, flipped the fib line
# and cost a false alarm on a binary that was fine. Count the window; say which one we have.
det_round() {
    local i=$1 off seg deep out
    off=$(wc -c < "$L")
    out=$(timeout 900 python3 -u qualLegion.py det 2>&1 | tail -1)
    seg=$(tail -c +$((off + 1)) "$L" | grep -ac "request done")
    deep=$(tail -c +$((off + 1)) "$L" | grep -aoE "prompt_tokens=[0-9]+" | awk -F= '$2 > 1000' | wc -l)
    echo "DET$i $out"
    if [ "$seg" -ne 18 ] || [ "$deep" -ne 0 ]; then
        echo "DET$i-CONTENDED requests=$seg/18 deep=$deep - that det_same is not a verdict; re-run with the lane quiet"
    else
        echo "DET$i-window-clean requests=18/18, no deep session"
    fi
}
for i in 1 2 3; do det_round $i; sleep 2; done
# The reply digest is not a reproducible quantity on this box, and pretending it is has
# already cost a false attribution (docs: §437 read a sha move as a build regression).
# Measured 2026-12-01 on one 4-card boot, same binary, same image, six samples:
# 66cf231c/ctok 156 (cold), 9d1b80cd/144 (x2), 8fb2a6c4/154 (x3) - the reasoning segment is
# greedy over steps shared with other streams, and shared steps move the sums (#49).
# What does not move is the answer: "1,005.50", one line.  Gate on that; keep the digests
# as annotation so a real content change still has a paper trail.
IMG=$(timeout 300 python3 /data/work/vl-probe.py img3 2>&1 | grep -a "^VL sha=")
printf '%s\n' "$IMG" | cut -c1-95 | sed 's/^/IMG /'
ok=$(printf '%s\n' "$IMG" | grep -ac "nums=\['1,005.50'\] clen=13")
n=$(printf '%s\n' "$IMG" | grep -ac .)
u=$(printf '%s\n' "$IMG" | awk '{print $2}' | sort -u | grep -ac .)
if [ "$ok" = "$n" ] && [ "$n" -eq 3 ]; then
    echo "IMG-OK 3/3 correct · $u distinct digests (digest is annotation, not a verdict)"
else
    echo "IMG-FAIL answer wrong or missing on $((n-ok)) of $n samples - the tower changed what it reads, not just how it rambles"
fi
echo "--- undecl(call) ---"; timeout 600 python3 -u undecl_probe.py call 2>&1 | tail -4
# The one claim every fixture above is blind to (#60.10b): MTP verification is exact, so a lane that
# stopped drafting inside the deep band passes det x3, the fixtures, NIAH and divprobe and still
# serves ~40% slower there (#60.10l). It costs a cold 260K prefill, so it is opt-in, not default.
if [ "${DEEPDRAFT:-0}" = "1" ]; then
    echo "--- deepdraft ---"
    timeout 1800 python3.11 ../tools/ac922/deepdraft.py --log "$L" 2>&1 | tail -7
else
    echo "DEEPDRAFT-SKIP export DEEPDRAFT=1 to assert the deep band drafts (adds ~5 min cold prefill)"
fi
python3 /data/work/legion/eval/boot-archive.py "$C"
echo "GATE-END $(date +%H:%M:%S)"
