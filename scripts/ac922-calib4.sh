#!/bin/bash
# AC922 4-card aggregate calibration: paired boots over the two shapes that drifted from
# docs/ac922-production-shape.md since the S7 measurement (123K C4 102.17, full window 86.2).
#
# Every arm is its own boot, so arms compare boot-to-boot with the same ruler rather than inside one
# boot (a decode window's rate depends on what the other window is doing, so same-boot A/B of step
# shapes measures the interference, not the shape). Each arm runs two rulers - the byte-exact full
# window at n=4, then the documented 123K C4 ladder - and archives its boot's log plus the engine's
# own window bill.
#
#   usage: scripts/ac922-calib4.sh [arm ...]     default: A0 A1 A2 A3 in order
#          scripts/ac922-calib4.sh check         the quiet guard only, exit 0 = safe to bench
#
# Arms: A0 control (today's argv) - A1 --long-pipeline-micro 1024 - A2 --prefill-slots 4 - A3 both.
# env: CALIB_GEN 512, CALIB_TOTAL 262144, CALIB_DEEP 123000, CALIB_DEEP_GEN 256,
#      CALIB_QUIET_S 300, CALIB_DIR /data/work/legion/calib, LANE 4, REPO /data/work/legion-src-tier
#
# The guard refuses to bench behind live traffic: with the user's own requests in the same window,
# an aggregate number says nothing about the shape. Stop production first (each arm restarts the
# lane itself), or wait for a quiet lane.
set -u

REPO=${REPO:-/data/work/legion-src-tier}
LANE_SH=${LANE_SH:-$REPO/scripts/legion-lane.sh}
LANE=${LANE:-4}
PORT=${LEGION_PORT:-8090}
KEY=${LEGION_API_KEY:-$(grep -aoE "sk-lm-[A-Za-z0-9:_-]+" /data/work/legion/lane.env | head -1)}
LOGDIR=${LOGDIR:-/data/work/legion/logs}
CALIB_DIR=${CALIB_DIR:-/data/work/legion/calib}
CALIB_GEN=${CALIB_GEN:-512}
CALIB_TOTAL=${CALIB_TOTAL:-262144}
CALIB_DEEP=${CALIB_DEEP:-123000}
CALIB_DEEP_GEN=${CALIB_DEEP_GEN:-256}
CALIB_QUIET_S=${CALIB_QUIET_S:-300}
FW=${FW:-/data/work/legion/fullwindow.py}
AGG=${AGG:-/data/work/legion/aggarm.py}
STAMP=$(date +%Y%m%d-%H%M%S)

arm_delta() {
  case "$1" in
    A0) echo "" ;;
    A1) echo "--long-pipeline-micro 1024" ;;
    A2) echo "--prefill-slots 4" ;;
    A3) echo "--long-pipeline-micro 1024 --prefill-slots 4" ;;
    *) return 1 ;;
  esac
}

latest_log() { ls -t "$LOGDIR"/legion-$LANE-*.log 2>/dev/null | head -1; }

# Seconds since the newest /v1 line in the running boot's log. 999999: no such line at all.
last_request_age() {
  local f stamp now epoch
  f=$(latest_log)
  [ -n "$f" ] || { echo 999999; return; }
  stamp=$(grep -aE "(POST|GET) /v1" "$f" | tail -1 | sed -n "s/^\([^ ]*\) .*/\1/p")
  [ -n "$stamp" ] || { echo 999999; return; }
  epoch=$(date -d "$stamp" +%s 2>/dev/null) || { echo 999999; return; }
  now=$(date +%s); echo $(( now > epoch ? now - epoch : 0 ))
}

check_quiet() {
  local age; age=$(last_request_age)
  echo "quiet: last /v1 line $age s ago (need more than $CALIB_QUIET_S)"
  [ "$age" -gt "$CALIB_QUIET_S" ]
}

harvest() {
  local arm="$1" out="$CALIB_DIR/$STAMP-$arm" f
  mkdir -p "$out"
  export LEGION_API_KEY="$KEY" LB_API_KEY="$KEY" AB_URL="http://127.0.0.1:$PORT"
  f=$(latest_log)
  { echo "arm=$arm"; echo "delta=$(arm_delta "$arm")"; echo "boot_log=$f"; } > "$out/head"
  "$LANE_SH" status "$LANE" > "$out/status" 2>&1

  python3 "$FW" run --n 4 --gen "$CALIB_GEN" --total "$CALIB_TOTAL" --warm 1 > "$out/fullwindow.out" 2>&1
  echo "fullwindow rc=$?" >> "$out/head"
  python3 "$AGG" "calib-$arm" "$CALIB_DEEP" "$CALIB_DEEP_GEN" > "$out/aggarm.out" 2>&1
  echo "aggarm rc=$?" >> "$out/head"

  [ -n "$f" ] && gzip -c "$f" > "$out/boot.log.gz" 2>/dev/null
  python3 - "$out/boot.log.gz" <<'PYEOF' > "$out/ledger" 2>&1
import re, sys, collections
import gzip
logpath = sys.argv[1]
rows=[]; forms=collections.Counter(); steps=[]
for ln in gzip.open(logpath, 'rt', errors='ignore'):
    if 'request done' in ln: rows.append(dict(re.findall(r'(\w+)=([0-9.]+)', ln)))
    elif 'decode window formation' in ln:
        d=dict(re.findall(r'(\w+)=(\d+)', ln))
        for k in ('veto_prefilling','veto_lend','veto_cache','veto_geometry','veto_shape','formed'):
            forms[k]+=int(d.get(k,0))
        forms['starved_seq_steps']+=int(d.get('starved_seq_steps',0))
    elif 'decode step timing' in ln: steps.append(dict(re.findall(r'(\w+)=([0-9.]+)', ln)))
g=lambda d,k: float(d[k]) if d.get(k) else 0.0
done=[r for r in rows if r.get('decode_tok_s')]
tg=sorted(g(r,'decode_tok_s') for r in done)
deep=sorted([r for r in done if g(r,'prompt_tokens')>90000], key=lambda r:-g(r,'prompt_tokens'))
print('requests=%d with_decode=%d deep=%d' % (len(rows), len(done), len(deep)))
if tg: print('tg p10/med/p90 = %.1f / %.1f / %.1f' % (tg[len(tg)//10], tg[len(tg)//2], tg[int(len(tg)*0.9)]))
print('deep tg ladder = %s' % [round(g(r,'decode_tok_s'),1) for r in deep][:8])
print('deep reuse pct = %s' % [round(100*g(r,'cached_tokens')/max(g(r,'prompt_tokens'),1),1) for r in deep][:8])
print('deep prefill_s = %s' % [round(g(r,'prefill_seconds'),1) for r in deep][:8])
q=sorted(g(r,'queue_ms') for r in done)
if q: print('queue_ms p50/p90 = %.0f / %.0f' % (q[len(q)//2], q[int(len(q)*0.9)]))
print('formation bill = %s' % dict(forms))
if steps:
    sm=sorted(g(r,'step_ms') for r in steps); rr=collections.Counter(int(g(r,'rows') or 1) for r in steps)
    bw=sorted(g(r,'decode_mem_gb_s') for r in steps if g(r,'decode_mem_gb_s'))
    print('step_ms p50/p90/max = %.1f / %.1f / %.1f' % (sm[len(sm)//2], sm[int(len(sm)*0.9)], sm[-1]))
    print('rows hist = %s' % rr.most_common(6))
    if bw: print('decode_mem_gb_s p50/p90 = %.0f / %.0f' % (bw[len(bw)//2], bw[int(len(bw)*0.9)]))
PYEOF
  echo "### $arm"; sed -n "1,12p" "$out/ledger"
  tail -4 "$out/fullwindow.out"; tail -3 "$out/aggarm.out"
}

run_arm() {
  local arm="$1" delta pid i ok
  delta=$(arm_delta "$arm") || { echo "unknown arm: $arm"; return 2; }
  echo "### arm $arm delta: ${delta:-<control>}"
  pid=$(cat "/data/work/legion/lane-$LANE.pid" 2>/dev/null)
  if [ -n "${pid:-}" ]; then kill "$pid" 2>/dev/null; sleep 6; kill -9 "$pid" 2>/dev/null; sleep 4; fi
  LEGION_EXTRA="$delta" "$LANE_SH" "$LANE" restart 2>&1 | tail -5
  ok=0
  for i in $(seq 1 120); do
    if curl -s -m 3 -H "x-api-key: $KEY" "http://127.0.0.1:$PORT/v1/models" | grep -q '"data"'; then ok=1; break; fi
    sleep 3
  done
  [ "$ok" = 1 ] || { echo "arm $arm: the engine did not come up"; return 1; }
  harvest "$arm"
}

case "${1:-all}" in
  check) check_quiet; exit $? ;;
  all) check_quiet || { echo "refusing: the lane took traffic within ${CALIB_QUIET_S}s"; exit 3; }
       for a in A0 A1 A2 A3; do run_arm "$a"; done ;;
  *) check_quiet || { echo "refusing: the lane took traffic within ${CALIB_QUIET_S}s"; exit 3; }
     for a in "$@"; do run_arm "$a"; done ;;
esac
echo "calib done: $CALIB_DIR/$STAMP-*"
