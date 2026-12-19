#!/bin/bash
# 6cap.sh <n> [gen]: full-window run at n streams, with a 2 s sampler of per-card VRAM/util,
# engine metrics and the lane's own decode lines. Evidence for the capacity sweet spot.
cd /data/work/legion || exit 2
PORT=${PORT:-8090}; export LEGION_PORT=$PORT
N=${1:-1}; GEN=${2:-512}; OUT=f6
mkdir -p $OUT
TAG="fw$N-$(date +%H%M%S)"
echo "=== $TAG n=$N gen=$GEN $(date -Is)"
( for i in $(seq 1 3000); do
    printf "%s " "$(date +%s)"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' '
    KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"; curl -s -m 3 -H "Authorization: Bearer $KEY" http://127.0.0.1:${PORT:-8090}/metrics 2>/dev/null | grep -aE "^legion_(engine_running|engine_waiting|engine_waiting_oldest_ms|engine_window_resident_tokens|engine_window_budget_tokens|engine_model_gb_per_second|engine_model_link_gb_per_second|engine_roofline_ratio|engine_wall_ms|engine_wall_rounds|engine_wall_max_rows|requests_in_flight|inter_token_latency_seconds_(sum|count))" | awk '{sub(/\{.*\} /," "); printf "%s=%s ", $1, $2}'
    echo
    sleep 2
  done ) > $OUT/$TAG.samples &
SP=$!
AB_URL="http://127.0.0.1:${PORT:-8090}" LB_URL="http://127.0.0.1:${PORT:-8090}" \
  timeout 3000 python3.11 -u eval/fullwindow.py run --n $N --gen $GEN --total 262144 > $OUT/$TAG.fw 2>&1
RC=$?; kill $SP 2>/dev/null; wait $SP 2>/dev/null
echo "FW-RC $RC"; tail -18 $OUT/$TAG.fw | cut -c1-190
echo "SAMPLES $OUT/$TAG.samples lines=$(wc -l < $OUT/$TAG.samples)"
awk '{for(i=2;i<=7;i++) if($i+0>m[i]) m[i]=$i+0} END{printf "peak_mib per card:"; for(i=2;i<=7;i++) printf " %d", m[i]; print ""}' $OUT/$TAG.samples
python3.11 - "$OUT/$TAG.fw" <<'PY'
import re,sys
t=open(sys.argv[1],errors="ignore").read()
for k in ("agg","tg_med","wall","cold_pp","held","PASS","FAIL"):
    for m in re.finditer(r"^\s*.*\b%s\b.*$" % k, t, re.M):
        print("  ", m.group(0).strip()[:180])
PY
echo "6CAP-DONE $(date -Is)"
