#!/bin/bash
# parchive.sh <tag> [lane.env] - freeze one engine boot so a later rate change can be attributed.
#
# Every production switch writes four files under /data/work/legion/bootlog: the argv the lane
# actually emitted, the lane.env copy that produced it, a bootfacts key=value summary (binary sha,
# profile sha, tier, the geometry self-descriptions), and the raw log (gzip, text - grep it, no zcat
# needed even though the name ends in .gz on older entries).  Without this a slower day cannot be
# told apart from a changed configuration.
set -u
TAG=${1:?usage: parchive.sh <tag> [lane.env] [port]}
LANE=${2:-/data/work/legion/lane.env}
WANT_PORT=${3:-}
BL=/data/work/legion/bootlog
mkdir -p "$BL"
PID=${PARCHIVE_PID:-}
if [ -n "$PID" ] && ! kill -0 "$PID" 2>/dev/null; then PID=""; fi
for cand in $(pgrep -f "bin-[a-z0-9.-]* serve"); do
    [ -z "$PID" ] || break
    [ -r "/proc/$cand/cmdline" ] || continue
    if [ -n "$WANT_PORT" ]; then
        tr '\0' '\n' < "/proc/$cand/cmdline" | grep -qx -- "$WANT_PORT" && { PID=$cand; break; }
    else
        PID=$cand; break
    fi
done
[ -n "$PID" ] || { echo "PARCHIVE-FAIL no engine running${WANT_PORT:+ on port $WANT_PORT}"; exit 1; }
EXE=$(readlink -f "/proc/$PID/exe")
LOG=$(tr '\0' '\n' < "/proc/$PID/cmdline" | sed -n 's/^--log-file$//p')
if [ -z "$LOG" ]; then
    GPUARG=$(tr '\0' '\n' < "/proc/$PID/cmdline" | awk '/^--gpus$/{getline; print}')
    case "$GPUARG" in
      *,*) NC=$(echo "$GPUARG" | awk -F, '{print NF}') ;;
      *)   NC=${GPUARG:-?} ;;
    esac
    LOG=$(ls -t /data/work/legion/logs/legion-${NC}-*.log 2>/dev/null | head -1)
    [ -n "$LOG" ] || LOG=$(ls -t /data/work/legion/logs/legion-*.log 2>/dev/null | head -1)
fi
STAMP=$(date +%Y%m%d-%H%M%S)
NAME="$BL/legion-${STAMP}-${TAG}"
tr '\0' '\n' < "/proc/$PID/cmdline" > "$NAME.argv"
cp "$LANE" "$NAME.lane.env"
PORT=$(awk '/^--port$/{getline; print; exit}' "$NAME.argv")
GPUS=$(sed -n '/^--gpus$/{n;p}' "$NAME.argv")
MICRO=$(sed -n '/^--long-pipeline-micro$/{n;p}' "$NAME.argv")
TIER=$(sed -n '/^--conv-disk$/{n;p}' "$NAME.argv")
PROF=$(sed -n '/^--expert-profile$/{n;p}' "$NAME.argv")
{
  echo "tag=$TAG stamp=$STAMP pid=$PID port=$PORT"
  echo "exe=$EXE sha=$(sha256sum "$EXE" 2>/dev/null | cut -c1-16)"
  echo "lane=$(basename "$LANE") sha=$(sha256sum "$LANE" | cut -c1-16)"
  echo "gpus=$GPUS micro=$MICRO tier=$TIER"
  echo "profile=$PROF sha=$(sha256sum "$PROF" 2>/dev/null | cut -c1-16)"
  echo "log=$LOG"
  echo "pid_lstart=$(ps -o lstart= -p "$PID" | xargs)"
  head -1 "$LOG" 2>/dev/null | cut -c1-32 | sed 's/^/window_start=/'
  tail -1 "$LOG" 2>/dev/null | cut -c1-32 | sed 's/^/window_end=/'
  grep -aE "start: gpus=|^start: pid" "$(dirname "$LOG")/../$(basename "$BL")/none" 2>/dev/null
  grep -aE "listening on|memory plan part=\"host\"|saved prefix-cache states|KV pool sizing device=CUDA0|expert cache: long prompts" "$LOG" | tail -9
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo
} > "$NAME.bootfacts"
cp "$LOG" "$NAME.log" && gzip -f "$NAME.log"
echo "PARCHIVE-OK $NAME.bootfacts"
