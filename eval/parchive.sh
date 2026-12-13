#!/bin/bash
# parchive.sh <tag> [lane.env] - freeze one engine boot so a later rate change can be attributed.
#
# Every production switch writes five files under /data/work/legion/bootlog: the argv the lane
# actually emitted, the environment the running process was started with (`.bootenv`), a copy of the
# lane.env file handed to this script, a bootfacts key=value summary (binary sha, profile sha, tier,
# the geometry self-descriptions, the boot's window), and the raw log (gzip). Without this a slower
# day cannot be told apart from a changed configuration.
#
# 2026-12-10, two fixes after the 16:44 production boot came back labelled 17:11:59:
#   - the name is anchored on the boot's own log (legion-4-20261210-164428-<tag>-<stamp>) instead of
#     the moment of the call, and the log is taken from the pid's own descriptors first, because
#     `ls -t | head -1` finds the wrong file whenever a bench boot on the same card count started
#     in between.
#   - the env that produced a boot is the boot's `/proc/<pid>/environ`, not the lane.env the lane is
#     about to start with. On a `restart` those are two different configs (measured: the 16:44 boot,
#     started from lane.env with LEGION_DECODE_WALL_SHARE=90, was snapshotted with wb_rc_rcb.env,
#     which says share=0). Both are kept, and bootfacts names them apart.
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
# The log this process writes, from its own descriptors; only fall back to "newest file matching the
# card count" when the engine is not holding a .log open (a bench boot may have opened a newer one).
LOG=$(ls -l "/proc/$PID/fd" 2>/dev/null | awk '{print $NF}' | grep -E '\.log$' | head -1)
if [ -z "$LOG" ]; then
    LOGARG=$(tr '\0' '\n' < "/proc/$PID/cmdline" | awk '/^--log-file$/{getline; print; exit}')
    [ -n "$LOGARG" ] && LOG=$LOGARG
fi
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
BOOTID=$(basename "${LOG:-unknownlog}" .log)
NAME="$BL/${BOOTID}-${TAG}-${STAMP}"
tr '\0' '\n' < "/proc/$PID/cmdline" > "$NAME.argv"
tr '\0' '\n' < "/proc/$PID/environ" 2>/dev/null | grep -E '^(LEGION|PANEL|STRATA|RUST_LOG|CUDA|OMP|LD_)' > "$NAME.bootenv"
chmod 600 "$NAME.bootenv"
cp "$LANE" "$NAME.lane.env"
PORT=$(awk '/^--port$/{getline; print; exit}' "$NAME.argv")
GPUS=$(sed -n '/^--gpus$/{n;p}' "$NAME.argv")
MICRO=$(sed -n '/^--long-pipeline-micro$/{n;p}' "$NAME.argv")
TIER=$(sed -n '/^--conv-disk$/{n;p}' "$NAME.argv")
PROF=$(sed -n '/^--expert-profile$/{n;p}' "$NAME.argv")
{
  echo "tag=$TAG stamp=$STAMP pid=$PID port=$PORT boot=$BOOTID"
  echo "exe=$EXE sha=$(sha256sum "$EXE" 2>/dev/null | cut -c1-16)"
  echo "bootenv_sha=$(sha256sum "$NAME.bootenv" 2>/dev/null | cut -c1-16) (the config this boot ran under)"
  echo "lane=$(basename "$LANE") sha=$(sha256sum "$LANE" | cut -c1-16) (the file handed to this call, usually the next boot's)"
  echo "gpus=$GPUS micro=$MICRO tier=$TIER"
  echo "profile=$PROF sha=$(sha256sum "$PROF" 2>/dev/null | cut -c1-16)"
  echo "log=$LOG"
  echo "pid_lstart=$(ps -o lstart= -p "$PID" | xargs)"
  head -1 "$LOG" 2>/dev/null | cut -c1-32 | sed 's/^/window_start=/'
  tail -1 "$LOG" 2>/dev/null | cut -c1-32 | sed 's/^/window_end=/'
  grep -aE "listening on|memory plan part=\"host\"|saved prefix-cache states|KV pool sizing device=CUDA0|expert cache: long prompts" "$LOG" | tail -9
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo
} > "$NAME.bootfacts"
cp "$LOG" "$NAME.log" && gzip -f "$NAME.log"
echo "PARCHIVE-OK $NAME.bootfacts"
