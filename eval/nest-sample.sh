#!/bin/bash
# POWER9 nest counters beside a measurement (AC922 #459.36): DRAM-side reads/writes per MBA and
# per-GPU NVLink/C2C flits, one line per second.  Read-only counters; the cost is a perf process.
#
#   nest-sample.sh start /data/work/legion/IL-k8.nest   # then .stop; a CSV per second follows
#
# The MBA unit scale is NOT calibrated yet (anatomy 26.3): the columns are raw counts per interval
# and `bwprobe` runs are what turns them into GB/s. Until then read them as SHAPE, not as a roof.
set -u
CMD=${CMD:-perf stat -a -I 1000}
EV=""
# Every event has to exist on THIS kernel's nest PMUs or perf aborts the whole run (measured: the
# nvlink imcs expose named events only on instance 0, so asking for all six killed the sample and
# left every arm's .nest empty).  Ask the sysfs, then build the list from what is really there.
have() { [ -e "/sys/bus/event_source/devices/$1/events/$2" ]; }
for i in 0 1 2 3 4 5 6 7; do
  for k in READ WRITE; do
    have "nest_mba${i}_imc" "PM_MBA${i}_${k}_BYTES" && EV="$EV -e nest_mba${i}_imc/PM_MBA${i}_${k}_BYTES/"
  done
done
for i in 0 1 2 3 4 5; do
  for k in TX RX; do
    have "nest_nvlink${i}_imc" "PM_NTL0_${k}_DATA_FLIT" && EV="$EV -e nest_nvlink${i}_imc/PM_NTL0_${k}_DATA_FLIT/"
  done
  have "nest_nvlink${i}_imc" "PM_NTL0_CLK_CYC" && EV="$EV -e nest_nvlink${i}_imc/PM_NTL0_CLK_CYC/"
done
[ -n "$EV" ] || { echo "nest-sample: no nest events available on this kernel" >&2; exit 1; }
PIDF=${PIDF:-/data/work/legion/nest-sample.pid}
case ${1:-status} in
  start)
    [ -f "$PIDF" ] && kill "$(cat $PIDF)" 2>/dev/null
    : > "${2:-/data/work/legion/nest-sample.txt}"
    setsid nohup bash -c "$CMD $EV > ${2:-/data/work/legion/nest-sample.txt} 2>&1" >/dev/null 2>&1 &
    echo $! > "$PIDF"; echo "nest start pid=$! out=${2:-/data/work/legion/nest-sample.txt}" ;;
  stop)
    [ -f "$PIDF" ] && { pkill -P "$(cat $PIDF)" 2>/dev/null; kill "$(cat $PIDF)" 2>/dev/null; rm -f "$PIDF"; }
    pgrep -f "perf stat -a -I 1000" 2>/dev/null | xargs -r kill 2>/dev/null
    echo "nest stopped" ;;
  *) pgrep -af "perf stat -a" | head -3 ;;
esac
