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
for i in 0 1 2 3 4 5 6 7; do EV="$EV -e nest_mba${i}_imc/PM_MBA${i}_READ_BYTES/ -e nest_mba${i}_imc/PM_MBA${i}_WRITE_BYTES/"; done
for i in 0 1 2 3 4 5; do EV="$EV -e nest_nvlink${i}_imc/PM_NTL0_TX_DATA_FLIT/ -e nest_nvlink${i}_imc/PM_NTL0_RX_DATA_FLIT/ -e nest_nvlink${i}_imc/PM_NTL0_CLK_CYC/"; done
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
