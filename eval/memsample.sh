#!/bin/bash
# Distribution sampler for full-window arms: one CSV row per interval with per-card VRAM,
# host MemAvailable, engine RSS, and the engine's own last-known cache/step metrics from its log.
# Never prints model text. Usage: memsample.sh LABEL PORT [DURATION_S] [INTERVAL_S]
# Stops after DURATION_S or when f5/memsample-LABEL.stop appears. Run detached (setsid) from the
# night batch; safe to leave running - it is read-only.
set -u
label=${1:?label}; port=${2:?port}; dur=${3:-0}; int=${4:-15}
cd /data/work/legion || exit 2
out="f5/mem-$label.csv"; touch "$out"
[ -s "$out" ] || echo "ts,mem_avail_mib,engine_rss_mib,gpu_mib,gpu_util,hit_rate,step_ms,stage_mib_note" >> "$out"
log=$(ls -t logs/legion-4-*.log 2>/dev/null | head -1); log=${log:-/dev/null}
t0=$(date +%s)
while :; do
  ts=$(date +%s)
  [ "$dur" -gt 0 ] && [ $((ts - t0)) -gt "$dur" ] && break
  [ -e "f5/memsample-$label.stop" ] && break
  avail=$(awk '/MemAvailable/{printf "%d", $2/1024}' /proc/meminfo)
  pid=$(ss -ltnp 2>/dev/null | awk -v p=":$port" '$4 ~ p {print $0}' | grep -oE 'pid=[0-9]+' | head -1 | cut -d= -f2)
  rss=NA
  [ -n "${pid:-}" ] && rss=$(awk '/VmRSS/{printf "%d", $2/1024}' /proc/$pid/status 2>/dev/null || echo NA)
  gm=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
      | awk -F, '{gsub(/ /,"");printf "%s:%s:%s;", $1,$2,$3}' | sed 's/;$//')
  hu=$(tail -400 "$log" 2>/dev/null | grep -aoE 'hit_rate[=: ]+0\.[0-9]+' | tail -1 | grep -oE '0\.[0-9]+')
  sm=$(tail -400 "$log" 2>/dev/null | grep -aoE 'step_ms[=: ]+[0-9]+' | tail -1 | grep -oE '[0-9]+$')
  st=$(tail -400 "$log" 2>/dev/null | grep -oE 'stage_mib=\[[0-9, ]+\]' | tail -1 | sed 's/.*\[//;s/\]//' | tr ',' '\n' | tr -d ' ' | sort -n | tail -1)
  echo "$ts,$avail,${rss:-NA},${gm:-NA},${hu:-NA},${sm:-NA},${st:-NA}" >> "$out"
  sleep "$int"
done
