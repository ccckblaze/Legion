#!/bin/bash
for f in "$@"; do
  echo "=== $(basename $f)"
  for c in 512 1024 2048 4096 8192; do
    grep -a "chunk_tokens=\[$c\]" "$f" | grep -ao "step_ms=[0-9.]*" | cut -d= -f2 \
      | awk -v c=$c "n++ {s+=\$1; if(n==1||\$1<mn)mn=\$1; if(\$1>mx)mx=\$1} END {if(n) printf \"  chunk=%-5d n=%-4d mean=%7.0fms  ms/tok=%6.3f  min=%6.0f max=%7.0f\n\", c, n, s/n, (s/n)/c, mn, mx}"
  done
  for c in 512 2048 4096 8192; do
    grep -a "chunk_tokens=\[$c\]" "$f" | grep -ao "link_gb_s=[0-9.]*" | cut -d= -f2 \
      | awk -v c=$c "n++ {s+=\$1} END {if(n) printf \"  chunk=%-5d link_gb_s mean=%.1f (n=%d)\n\", c, s/n, n}"
  done
done
