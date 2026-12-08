#!/bin/bash
# 等 oom-ps1 收工后自动接力: 草案并发带三臂(复活形) -> PP 两臂(冷, 单窗).
cd /data/work/legion || exit 2
F=f5/oom-ps1.txt
while ! grep -q "oom-ps1: done" "$F" 2>/dev/null; do sleep 20; done
echo "$(date +%H:%M:%S) ps1 finished; storm record:"; grep -E "^oom-ps1: .storm" "$F"
for a in ps1x1 ps1x2 ps1x3; do
  echo "$(date +%H:%M:%S) start $a"
  AGG_SEED=81234567 eval/oomladder.sh "$a" > "f5/oomladder-$a.out" 2>&1
  echo "$(date +%H:%M:%S) end $a"; grep -E "^oom-$a:" "f5/oom-$a.txt" | tail -6
done
for a in p2 p5; do
  echo "$(date +%H:%M:%S) start $a"
  eval/pparm.sh "$a" > "f5/pparm-$a.out" 2>&1
  echo "$(date +%H:%M:%S) end $a"; tail -4 "f5/pp-$a.txt"
done
echo "$(date +%H:%M:%S) CHAIN1-DONE"
