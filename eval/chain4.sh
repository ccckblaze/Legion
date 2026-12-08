#!/bin/bash
# chain2 收工后的 PP 字节账单变量臂 (每臂 ~10 min, 单窗冷灌即量尺), 然后才是 45 min 的 D 臂。
cd /data/work/legion || exit 2
while ! grep -q "CHAIN2-DONE" f5/chain2.out 2>/dev/null; do sleep 30; done
for a in p3 p1 pA pB; do
  echo "$(date +%H:%M:%S) start $a"
  eval/pparm.sh "$a" > "f5/pparm-$a.out" 2>&1
  echo "$(date +%H:%M:%S) end $a"; tail -3 "f5/pp-$a.txt" 2>/dev/null
done
echo "$(date +%H:%M:%S) start D arm (cold storm + formation bill)"
eval/darm.sh d1 4 262144
echo "$(date +%H:%M:%S) CHAIN4-DONE"
