#!/bin/bash
# q4arm - the Qwen4-35B-A3B-NVFP4 bench arm on the production 4-card shape.
# eval/q4arm.sh [start|stop]  (port 8097 so production traffic cannot reach it)
set -uo pipefail
cd /data/work/legion || exit 2
case ${1:-start} in
  start)
    bash eval/wprod.sh bench /data/work/legion/bin-q4.new 8097 \
      ENV:LEGION_MODEL_DIR=/data/models/LLM \
      ENV:LEGION_MODEL=Qwen4-35B-A3B-NVFP4 \
      "ENV:LEGION_STRIP=\"--spec-draft --expert-profile --mmproj\"" \
      ENV:LEGION_NVFP4_CACHE=1 \
      ENV:LEGION_NVFP4_STAGE=0 \
      --conv-disk /data/cache/conv-tier-q4
    ;;
  stop) ./legion-lane.sh 4 stop ;;
esac
