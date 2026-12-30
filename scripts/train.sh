#!/bin/bash
set -e
cd "$(dirname "$0")/.."

if [ $# -lt 2 ]; then
  echo "Usage: $0 <ave|vggsound|mscoco> <a2v|v2a> [extra options]"
  exit 1
fi
DATASET=$1
TASK=$2
shift 2

python src/mmalign.py \
  --dataset "${DATASET}" \
  --task "${TASK}" \
  --epochs 250 \
  --batch-size 64 \
  --workers 8 \
  --cil-loss-weight 100.0 \
  --rel-loss-weight 1.0 \
  --distil-loss-weight 0.1 \
  "$@"
