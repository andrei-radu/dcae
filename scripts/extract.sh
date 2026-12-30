#!/bin/bash
set -e
cd "$(dirname "$0")/.."

if [ $# -lt 1 ]; then
  echo "Usage: $0 <ave|vggsound|mscoco> [extra options]"
  exit 1
fi
DATASET=$1
shift

ENCODERS="clipclap siglip m2dclap imagebind"
if [ "${DATASET}" == "mscoco" ]; then
  ENCODERS="clipclap imagebind"
fi

for ENCODER in ${ENCODERS}; do
  python src/extract_features.py --dataset "${DATASET}" --encoder "${ENCODER}" "$@"
done
