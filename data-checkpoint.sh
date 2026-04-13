#!/bin/bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
INPUT_DIR="${INPUT_DIR:-checkpoints/mmtimg}"
NUM_EPOCH_CHECKPOINTS="${NUM_EPOCH_CHECKPOINTS:-5}"
OUTPUT_PATH="${OUTPUT_PATH:-checkpoints/mmtimg/model.pt}"

"${PYTHON_BIN}" scripts/average_checkpoints.py \
  --inputs "${INPUT_DIR}" \
  --num-epoch-checkpoints "${NUM_EPOCH_CHECKPOINTS}" \
  --output "${OUTPUT_PATH}"
