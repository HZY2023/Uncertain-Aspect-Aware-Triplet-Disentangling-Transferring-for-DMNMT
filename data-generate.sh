#!/bin/bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
DATA_DIR="${DATA_DIR:-data-bin/en-de}"
MODEL_PATH="${MODEL_PATH:-checkpoints/mmtimg/model.pt}"
SRC_LANG="${SRC_LANG:-en}"
TGT_LANG="${TGT_LANG:-de}"
BEAM="${BEAM:-5}"
NUM_WORKERS="${NUM_WORKERS:-12}"
BATCH_SIZE="${BATCH_SIZE:-128}"
VISUAL_MODE="${VISUAL_MODE:-text-only}"
RESULTS_PATH="${RESULTS_PATH:-results/generate/${VISUAL_MODE}}"
if [[ -n "${FEATURE_DIR:-}" ]]; then
  set -- --feature-dir "$FEATURE_DIR" "$@"
fi

"${PYTHON_BIN}" generate.py \
  --data "${DATA_DIR}" \
  --test-visual-mode "$VISUAL_MODE" \
  "$@" \
  --path "${MODEL_PATH}" \
  --source-lang "${SRC_LANG}" \
  --target-lang "${TGT_LANG}" \
  --beam "${BEAM}" \
  --num-workers "${NUM_WORKERS}" \
  --batch-size "${BATCH_SIZE}" \
  --results-path "${RESULTS_PATH}" \
  --remove-bpe \
  --fp16
