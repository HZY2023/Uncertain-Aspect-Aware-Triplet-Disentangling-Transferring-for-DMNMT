#!/bin/bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
DATA_DIR="${DATA_DIR:-data-bin/en-de}"
ARCH="${ARCH:-transformer_iwslt_de_en}"
SRC_LANG="${SRC_LANG:-en}"
TGT_LANG="${TGT_LANG:-de}"
LR="${LR:-0.006}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
LOG_INTERVAL="${LOG_INTERVAL:-100}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.3}"
LABEL_SMOOTHING="${LABEL_SMOOTHING:-0.3}"
MAX_UPDATE="${MAX_UPDATE:-32000}"
WARMUP_UPDATES="${WARMUP_UPDATES:-2000}"
WARMUP_INIT_LR="${WARMUP_INIT_LR:-1e-07}"
UPDATE_FREQ="${UPDATE_FREQ:-4}"
KEEP_LAST_EPOCHS="${KEEP_LAST_EPOCHS:-20}"
DROPOUT="${DROPOUT:-0.3}"
TENSORBOARD_LOGDIR="${TENSORBOARD_LOGDIR:-results/tensorboard/en-de}"
SAVE_DIR="${SAVE_DIR:-checkpoints/mmtimg}"
PATIENCE="${PATIENCE:-15}"

"${PYTHON_BIN}" train.py \
  --data "${DATA_DIR}" \
  --arch "${ARCH}" \
  --share-decoder-input-output-embed \
  --clip-norm 0 \
  --optimizer adam \
  --reset-optimizer \
  --lr "${LR}" \
  --source-lang "${SRC_LANG}" \
  --target-lang "${TGT_LANG}" \
  --max-tokens "${MAX_TOKENS}" \
  --no-progress-bar \
  --log-interval "${LOG_INTERVAL}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --criterion label_smoothed_cross_entropy \
  --label-smoothing "${LABEL_SMOOTHING}" \
  --lr-scheduler inverse_sqrt \
  --max-update "${MAX_UPDATE}" \
  --warmup-updates "${WARMUP_UPDATES}" \
  --warmup-init-lr "${WARMUP_INIT_LR}" \
  --update-freq "${UPDATE_FREQ}" \
  --adam-betas '(0.9, 0.98)' \
  --keep-last-epochs "${KEEP_LAST_EPOCHS}" \
  --dropout "${DROPOUT}" \
  --tensorboard-logdir "${TENSORBOARD_LOGDIR}" \
  --log-format simple \
  --save-dir "${SAVE_DIR}" \
  --eval-bleu-detok space \
  --eval-bleu \
  --eval-bleu-remove-bpe \
  --patience "${PATIENCE}" \
  --fp16 \
  --ddp-backend no_c10d "$@"
