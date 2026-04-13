#!/bin/bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
SRC_LANG="${SRC_LANG:-en}"
TGT_LANG="${TGT_LANG:-de}"
TRAIN_PREFIX="${TRAIN_PREFIX:-data-raw/train.bpe}"
VALID_PREFIX="${VALID_PREFIX:-data-raw/valid.bpe}"
TEST_PREFIX="${TEST_PREFIX:-data-raw/test_2016_flickr.bpe}"
DESTDIR="${DESTDIR:-data-bin/${SRC_LANG}-${TGT_LANG}/test2016}"
NWORDS_SRC="${NWORDS_SRC:-17200}"
NWORDS_TGT="${NWORDS_TGT:-9800}"
WORKERS="${WORKERS:-12}"

"${PYTHON_BIN}" preprocess.py \
  --source-lang "${SRC_LANG}" \
  --target-lang "${TGT_LANG}" \
  --trainpref "${TRAIN_PREFIX}" \
  --validpref "${VALID_PREFIX}" \
  --testpref "${TEST_PREFIX}" \
  --nwordssrc "${NWORDS_SRC}" \
  --nwordstgt "${NWORDS_TGT}" \
  --workers "${WORKERS}" \
  --destdir "${DESTDIR}"
