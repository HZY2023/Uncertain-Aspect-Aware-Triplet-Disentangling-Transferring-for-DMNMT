
This repository contains a research codebase built on top of `fairseq` for multimodal machine translation experiments.

## Repository Scope

- `fairseq/`, `fairseq_cli/`, `examples/`, `tests/`: upstream and modified `fairseq` code used by the project.
- `datasets/`: dataset resources used in the experiments, including `Fashion-mmt`, `emmt`, `multi-30k`, `wit`, and `flicker`.
- `tools/`: reusable research utilities for feature extraction and metric computation.
- `data-process.sh`, `data-train.sh`, `data-checkpoint.sh`, `data-generate.sh`: shell entry points with relative-path defaults.


## Recommended Directory Layout

The project now assumes paths relative to the repository root.

```text
github-ready/
+-- data-raw/
+-- data-bin/
+-- checkpoints/
+-- results/
+-- annotations/
+-- features/
+-- tools/
+-- fairseq/
\-- ...
```

You do not need all directories in advance, but the shell scripts default to this layout.

The `datasets/` directory contains the datasets used in this project, including Fashion-MMT, EMMT, Multi30K, WIT, and Flickr/Flicker-related resources. This is only referenced here at a high level so the README remains suitable for public release.

## Environment

### Intended Runtime

- OS: Linux remote server is recommended for training
- Python: `3.8` or `3.9` recommended
- CUDA: depends on the installed PyTorch build
- Package manager: `pip`


### Project Dependencies

Dependencies come from two sources:

1. Core package requirements declared in `setup.py`
2. Extra utilities used by feature extraction and evaluation tools

Core dependencies declared by the project:

- `cffi`
- `cython`
- `numpy`
- `regex`
- `sacrebleu`
- `torch`
- `tqdm`

Additional utility dependencies used by helper scripts:

- `Pillow`
- `transformers`
- `clip` from OpenAI CLIP
- `scipy`
- `nltk`
- `tensorflow`
- `bleurt`

Install the base environment with:

```bash
python -m pip install -r requirements.txt
```

If you need BLEURT evaluation, install BLEURT separately and download a checkpoint such as `BLEURT-20`, then pass its path with `--checkpoint`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

For Linux servers with CUDA, install the PyTorch build that matches your CUDA version before or during the dependency installation.

## Data Preparation

The original project README referenced Multi30K-style preprocessing. The current shell wrapper keeps that flow but uses repository-relative paths.

Example expected input layout:

```text
data-raw/
+-- train.bpe.en
+-- train.bpe.de
+-- valid.bpe.en
+-- valid.bpe.de
+-- test_2016_flickr.bpe.en
\-- test_2016_flickr.bpe.de
```

Run preprocessing:

```bash
bash data-process.sh
```

Default output:

```text
data-bin/en-de/test2016/
```

You can override defaults with environment variables:

```bash
SRC_LANG=en TGT_LANG=de DESTDIR=data-bin/en-de/test2016 bash data-process.sh
```

## Training

Start training with:

```bash
bash data-train.sh
```

Key default locations:

- dataset: `data-bin/en-de`
- checkpoints: `checkpoints/mmtimg`
- tensorboard logs: `results/tensorboard/en-de`

Override any path or training parameter through environment variables:

```bash
DATA_DIR=data-bin/en-de \
SAVE_DIR=checkpoints/mmtimg \
TENSORBOARD_LOGDIR=results/tensorboard/en-de \
SRC_LANG=en \
TGT_LANG=de \
bash data-train.sh
```

## Checkpoint Averaging

```bash
bash data-checkpoint.sh
```

Default behavior:

- reads checkpoints from `checkpoints/mmtimg`
- averages the latest `5` epoch checkpoints
- writes `checkpoints/mmtimg/model.pt`

## Generation

```bash
bash data-generate.sh
```

Default behavior:

- reads dataset from `data-bin/en-de`
- loads model from `checkpoints/mmtimg/model.pt`
- writes generation output under `results/generate`

You can override defaults:

```bash
MODEL_PATH=checkpoints/mmtimg/model.pt \
RESULTS_PATH=results/generate \
BEAM=5 \
bash data-generate.sh
```

## Utility Scripts

The top-level helper scripts are preserved for compatibility, but they now delegate to reusable tools in `tools/`.

- `clip-vision-transformer.py`: extract CLIP-selected ViT features from image folders
- `vision-transformer-concatnation.py`: merge per-sample `.npy` features into split-level arrays
- `blurt.py` and `bluert-1.py`: BLEURT scoring helper
- `meteor-nltk.py`: METEOR scoring helper
- `new_bleu_test.py`: SacreBLEU scoring helper
- `significance test.py`: two-sample t-test helper
- `multi30k-vit.py`: inspect saved NumPy feature arrays

Examples:

```bash
python tools/score_bleurt.py --checkpoint /path/to/BLEURT-20 --references refs.txt --candidates hyps.txt
python tools/score_meteor.py --references refs.txt --candidates hyps.txt
python tools/score_bleu.py --references refs.txt --candidates hyps.txt
python tools/significance_test.py --group-a 18.8 19.0 18.6 --group-b 19.47 19.81 19.14
```

## Packaging

Install the repository as an editable package:

```bash
python -m pip install -e .
```

That exposes the `fairseq-*` console entry points defined in `setup.py`.
