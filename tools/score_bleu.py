import argparse
from pathlib import Path

import sacrebleu


def parse_args():
    parser = argparse.ArgumentParser(description="Compute corpus BLEU score from two text files.")
    parser.add_argument("--references", type=Path, required=True, help="Reference text file.")
    parser.add_argument("--candidates", type=Path, required=True, help="Candidate text file.")
    return parser.parse_args()


def read_lines(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle]


def main():
    args = parse_args()
    references = read_lines(args.references)
    candidates = read_lines(args.candidates)

    if len(references) != len(candidates):
        raise ValueError("Reference and candidate files must contain the same number of lines.")

    score = sacrebleu.corpus_bleu(candidates, [references])
    print(f"Sentence count: {len(candidates)}")
    print(f"BLEU score: {score.score:.4f}")


if __name__ == "__main__":
    main()
