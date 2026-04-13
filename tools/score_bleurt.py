import argparse
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Compute BLEURT scores from two text files.")
    parser.add_argument("--checkpoint", required=True, help="Path to the BLEURT checkpoint.")
    parser.add_argument("--references", type=Path, required=True, help="Reference text file.")
    parser.add_argument("--candidates", type=Path, required=True, help="Candidate text file.")
    parser.add_argument("--absolute", action="store_true", help="Report the mean absolute score instead of the raw mean.")
    return parser.parse_args()


def read_lines(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle]


def main():
    from bleurt import score as bleurt_score

    args = parse_args()
    references = read_lines(args.references)
    candidates = read_lines(args.candidates)

    if len(references) != len(candidates):
        raise ValueError("Reference and candidate files must contain the same number of lines.")

    scorer = bleurt_score.BleurtScorer(args.checkpoint)
    scores = np.asarray(scorer.score(references=references, candidates=candidates))
    value = np.mean(np.abs(scores)) if args.absolute else np.mean(scores)

    print(f"Sentence count: {len(scores)}")
    print(f"Mean BLEURT score: {value:.6f}")


if __name__ == "__main__":
    main()
