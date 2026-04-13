import argparse
from pathlib import Path

import nltk
from nltk.translate import meteor_score


def parse_args():
    parser = argparse.ArgumentParser(description="Compute mean METEOR score from two text files.")
    parser.add_argument("--references", type=Path, required=True, help="Reference text file.")
    parser.add_argument("--candidates", type=Path, required=True, help="Candidate text file.")
    parser.add_argument("--download-nltk-data", action="store_true", help="Download required NLTK resources before scoring.")
    return parser.parse_args()


def read_lines(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle]


def main():
    args = parse_args()

    if args.download_nltk_data:
        nltk.download("wordnet")
        nltk.download("omw-1.4")
        nltk.download("punkt")

    references = read_lines(args.references)
    candidates = read_lines(args.candidates)
    if len(references) != len(candidates):
        raise ValueError("Reference and candidate files must contain the same number of lines.")

    scores = []
    for reference, candidate in zip(references, candidates):
        scores.append(meteor_score.single_meteor_score(reference, candidate))

    print(f"Sentence count: {len(scores)}")
    print(f"Mean METEOR score: {sum(scores) / len(scores):.6f}")


if __name__ == "__main__":
    main()
