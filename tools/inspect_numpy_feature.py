import argparse
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect the shape and dtype of a NumPy feature file.")
    parser.add_argument("path", type=Path, help="Path to the .npy file.")
    return parser.parse_args()


def main():
    args = parse_args()
    array = np.load(args.path)
    print(f"Path: {args.path}")
    print(f"Shape: {array.shape}")
    print(f"Dtype: {array.dtype}")


if __name__ == "__main__":
    main()
