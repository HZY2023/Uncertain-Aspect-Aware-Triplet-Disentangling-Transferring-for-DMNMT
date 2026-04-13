import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Merge per-sample ViT feature files into split-level NumPy arrays.")
    parser.add_argument("--annotations", type=Path, required=True, help="Path to the JSON annotation file.")
    parser.add_argument("--feature-dir", type=Path, required=True, help="Directory that stores per-sample .npy files.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory used to save train/valid/test arrays.")
    parser.add_argument("--id-key", default="id", help="Sample identifier field.")
    parser.add_argument("--split-key", default="split", help="Split field.")
    parser.add_argument("--split-map", nargs="*", default=["trn=train", "val=valid", "tst=test"], help="Mapping from raw split names to output file names.")
    return parser.parse_args()


def load_annotations(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_split_map(entries):
    mapping = {}
    for item in entries:
        source, target = item.split("=", 1)
        mapping[source] = target
    return mapping


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = load_annotations(args.annotations)
    split_map = build_split_map(args.split_map)
    grouped_ids = {output_name: [] for output_name in split_map.values()}

    for item in data:
        raw_split = item[args.split_key]
        if raw_split not in split_map:
            continue
        grouped_ids[split_map[raw_split]].append(item[args.id_key])

    for split_name, ids in grouped_ids.items():
        features = []
        for sample_id in tqdm(ids, desc=f"Loading {split_name}"):
            feature_path = args.feature_dir / f"{sample_id}.npy"
            features.append(np.load(feature_path))
        output_path = args.output_dir / f"{split_name}.npy"
        np.save(output_path, np.stack(features))
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
