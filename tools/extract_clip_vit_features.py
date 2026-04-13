import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import clip
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import ViTFeatureExtractor, ViTModel


def parse_args():
    parser = argparse.ArgumentParser(
        description="Select the best image in each folder with CLIP and export ViT features."
    )
    parser.add_argument("--annotations", type=Path, required=True, help="Path to the JSON annotation file.")
    parser.add_argument("--image-root", type=Path, required=True, help="Directory that contains one subdirectory per sample.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory used to save one .npy feature file per sample.")
    parser.add_argument("--text-key", default="en", help="Annotation field used as the CLIP text prompt.")
    parser.add_argument("--workers", type=int, default=8, help="Number of worker threads used to process sample folders.")
    parser.add_argument("--clip-model", default="ViT-B/32", help="CLIP model name.")
    parser.add_argument("--vit-model", default="google/vit-base-patch16-224-in21k", help="Hugging Face ViT model name.")
    return parser.parse_args()


def load_annotations(path: Path, text_key: str):
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return [item[text_key] for item in data]


def extract_vit_features(image_path: Path, feature_extractor, vit_model, device: str):
    image = Image.open(image_path).convert("RGB")
    inputs = feature_extractor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = vit_model(**inputs)
    return outputs.last_hidden_state.squeeze(0).cpu().numpy()


def process_folder(folder_name, image_root, output_dir, prompts, clip_model, clip_preprocess, feature_extractor, vit_model, device):
    folder_path = image_root / folder_name
    sample_index = int(folder_name)

    images = []
    image_paths = []
    for image_path in sorted(folder_path.iterdir()):
        if not image_path.is_file():
            continue
        try:
            image = Image.open(image_path).convert("RGB")
            images.append(clip_preprocess(image))
            image_paths.append(image_path)
        except Exception as exc:
            print(f"Skipping {image_path}: {exc}")

    if not images:
        print(f"No readable image files found in {folder_path}")
        return

    image_tensor = torch.stack(images).to(device)
    text_tensor = clip.tokenize(prompts[sample_index]).to(device)

    with torch.no_grad():
        text_features = clip_model.encode_text(text_tensor)
        image_features = clip_model.encode_image(image_tensor)
        similarities = (text_features @ image_features.T).squeeze(0)
        best_index = torch.argmax(similarities).item()

    best_image = image_paths[best_index]
    features = extract_vit_features(best_image, feature_extractor, vit_model, device)
    np.save(output_dir / f"{folder_name}.npy", features.astype(np.float16))


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    prompts = load_annotations(args.annotations, args.text_key)
    clip_model, clip_preprocess = clip.load(args.clip_model, device=device)
    vit_model = ViTModel.from_pretrained(args.vit_model).to(device)
    feature_extractor = ViTFeatureExtractor.from_pretrained(args.vit_model)

    folders = sorted([path.name for path in args.image_root.iterdir() if path.is_dir()], key=int)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                process_folder,
                folder_name,
                args.image_root,
                args.output_dir,
                prompts,
                clip_model,
                clip_preprocess,
                feature_extractor,
                vit_model,
                device,
            )
            for folder_name in folders
        ]
        for future in tqdm(futures, total=len(futures), desc="Extracting features"):
            future.result()


if __name__ == "__main__":
    main()
