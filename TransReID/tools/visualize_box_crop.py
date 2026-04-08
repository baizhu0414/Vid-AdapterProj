#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
可视化box裁剪效果

对比原图、裁剪后、padding后的效果
"""

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from datasets.box_utils import crop_box_from_image, pad_to_square, process_image_with_box


def parse_args():
    parser = argparse.ArgumentParser("Visualize box crop effect")
    parser.add_argument("--input_json", type=str,
                        default="/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/processed_output/anns_nested.json")
    parser.add_argument("--image_root", type=str,
                        default="/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images")
    parser.add_argument("--output_dir", type=str,
                        default="/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/box_crop_visualization")
    parser.add_argument("--num_samples", type=int, default=20)
    parser.add_argument("--expand_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def draw_box_on_image(img, box_norm, color='red', width=3):
    """在图片上绘制box"""
    img_draw = img.copy()
    draw = ImageDraw.Draw(img_draw)

    w, h = img.size
    x1 = int(box_norm[0] * w)
    y1 = int(box_norm[1] * h)
    x2 = int(box_norm[2] * w)
    y2 = int(box_norm[3] * h)

    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    return img_draw


def visualize_single_sample(img_path, box, expand_ratio, output_path):
    """
    可视化单个样本的处理流程

    显示4张图：
    1. 原图 + box
    2. 裁剪后（扩展10%）
    3. Padding成方形
    4. Resize到256x256
    """
    # 加载图片
    img = Image.open(img_path).convert('RGB')

    # 1. 原图 + box
    img_with_box = draw_box_on_image(img, box, color='red', width=3)

    # 2. 裁剪后
    img_crop = crop_box_from_image(img, box, expand_ratio=expand_ratio)

    # 3. Padding成方形
    img_square = pad_to_square(img_crop, fill_value=0)

    # 4. Resize到256x256
    img_resized = img_square.resize((256, 256), Image.Resampling.BILINEAR)

    # 可视化
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    axes[0, 0].imshow(img_with_box)
    axes[0, 0].set_title(f"1. Original + Box\nSize: {img.size}", fontsize=10)
    axes[0, 0].axis('off')

    axes[0, 1].imshow(img_crop)
    axes[0, 1].set_title(f"2. Cropped (expand {expand_ratio*100:.0f}%)\nSize: {img_crop.size}", fontsize=10)
    axes[0, 1].axis('off')

    axes[1, 0].imshow(img_square)
    axes[1, 0].set_title(f"3. Padded to Square\nSize: {img_square.size}", fontsize=10)
    axes[1, 0].axis('off')

    axes[1, 1].imshow(img_resized)
    axes[1, 1].set_title(f"4. Resized to 256x256\nSize: {img_resized.size}", fontsize=10)
    axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    args = parse_args()
    random.seed(args.seed)

    input_json = Path(args.input_json)
    image_root = Path(args.image_root)
    output_dir = Path(args.output_dir)

    if not input_json.exists():
        raise FileNotFoundError(f"Input JSON not found: {input_json}")
    if not image_root.exists():
        raise FileNotFoundError(f"Image root not found: {image_root}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading JSON: {input_json}")
    with open(input_json, 'r', encoding='utf-8') as f:
        nested_data = json.load(f)

    print(f"[INFO] Loaded {len(nested_data)} folders")

    subfolders = sorted([f for f in image_root.iterdir() if f.is_dir()])

    # 收集所有有效样本
    valid_samples = []
    for folder_idx, group in enumerate(nested_data):
        if folder_idx >= len(subfolders):
            continue

        folder = subfolders[folder_idx]

        for item in group:
            if not isinstance(item, dict):
                continue

            image_path = item.get("image_path", "")
            box = item.get("box", None)

            if not image_path or box is None:
                continue

            if not isinstance(box, list) or len(box) != 4:
                continue

            img_path = folder / Path(image_path).name
            if not img_path.exists():
                continue

            valid_samples.append({
                'img_path': img_path,
                'box': box,
                'folder': folder.name,
                'image_name': Path(image_path).name
            })

    print(f"[INFO] Found {len(valid_samples)} valid samples")

    # 随机采样
    num_samples = min(args.num_samples, len(valid_samples))
    samples = random.sample(valid_samples, num_samples)

    print(f"\n[INFO] Visualizing {num_samples} samples...")

    for idx, sample in enumerate(tqdm(samples, desc="Generating visualizations", ncols=100)):
        output_path = output_dir / f"{idx:03d}_{sample['folder']}_{sample['image_name']}.png"

        try:
            visualize_single_sample(
                sample['img_path'],
                sample['box'],
                args.expand_ratio,
                output_path
            )
        except Exception as e:
            print(f"\n[ERROR] Failed to process {sample['img_path']}: {e}")
            continue

    print(f"\n[DONE] Saved {num_samples} visualizations to: {output_dir}")
    print(f"[DONE] Check the output to verify box crop quality")


if __name__ == "__main__":
    main()