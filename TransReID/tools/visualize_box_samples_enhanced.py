#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Enhanced visualization tool for checking annotation accuracy.

Features:
- Filter by vehicle type (e.g., only show "Special Car")
- Show folder-level statistics
- Display more metadata (folder name, image name, confidence)
- Support both 1x2 pair mode and single image mode

Usage:
  # Visualize 200 random Special Car samples
  python TransReID/tools/visualize_box_samples_enhanced.py \
    --filter_type "Special Car" \
    --num_samples 200

  # Visualize all types with detailed info
  python TransReID/tools/visualize_box_samples_enhanced.py \
    --num_samples 500 \
    --show_folder_stats
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import List, Optional

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "3drealcar_dataset"
DEFAULT_INPUT_JSON = DATASET_ROOT / "processed_output" / "anns_nested.json"
DEFAULT_IMAGE_ROOT = DATASET_ROOT / "train_adapter_images"
DEFAULT_OUTPUT_DIR = DATASET_ROOT / "box_preview_enhanced"

VEHICLE_TYPES = ["Sedan", "Hatchback", "SUV", "MPV", "Van", "Truck", "Special Car"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Enhanced box visualization for accuracy checking")
    parser.add_argument("--input_json", type=str, default=str(DEFAULT_INPUT_JSON))
    parser.add_argument("--image_root", type=str, default=str(DEFAULT_IMAGE_ROOT))
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--filter_type", type=str, default=None,
                        help="Only visualize folders containing this type (e.g., 'Special Car')")
    parser.add_argument("--mode", type=str, default="pair", choices=["pair", "single"],
                        help="pair: 1x2 comparison, single: one image per file")
    parser.add_argument("--show_folder_stats", action="store_true",
                        help="Show folder-level type distribution on image")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=int, default=90)
    parser.add_argument("--line_width", type=int, default=4)
    return parser.parse_args()


def load_nested_results(input_json: Path) -> List[List[dict]]:
    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise RuntimeError("Invalid JSON format")
    return [g for g in data if isinstance(g, list)]


def get_folder_type_stats(group: List[dict]) -> dict:
    """Get type distribution for a folder"""
    types = [it.get("type", "Unknown") for it in group if isinstance(it, dict)]
    counter = Counter(types)
    majority = counter.most_common(1)[0][0] if counter else "Unknown"
    return {
        "majority": majority,
        "distribution": dict(counter),
        "total": len(types),
        "is_mixed": len(counter) > 1
    }


def draw_box_with_info(
    image: Image.Image,
    item: dict,
    folder_stats: Optional[dict],
    alpha: int,
    line_width: int,
    show_folder_stats: bool = False
) -> Image.Image:
    """Draw box and comprehensive information on image"""
    img = image.convert("RGBA")
    w, h = img.size

    box = item.get("box", [0, 0, 1, 1])
    x1 = int(max(0, min(w - 1, float(box[0]) * w)))
    y1 = int(max(0, min(h - 1, float(box[1]) * h)))
    x2 = int(max(x1 + 1, min(w, float(box[2]) * w)))
    y2 = int(max(y1 + 1, min(h, float(box[3]) * h)))

    # Draw box
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    draw.rectangle([x1, y1, x2, y2], fill=(255, 0, 0, alpha), outline=(255, 255, 0, 255), width=line_width)
    merged = Image.alpha_composite(img, overlay).convert("RGB")

    # Prepare text
    draw_rgb = ImageDraw.Draw(merged)
    font_size = max(16, int(round(min(w, h) * 0.025)))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", size=font_size)
        font_small = ImageFont.truetype("DejaVuSans.ttf", size=max(12, font_size - 4))
    except Exception:
        font = ImageFont.load_default()
        font_small = font

    # Main label (type + confidence)
    vtype = item.get("type", "Unknown")
    conf = item.get("type_confidence", None)
    label = f"Type: {vtype}"
    if isinstance(conf, (int, float)):
        label += f" ({conf:.2f})"

    # Draw main label above box
    tx = max(5, x1)
    ty = max(5, y1 - font_size - 10)
    bbox = draw_rgb.textbbox((tx, ty), label, font=font)
    draw_rgb.rectangle([bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2], fill=(0, 0, 0))
    draw_rgb.text((tx, ty), label, fill=(255, 255, 0), font=font)

    # Image name at bottom
    img_name = item.get("image_path", "unknown")
    name_y = h - font_size - 10
    draw_rgb.rectangle([5, name_y - 2, 5 + len(img_name) * font_size // 2, name_y + font_size + 2], fill=(0, 0, 0))
    draw_rgb.text((5, name_y), img_name, fill=(255, 255, 255), font=font_small)

    # Folder stats (top-right corner)
    if show_folder_stats and folder_stats:
        stats_lines = []
        stats_lines.append(f"Folder: {folder_stats['majority']}")
        if folder_stats['is_mixed']:
            stats_lines.append("⚠ Mixed types")
        stats_lines.append(f"Total: {folder_stats['total']} imgs")

        stats_text = "\n".join(stats_lines)
        stats_x = w - 200
        stats_y = 10

        # Draw background
        for i, line in enumerate(stats_lines):
            line_y = stats_y + i * (font_size + 4)
            bbox = draw_rgb.textbbox((stats_x, line_y), line, font=font_small)
            draw_rgb.rectangle([bbox[0] - 4, bbox[1] - 2, bbox[2] + 4, bbox[3] + 2], fill=(0, 0, 0, 180))
            draw_rgb.text((stats_x, line_y), line, fill=(255, 255, 255), font=font_small)

    return merged


def hstack_images(left: Image.Image, right: Image.Image) -> Image.Image:
    """Horizontally stack two images"""
    target_h = max(left.height, right.height)

    def resize_keep_ratio(img: Image.Image, h: int) -> Image.Image:
        if img.height == h:
            return img
        new_w = int(round(img.width * (h / img.height)))
        return img.resize((new_w, h), Image.Resampling.BILINEAR)

    left_r = resize_keep_ratio(left, target_h)
    right_r = resize_keep_ratio(right, target_h)

    canvas = Image.new("RGB", (left_r.width + right_r.width, target_h), (0, 0, 0))
    canvas.paste(left_r, (0, 0))
    canvas.paste(right_r, (left_r.width, 0))
    return canvas


def resolve_image_path(folder: Path, image_path_str: str) -> Path:
    """Resolve image path (handle both absolute and relative paths)"""
    p = Path(image_path_str)
    if p.is_absolute() and p.exists():
        return p
    c1 = folder / image_path_str
    if c1.exists():
        return c1
    c2 = folder / p.name
    if c2.exists():
        return c2
    return c1


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    input_json = Path(args.input_json)
    image_root = Path(args.image_root)
    output_dir = Path(args.output_dir)

    if not input_json.exists():
        raise FileNotFoundError(f"input_json not found: {input_json}")
    if not image_root.exists():
        raise FileNotFoundError(f"image_root not found: {image_root}")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading JSON: {input_json}")
    groups = load_nested_results(input_json)
    subfolders = sorted([p for p in image_root.iterdir() if p.is_dir()])

    print(f"[INFO] Total groups: {len(groups)}, folders: {len(subfolders)}")

    # Filter by type if specified
    valid_indices = list(range(len(groups)))
    if args.filter_type:
        filtered_indices = []
        for idx in valid_indices:
            if idx >= len(groups):
                continue
            group = groups[idx]
            types = [it.get("type", "") for it in group if isinstance(it, dict)]
            if args.filter_type in types:
                filtered_indices.append(idx)
        valid_indices = filtered_indices
        print(f"[INFO] Filter '{args.filter_type}': {len(valid_indices)} folders matched")

    if not valid_indices:
        print("[ERROR] No folders match the filter criteria")
        return

    saved = 0
    attempts = 0
    max_attempts = args.num_samples * 30

    pbar = tqdm(total=args.num_samples, desc=f"Generating {args.mode} previews", ncols=100)

    while saved < args.num_samples and attempts < max_attempts:
        attempts += 1

        gid = random.choice(valid_indices)
        if gid >= len(subfolders):
            continue

        group = groups[gid]
        folder = subfolders[gid]
        folder_stats = get_folder_type_stats(group)

        candidates = [
            it for it in group
            if isinstance(it, dict)
            and isinstance(it.get("image_path"), str)
            and isinstance(it.get("box"), list)
            and len(it.get("box", [])) == 4
        ]

        if args.mode == "pair" and len(candidates) < 2:
            continue
        elif args.mode == "single" and len(candidates) < 1:
            continue

        try:
            if args.mode == "pair":
                left_item = random.choice(candidates)
                right_candidates = [it for it in candidates if it.get("image_path") != left_item["image_path"]]
                if not right_candidates:
                    continue
                right_item = random.choice(right_candidates)

                left_img_path = resolve_image_path(folder, left_item["image_path"])
                right_img_path = resolve_image_path(folder, right_item["image_path"])

                if not left_img_path.exists() or not right_img_path.exists():
                    continue

                left_img = Image.open(left_img_path).convert("RGB")
                right_img = Image.open(right_img_path).convert("RGB")

                left_with_box = draw_box_with_info(left_img, left_item, folder_stats, args.alpha, args.line_width, args.show_folder_stats)
                right_with_box = draw_box_with_info(right_img, right_item, folder_stats, args.alpha, args.line_width, args.show_folder_stats)

                result = hstack_images(left_with_box, right_with_box)
                out_name = f"{saved:04d}_{folder.name}_pair.jpg"

            else:  # single mode
                item = random.choice(candidates)
                img_path = resolve_image_path(folder, item["image_path"])
                if not img_path.exists():
                    continue

                img = Image.open(img_path).convert("RGB")
                result = draw_box_with_info(img, item, folder_stats, args.alpha, args.line_width, args.show_folder_stats)
                out_name = f"{saved:04d}_{folder.name}_{item['image_path']}"

            result.save(output_dir / out_name, quality=95)
            saved += 1
            pbar.update(1)

        except Exception as e:
            continue

    pbar.close()

    print(f"\n[DONE] Saved: {saved}/{args.num_samples}")
    print(f"[DONE] Output: {output_dir}")
    print(f"[STATS] Attempts: {attempts}")

    if args.filter_type:
        print(f"[STATS] Filter: {args.filter_type} ({len(valid_indices)} folders)")


if __name__ == "__main__":
    main()