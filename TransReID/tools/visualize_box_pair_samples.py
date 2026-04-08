#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
# 在项目根目录执行（使用默认路径）
python TransReID/tools/visualize_box_pair_samples.py

# 指定输入/输出，随机生成 200 张 1x2 对比图
python TransReID/tools/visualize_box_pair_samples.py \
  --input_json TransReID/3drealcar_dataset/processed_output/anns_nested.json \
  --image_root TransReID/3drealcar_dataset/train_adapter_images \
  --output_dir TransReID/3drealcar_dataset/box_pair_preview_with_type_100_v2 \
  --num_samples 200 \
  --alpha 90 \
  --line_width 4 \
  --seed 31
  
--input_json：输入的嵌套标注 JSON 路径（通常是 anns_nested.json）。
--image_root：原始图片根目录（其下是各车辆子文件夹）。
--output_dir：输出对比图目录。
--num_samples：要生成的随机样本数量（每个样本是同一子文件夹两张图拼接）。
--seed：随机种子；相同种子可复现实验抽样。
--alpha：框填充透明度（0~255，越大越实）。
--line_width：框线宽度（像素）。

"""

import argparse
import json
import random
from pathlib import Path
from typing import List
from json import JSONDecodeError

from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "3drealcar_dataset"
DEFAULT_INPUT_JSON = DATASET_ROOT / "processed_output" / "anns_nested.json"
DEFAULT_IMAGE_ROOT = DATASET_ROOT / "train_adapter_images"
DEFAULT_OUTPUT_DIR = DATASET_ROOT / "box_pair_preview_200"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Visualize random box samples as 1x2 comparison images")
    parser.add_argument("--input_json", type=str, default=str(DEFAULT_INPUT_JSON), help="Nested JSON path")
    parser.add_argument("--image_root", type=str, default=str(DEFAULT_IMAGE_ROOT), help="Root containing car subfolders")
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="Output dir")
    parser.add_argument("--num_samples", type=int, default=200, help="Number of output comparisons")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--alpha", type=int, default=90, help="Box fill alpha in [0,255]")
    parser.add_argument("--line_width", type=int, default=4, help="Box border width")
    return parser.parse_args()


def load_nested_results(input_json: Path) -> List[List[dict]]:
    with open(input_json, "r", encoding="utf-8") as f:
        text = f.read()

    try:
        data = json.loads(text)
        if not isinstance(data, list):
            raise RuntimeError("Invalid JSON: top level should be a list")
        return [g for g in data if isinstance(g, list)]
    except JSONDecodeError as e:
        print(f"[WARN] JSON is corrupted/truncated, fallback recovery enabled: {e}")

    # Fallback: recover completed folder-groups (depth-2 arrays) from truncated JSON text.
    groups = []
    in_str = False
    escaped = False
    depth = 0
    start = None

    for i, ch in enumerate(text):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
            continue

        if ch == '[':
            depth += 1
            if depth == 2:
                start = i
        elif ch == ']':
            if depth == 2 and start is not None:
                segment = text[start : i + 1]
                try:
                    obj = json.loads(segment)
                    if isinstance(obj, list):
                        groups.append(obj)
                except Exception:
                    pass
                start = None
            depth -= 1
            if depth < 0:
                depth = 0

    if not groups:
        raise RuntimeError("Input JSON is corrupted and no recoverable folder groups were found")

    print(f"[WARN] Recovered valid groups: {len(groups)}")
    return groups


def draw_translucent_box(
    image: Image.Image,
    box_norm: List[float],
    alpha: int,
    line_width: int,
    label_text: str = "",
) -> Image.Image:
    img = image.convert("RGBA")
    w, h = img.size
    x1 = int(max(0, min(w - 1, float(box_norm[0]) * w)))
    y1 = int(max(0, min(h - 1, float(box_norm[1]) * h)))
    x2 = int(max(x1 + 1, min(w, float(box_norm[2]) * w)))
    y2 = int(max(y1 + 1, min(h, float(box_norm[3]) * h)))

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    draw.rectangle([x1, y1, x2, y2], fill=(255, 0, 0, alpha), outline=(255, 255, 0, 255), width=line_width)

    merged = Image.alpha_composite(img, overlay).convert("RGB")
    if label_text:
        draw_rgb = ImageDraw.Draw(merged)
        font_size = max(14, int(round(min(w, h) * 0.035)))
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size=font_size)
        except Exception:
            font = ImageFont.load_default()

        tx = max(0, x1)
        ty = max(0, y1 - font_size - 8)
        bbox = draw_rgb.textbbox((tx, ty), label_text, font=font)
        draw_rgb.rectangle([bbox[0] - 4, bbox[1] - 3, bbox[2] + 4, bbox[3] + 3], fill=(0, 0, 0))
        draw_rgb.text((tx, ty), label_text, fill=(255, 255, 0), font=font)
    return merged


def hstack_images(left: Image.Image, right: Image.Image) -> Image.Image:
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
    # New schema stores basename; old/partial schema may store relative or absolute path.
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

    groups = load_nested_results(input_json)
    if not groups:
        raise RuntimeError("No valid groups in input json")

    subfolders = sorted([p for p in image_root.iterdir() if p.is_dir()])
    print(f"[INFO] random source: json_groups={len(groups)} | image_folders={len(subfolders)}")

    saved = 0
    attempts = 0
    max_attempts = args.num_samples * 30

    pbar = tqdm(total=args.num_samples, desc="Generating 1x2 previews", ncols=100)
    while saved < args.num_samples and attempts < max_attempts:
        attempts += 1

        gid = random.randrange(len(groups))
        if gid >= len(subfolders):
            continue

        group = groups[gid]
        folder = subfolders[gid]

        pair_candidates = [
            it for it in group
            if isinstance(it, dict)
            and isinstance(it.get("image_path"), str)
            and isinstance(it.get("box"), list)
            and len(it.get("box", [])) == 4
        ]
        if len(pair_candidates) < 2:
            continue

        left_item = random.choice(pair_candidates)
        right_candidates = [
            it
            for it in pair_candidates
            if it.get("image_path") != left_item["image_path"]
        ]
        if not right_candidates:
            continue

        right_item = random.choice(right_candidates)
        left_img_path = resolve_image_path(folder, left_item["image_path"])
        right_img_path = resolve_image_path(folder, right_item["image_path"])

        if not left_img_path.exists() or not right_img_path.exists():
            continue

        try:
            left_img = Image.open(left_img_path).convert("RGB")
            right_img = Image.open(right_img_path).convert("RGB")
        except Exception:
            continue

        alpha = max(0, min(255, args.alpha))
        lw = max(1, args.line_width)
        left_label = f"Type: {left_item.get('type', 'Unknown')}"
        left_conf = left_item.get("type_confidence", None)
        if isinstance(left_conf, (int, float)):
            left_label = f"{left_label} ({left_conf:.2f})"

        right_label = f"Type: {right_item.get('type', 'Unknown')}"
        right_conf = right_item.get("type_confidence", None)
        if isinstance(right_conf, (int, float)):
            right_label = f"{right_label} ({right_conf:.2f})"

        left_with_box = draw_translucent_box(left_img, left_item["box"], alpha=alpha, line_width=lw, label_text=left_label)
        right_with_box = draw_translucent_box(right_img, right_item["box"], alpha=alpha, line_width=lw, label_text=right_label)
        pair = hstack_images(left_with_box, right_with_box)

        out_name = f"{saved:04d}_{folder.name}.jpg"
        pair.save(output_dir / out_name, quality=95)
        saved += 1
        pbar.update(1)

    pbar.close()
    print(f"[DONE] saved={saved} | requested={args.num_samples}")
    print(f"[DONE] output_dir={output_dir}")
    print(f"[STATS] attempts={attempts}")


if __name__ == "__main__":
    main()
