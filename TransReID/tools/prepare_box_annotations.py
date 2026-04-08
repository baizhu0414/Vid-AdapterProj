#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 anns_nested.json 转换为训练所需的box标注格式

输入: anns_nested.json (嵌套列表格式)
  [[{image_path, box, type, ...}, ...], ...]

输出: box_annotations.json (扁平字典格式)
  {
    "folder_name/image_name.jpg": {
      "box": [x1, y1, x2, y2],
      "type": "SUV",
      "car_id": "folder_name"
    },
    ...
  }

用途: 训练时快速查找每张图片的box信息
"""

import json
import argparse
from pathlib import Path
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser("Convert anns_nested.json to box annotations")
    parser.add_argument("--input_json", type=str,
                        default="/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/processed_output/anns_nested.json")
    parser.add_argument("--image_root", type=str,
                        default="/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images")
    parser.add_argument("--output_json", type=str,
                        default="/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/processed_output/box_annotations.json")
    return parser.parse_args()


def load_nested_json(json_path: Path):
    """加载嵌套JSON"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("JSON格式错误：顶层应该是列表")
    return data


def convert_to_flat_dict(nested_data, image_root: Path):
    """
    转换为扁平字典格式

    Args:
        nested_data: 嵌套列表 [[{...}, ...], ...]
        image_root: 图片根目录

    Returns:
        flat_dict: {image_key: {box, type, car_id}, ...}
    """
    flat_dict = {}
    subfolders = sorted([f for f in image_root.iterdir() if f.is_dir()])

    total_images = sum(len(group) for group in nested_data)
    pbar = tqdm(total=total_images, desc="Converting to flat dict", ncols=100)

    for folder_idx, group in enumerate(nested_data):
        if folder_idx >= len(subfolders):
            print(f"[WARN] folder_idx {folder_idx} >= len(subfolders) {len(subfolders)}, skipping")
            continue

        folder = subfolders[folder_idx]
        car_id = folder.name

        for item in group:
            if not isinstance(item, dict):
                continue

            image_path = item.get("image_path", "")
            box = item.get("box", None)
            vtype = item.get("type", "Unknown")

            if not image_path or box is None:
                continue

            # 构建图片key: folder_name/image_name.jpg
            image_key = f"{car_id}/{Path(image_path).name}"

            # 验证box格式
            if not isinstance(box, list) or len(box) != 4:
                print(f"[WARN] Invalid box for {image_key}: {box}")
                continue

            # 验证box范围
            if not all(0 <= v <= 1 for v in box):
                print(f"[WARN] Box out of range for {image_key}: {box}")
                continue

            flat_dict[image_key] = {
                "box": box,
                "type": vtype,
                "car_id": car_id,
                "folder_idx": folder_idx
            }

            pbar.update(1)

    pbar.close()
    return flat_dict


def validate_box_annotations(flat_dict, image_root: Path):
    """验证box标注的有效性"""
    print("\n[INFO] Validating box annotations...")

    total = len(flat_dict)
    valid = 0
    invalid_box = 0
    missing_image = 0

    for image_key, anno in tqdm(flat_dict.items(), desc="Validating", ncols=100):
        # 检查图片是否存在
        img_path = image_root / image_key
        if not img_path.exists():
            missing_image += 1
            continue

        # 检查box有效性
        box = anno["box"]
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1:
            invalid_box += 1
            continue

        valid += 1

    print(f"\n[STATS] Total: {total}")
    print(f"[STATS] Valid: {valid} ({valid/total*100:.2f}%)")
    print(f"[STATS] Invalid box: {invalid_box}")
    print(f"[STATS] Missing image: {missing_image}")

    return valid, total


def main():
    args = parse_args()

    input_json = Path(args.input_json)
    image_root = Path(args.image_root)
    output_json = Path(args.output_json)

    if not input_json.exists():
        raise FileNotFoundError(f"Input JSON not found: {input_json}")
    if not image_root.exists():
        raise FileNotFoundError(f"Image root not found: {image_root}")

    print(f"[INFO] Loading nested JSON: {input_json}")
    nested_data = load_nested_json(input_json)
    print(f"[INFO] Loaded {len(nested_data)} folders")

    print(f"\n[INFO] Converting to flat dict...")
    flat_dict = convert_to_flat_dict(nested_data, image_root)
    print(f"[INFO] Converted {len(flat_dict)} images")

    # 验证
    valid, total = validate_box_annotations(flat_dict, image_root)

    # 保存
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(flat_dict, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] Saved to: {output_json}")
    print(f"[DONE] Total annotations: {len(flat_dict)}")
    print(f"[DONE] Valid rate: {valid/total*100:.2f}%")


if __name__ == "__main__":
    main()