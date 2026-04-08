#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 anns_nested.json 转换为训练所需的box标注格式
并映射到 split 后的数据集结构（train/query/gallery）

输入:
  - anns_nested.json (嵌套列表格式)
  - train_adapter_images (原始图片目录)
  - split (划分后的数据集目录)

输出:
  - box_annotations.json (扁平字典格式，路径映射到split目录)

用途: 训练时快速查找每张图片的box信息
"""

import json
import argparse
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict


def parse_args():
    parser = argparse.ArgumentParser("Convert anns_nested.json to box annotations for split dataset")
    parser.add_argument("--input_json", type=str,
                        default="/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/processed_output/anns_nested.json")
    parser.add_argument("--source_image_root", type=str,
                        default="/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images",
                        help="原始图片根目录（anns_nested.json对应的目录）")
    parser.add_argument("--split_root", type=str,
                        default="/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/split",
                        help="划分后的数据集根目录（包含train/query/gallery）")
    parser.add_argument("--output_json", type=str,
                        default="/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/processed_output/box_annotations_split.json")
    return parser.parse_args()


def load_nested_json(json_path: Path):
    """加载嵌套JSON"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("JSON格式错误：顶层应该是列表")
    return data


def build_split_image_mapping(split_root: Path):
    """
    构建split数据集中的图片映射

    Returns:
        dict: {
            "car_id/image_name.jpg": {
                "split": "train" | "query" | "gallery",
                "full_path": Path对象
            }
        }
    """
    mapping = {}

    for split_name in ['train', 'query', 'gallery']:
        split_dir = split_root / split_name
        if not split_dir.exists():
            print(f"[WARN] Split directory not found: {split_dir}")
            continue

        # 遍历每个车辆ID文件夹
        for car_folder in split_dir.iterdir():
            if not car_folder.is_dir():
                continue

            car_id = car_folder.name

            # 遍历该ID下的所有图片
            for img_file in car_folder.iterdir():
                if img_file.suffix.lower() not in ['.jpg', '.jpeg', '.png', '.bmp']:
                    continue

                # 构建key: car_id/image_name.jpg
                key = f"{car_id}/{img_file.name}"

                mapping[key] = {
                    'split': split_name,
                    'full_path': img_file,
                    'car_id': car_id,
                    'image_name': img_file.name
                }

    return mapping


def convert_to_flat_dict_with_split(nested_data, source_image_root: Path, split_mapping: dict):
    """
    转换为扁平字典格式，并映射到split数据集

    Args:
        nested_data: 嵌套列表 [[{...}, ...], ...]
        source_image_root: 原始图片根目录
        split_mapping: split数据集的图片映射

    Returns:
        flat_dict: {image_key: {box, type, car_id, split}, ...}
        stats: 统计信息
    """
    flat_dict = {}
    subfolders = sorted([f for f in source_image_root.iterdir() if f.is_dir()])

    stats = {
        'total_annotations': 0,
        'mapped_to_train': 0,
        'mapped_to_query': 0,
        'mapped_to_gallery': 0,
        'not_in_split': 0,
        'invalid_box': 0,
        'missing_image': 0
    }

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

            stats['total_annotations'] += 1

            # 验证box格式
            if not isinstance(box, list) or len(box) != 4:
                print(f"[WARN] Invalid box for {car_id}/{image_path}: {box}")
                stats['invalid_box'] += 1
                continue

            # 验证box范围
            if not all(0 <= v <= 1 for v in box):
                print(f"[WARN] Box out of range for {car_id}/{image_path}: {box}")
                stats['invalid_box'] += 1
                continue

            # 构建图片key
            image_key = f"{car_id}/{Path(image_path).name}"

            # 检查是否在split数据集中
            if image_key not in split_mapping:
                stats['not_in_split'] += 1
                pbar.update(1)
                continue

            split_info = split_mapping[image_key]

            # 验证图片是否存在
            if not split_info['full_path'].exists():
                stats['missing_image'] += 1
                pbar.update(1)
                continue

            # 添加到flat_dict
            flat_dict[image_key] = {
                "box": box,
                "type": vtype,
                "car_id": car_id,
                "split": split_info['split'],
                "image_name": split_info['image_name']
            }

            # 更新统计
            if split_info['split'] == 'train':
                stats['mapped_to_train'] += 1
            elif split_info['split'] == 'query':
                stats['mapped_to_query'] += 1
            elif split_info['split'] == 'gallery':
                stats['mapped_to_gallery'] += 1

            pbar.update(1)

    pbar.close()
    return flat_dict, stats


def print_statistics(stats, split_mapping):
    """打印统计信息"""
    print("\n" + "=" * 80)
    print("统计信息")
    print("=" * 80)

    print(f"\n[原始标注]")
    print(f"  总标注数: {stats['total_annotations']}")
    print(f"  无效box: {stats['invalid_box']}")

    print(f"\n[Split数据集]")
    split_counts = {'train': 0, 'query': 0, 'gallery': 0}
    for info in split_mapping.values():
        split_counts[info['split']] += 1
    print(f"  Train图片数: {split_counts['train']}")
    print(f"  Query图片数: {split_counts['query']}")
    print(f"  Gallery图片数: {split_counts['gallery']}")
    print(f"  总图片数: {sum(split_counts.values())}")

    print(f"\n[映射结果]")
    print(f"  映射到Train: {stats['mapped_to_train']}")
    print(f"  映射到Query: {stats['mapped_to_query']}")
    print(f"  映射到Gallery: {stats['mapped_to_gallery']}")
    print(f"  未在Split中: {stats['not_in_split']}")
    print(f"  图片缺失: {stats['missing_image']}")

    total_mapped = stats['mapped_to_train'] + stats['mapped_to_query'] + stats['mapped_to_gallery']
    print(f"\n[总计]")
    print(f"  成功映射: {total_mapped}")
    print(f"  映射率: {total_mapped / stats['total_annotations'] * 100:.2f}%")

    print("=" * 80)


def main():
    args = parse_args()

    input_json = Path(args.input_json)
    source_image_root = Path(args.source_image_root)
    split_root = Path(args.split_root)
    output_json = Path(args.output_json)

    # 验证路径
    if not input_json.exists():
        raise FileNotFoundError(f"Input JSON not found: {input_json}")
    if not source_image_root.exists():
        raise FileNotFoundError(f"Source image root not found: {source_image_root}")
    if not split_root.exists():
        raise FileNotFoundError(f"Split root not found: {split_root}")

    print(f"[INFO] Loading nested JSON: {input_json}")
    nested_data = load_nested_json(input_json)
    print(f"[INFO] Loaded {len(nested_data)} folders")

    print(f"\n[INFO] Building split image mapping from: {split_root}")
    split_mapping = build_split_image_mapping(split_root)
    print(f"[INFO] Found {len(split_mapping)} images in split dataset")

    print(f"\n[INFO] Converting to flat dict and mapping to split...")
    flat_dict, stats = convert_to_flat_dict_with_split(nested_data, source_image_root, split_mapping)

    # 打印统计信息
    print_statistics(stats, split_mapping)

    # 保存
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(flat_dict, f, ensure_ascii=False, indent=2)

    print(f"\n[DONE] Saved to: {output_json}")
    print(f"[DONE] Total annotations: {len(flat_dict)}")


if __name__ == "__main__":
    main()