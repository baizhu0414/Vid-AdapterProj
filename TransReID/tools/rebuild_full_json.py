#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从分离的 embedding 文件重建完整的 anns_nested.json（包含 id_embedding 和 box_embedding）

用法:
python TransReID/tools/rebuild_full_json.py --output anns_nested_full.json
"""

import argparse
import json
from pathlib import Path

# 路径配置
INPUT_ROOT = Path("/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images")
OUTPUT_ROOT = Path("/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/processed_output")
ANNS_JSON = OUTPUT_ROOT / "anns_nested.json"
ID_EMB_DIR = OUTPUT_ROOT / "id_emb"
BOX_EMB_DIR = OUTPUT_ROOT / "box_emb"


def load_folder_embeddings(folder_name: str):
    """加载单个文件夹的embedding"""
    id_emb_file = ID_EMB_DIR / f"{folder_name}_id_embedding.json"
    box_emb_file = BOX_EMB_DIR / f"{folder_name}_box_embedding.json"

    id_emb_dict = {}
    box_emb_dict = {}

    if id_emb_file.exists():
        with open(id_emb_file, "r", encoding="utf-8") as f:
            id_emb_dict = json.load(f)

    if box_emb_file.exists():
        with open(box_emb_file, "r", encoding="utf-8") as f:
            box_emb_dict = json.load(f)

    return id_emb_dict, box_emb_dict


def main():
    parser = argparse.ArgumentParser("Rebuild full JSON with embeddings")
    parser.add_argument("--output", type=str, default="anns_nested_full.json", help="Output filename")
    args = parser.parse_args()

    output_path = OUTPUT_ROOT / args.output

    print(f"[INFO] Loading {ANNS_JSON}...")
    with open(ANNS_JSON, "r", encoding="utf-8") as f:
        all_results = json.load(f)

    if not isinstance(all_results, list):
        print("[ERROR] anns_nested.json is not a list!")
        return

    print(f"[INFO] Found {len(all_results)} folders")

    # 获取所有文件夹名称
    car_folders = sorted([p for p in INPUT_ROOT.iterdir() if p.is_dir()])

    if len(car_folders) != len(all_results):
        print(f"[WARN] Folder count mismatch: {len(car_folders)} folders vs {len(all_results)} groups in JSON")

    # 重建完整结果
    full_results = []
    total_images = 0

    for folder_idx, (car_folder, group_results) in enumerate(zip(car_folders, all_results)):
        if not isinstance(group_results, list):
            full_results.append([])
            continue

        folder_name = car_folder.name
        id_emb_dict, box_emb_dict = load_folder_embeddings(folder_name)

        full_group = []
        for item in group_results:
            if not isinstance(item, dict):
                continue

            image_name = item.get("image_path")
            if not image_name:
                continue

            # 复制原有字段
            full_item = item.copy()

            # 添加 id_embedding
            if image_name in id_emb_dict:
                full_item["id_embedding"] = id_emb_dict[image_name]
            else:
                print(f"[WARN] Missing id_embedding for {folder_name}/{image_name}")
                full_item["id_embedding"] = [0.0] * 768

            # 添加 box_embedding
            if image_name in box_emb_dict:
                full_item["box_embedding"] = box_emb_dict[image_name]
            else:
                print(f"[WARN] Missing box_embedding for {folder_name}/{image_name}")
                full_item["box_embedding"] = [0.0] * 48

            full_group.append(full_item)
            total_images += 1

        full_results.append(full_group)

    # 保存完整JSON
    print(f"[INFO] Saving full JSON to {output_path}...")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(full_results, f, ensure_ascii=False, indent=2)

    print("\n[FINISH] Rebuild complete!")
    print(f"[STATS] Rebuilt {len(full_results)} folders, {total_images} images")
    print(f"[STATS] Output: {output_path}")


if __name__ == "__main__":
    main()