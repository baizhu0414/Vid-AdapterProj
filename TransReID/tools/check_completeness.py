#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查 anns_nested.json 和 embedding 文件的完整性

用法:
python TransReID/tools/check_completeness.py
python TransReID/tools/check_completeness.py --verbose  # 显示详细信息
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

# 必需字段
REQUIRED_FIELDS = ["image_path", "box", "type", "color", "type_one_hot", "caption"]


def load_folder_embeddings(folder_name: str):
    """加载单个文件夹的embedding"""
    id_emb_file = ID_EMB_DIR / f"{folder_name}_id_embedding.json"
    box_emb_file = BOX_EMB_DIR / f"{folder_name}_box_embedding.json"

    id_emb_dict = {}
    box_emb_dict = {}

    if id_emb_file.exists():
        try:
            with open(id_emb_file, "r", encoding="utf-8") as f:
                id_emb_dict = json.load(f)
        except Exception as e:
            print(f"[ERROR] Failed to load {id_emb_file}: {e}")

    if box_emb_file.exists():
        try:
            with open(box_emb_file, "r", encoding="utf-8") as f:
                box_emb_dict = json.load(f)
        except Exception as e:
            print(f"[ERROR] Failed to load {box_emb_file}: {e}")

    return id_emb_dict, box_emb_dict


def check_folder_completeness(folder_name: str, group_results: list, img_paths: list, verbose: bool = False):
    """检查文件夹的处理完整性"""
    # 获取已处理的图片
    processed_images = {
        item.get("image_path"): item
        for item in group_results
        if isinstance(item, dict) and isinstance(item.get("image_path"), str)
    }

    # 加载embedding
    id_emb_dict, box_emb_dict = load_folder_embeddings(folder_name)

    missing_images = []
    incomplete_images = []

    for img_path in img_paths:
        img_name = img_path.name

        # 检查是否在 anns_nested.json 中
        if img_name not in processed_images:
            missing_images.append(img_name)
            if verbose:
                print(f"  [MISSING] {img_name}: not in anns_nested.json")
            continue

        item = processed_images[img_name]

        # 检查必需字段
        missing_fields = [f for f in REQUIRED_FIELDS if f not in item or item[f] is None]

        # 检查embedding
        if img_name not in id_emb_dict:
            missing_fields.append("id_embedding")
        if img_name not in box_emb_dict:
            missing_fields.append("box_embedding")

        if missing_fields:
            incomplete_images.append((img_name, missing_fields))
            if verbose:
                print(f"  [INCOMPLETE] {img_name}: missing {', '.join(missing_fields)}")

    is_complete = (len(missing_images) == 0 and len(incomplete_images) == 0)

    return is_complete, missing_images, incomplete_images


def main():
    parser = argparse.ArgumentParser("Check completeness of processed data")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show detailed information")
    args = parser.parse_args()

    if not ANNS_JSON.exists():
        print(f"[ERROR] {ANNS_JSON} not found!")
        return

    print(f"[INFO] Loading {ANNS_JSON}...")
    with open(ANNS_JSON, "r", encoding="utf-8") as f:
        all_results = json.load(f)

    if not isinstance(all_results, list):
        print("[ERROR] anns_nested.json is not a list!")
        return

    print(f"[INFO] Found {len(all_results)} folders in JSON")

    # 获取所有文件夹
    car_folders = sorted([p for p in INPUT_ROOT.iterdir() if p.is_dir()])
    print(f"[INFO] Found {len(car_folders)} folders in filesystem")

    if len(car_folders) != len(all_results):
        print(f"[WARN] Folder count mismatch!")

    # 统计信息
    total_folders = len(car_folders)
    complete_folders = 0
    incomplete_folders = 0
    total_images = 0
    complete_images = 0
    missing_images_total = 0
    incomplete_images_total = 0

    incomplete_folder_list = []

    for folder_idx, (car_folder, group_results) in enumerate(zip(car_folders, all_results)):
        if not isinstance(group_results, list):
            print(f"[WARN] Folder {folder_idx} ({car_folder.name}) has invalid group_results")
            continue

        folder_name = car_folder.name
        img_paths = sorted([p for p in car_folder.glob("*.*") if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]])

        total_images += len(img_paths)

        is_complete, missing_imgs, incomplete_imgs = check_folder_completeness(
            folder_name, group_results, img_paths, verbose=args.verbose
        )

        if is_complete:
            complete_folders += 1
            complete_images += len(img_paths)
            if args.verbose:
                print(f"[OK] Folder {folder_name}: {len(img_paths)} images complete")
        else:
            incomplete_folders += 1
            missing_images_total += len(missing_imgs)
            incomplete_images_total += len(incomplete_imgs)
            incomplete_folder_list.append({
                "folder": folder_name,
                "total": len(img_paths),
                "missing": len(missing_imgs),
                "incomplete": len(incomplete_imgs)
            })
            print(f"[INCOMPLETE] Folder {folder_name}: {len(img_paths)} images, missing={len(missing_imgs)}, incomplete={len(incomplete_imgs)}")

    # 打印总结
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total folders: {total_folders}")
    print(f"  Complete: {complete_folders} ({complete_folders/total_folders*100:.1f}%)")
    print(f"  Incomplete: {incomplete_folders} ({incomplete_folders/total_folders*100:.1f}%)")
    print(f"\nTotal images: {total_images}")
    print(f"  Complete: {complete_images} ({complete_images/total_images*100:.1f}%)")
    print(f"  Missing: {missing_images_total} ({missing_images_total/total_images*100:.1f}%)")
    print(f"  Incomplete: {incomplete_images_total} ({incomplete_images_total/total_images*100:.1f}%)")

    if incomplete_folder_list:
        print(f"\n[ACTION] To continue processing incomplete folders, run:")
        print(f"python TransReID/preprocess_images_id_box_mask.py --resume --skip_existing_box --skip_existing_type")

    # 保存详细报告
    if incomplete_folder_list:
        report_file = OUTPUT_ROOT / "completeness_report.json"
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump({
                "summary": {
                    "total_folders": total_folders,
                    "complete_folders": complete_folders,
                    "incomplete_folders": incomplete_folders,
                    "total_images": total_images,
                    "complete_images": complete_images,
                    "missing_images": missing_images_total,
                    "incomplete_images": incomplete_images_total
                },
                "incomplete_folders": incomplete_folder_list
            }, f, ensure_ascii=False, indent=2)
        print(f"\n[INFO] Detailed report saved to: {report_file}")


if __name__ == "__main__":
    main()