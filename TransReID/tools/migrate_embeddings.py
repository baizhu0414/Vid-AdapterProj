#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将已有的 anns_nested.json 中的 id_embedding 和 box_embedding 提取到独立文件

用法:
python TransReID/tools/migrate_embeddings.py
"""

import json
from pathlib import Path

# 路径配置
INPUT_ROOT = Path("/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images")
OUTPUT_ROOT = Path("/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/processed_output")
ANNS_JSON = OUTPUT_ROOT / "anns_nested.json"
ID_EMB_DIR = OUTPUT_ROOT / "id_emb"
BOX_EMB_DIR = OUTPUT_ROOT / "box_emb"

# 创建输出目录
ID_EMB_DIR.mkdir(parents=True, exist_ok=True)
BOX_EMB_DIR.mkdir(parents=True, exist_ok=True)

print(f"[INFO] Loading {ANNS_JSON}...")
with open(ANNS_JSON, "r", encoding="utf-8") as f:
    all_results = json.load(f)

if not isinstance(all_results, list):
    print("[ERROR] anns_nested.json is not a list!")
    exit(1)

print(f"[INFO] Found {len(all_results)} folders")

# 获取所有文件夹名称
car_folders = sorted([p for p in INPUT_ROOT.iterdir() if p.is_dir()])

if len(car_folders) != len(all_results):
    print(f"[WARN] Folder count mismatch: {len(car_folders)} folders vs {len(all_results)} groups in JSON")

# 处理每个文件夹
migrated_folders = 0
migrated_images = 0
cleaned_results = []

for folder_idx, (car_folder, group_results) in enumerate(zip(car_folders, all_results)):
    if not isinstance(group_results, list):
        print(f"[WARN] Folder {folder_idx} ({car_folder.name}) has invalid group_results, skipping")
        cleaned_results.append([])
        continue

    folder_name = car_folder.name
    folder_id_emb = {}
    folder_box_emb = {}
    cleaned_group = []

    for item in group_results:
        if not isinstance(item, dict):
            continue

        image_name = item.get("image_path")
        if not image_name:
            continue

        # 提取 id_embedding
        if "id_embedding" in item:
            folder_id_emb[image_name] = item["id_embedding"]

        # 提取 box_embedding
        if "box_embedding" in item:
            folder_box_emb[image_name] = item["box_embedding"]

        # 创建清理后的item（移除embedding）
        cleaned_item = {k: v for k, v in item.items() if k not in ["id_embedding", "box_embedding"]}
        cleaned_group.append(cleaned_item)

    # 保存该文件夹的embedding
    if folder_id_emb:
        id_emb_file = ID_EMB_DIR / f"{folder_name}_id_embedding.json"
        with open(id_emb_file, "w", encoding="utf-8") as f:
            json.dump(folder_id_emb, f, ensure_ascii=False, indent=2)
        print(f"[INFO] Saved {len(folder_id_emb)} id_embeddings to {id_emb_file.name}")

    if folder_box_emb:
        box_emb_file = BOX_EMB_DIR / f"{folder_name}_box_embedding.json"
        with open(box_emb_file, "w", encoding="utf-8") as f:
            json.dump(folder_box_emb, f, ensure_ascii=False, indent=2)
        print(f"[INFO] Saved {len(folder_box_emb)} box_embeddings to {box_emb_file.name}")

    cleaned_results.append(cleaned_group)
    migrated_folders += 1
    migrated_images += len(cleaned_group)

# 保存清理后的 anns_nested.json
backup_path = ANNS_JSON.with_suffix(".json.backup")
print(f"[INFO] Backing up original to {backup_path}")
ANNS_JSON.rename(backup_path)

print(f"[INFO] Saving cleaned anns_nested.json (without embeddings)...")
with open(ANNS_JSON, "w", encoding="utf-8") as f:
    json.dump(cleaned_results, f, ensure_ascii=False, indent=2)

print("\n[FINISH] Migration complete!")
print(f"[STATS] Migrated {migrated_folders} folders, {migrated_images} images")
print(f"[STATS] ID embeddings saved to: {ID_EMB_DIR}")
print(f"[STATS] Box embeddings saved to: {BOX_EMB_DIR}")
print(f"[STATS] Cleaned JSON saved to: {ANNS_JSON}")
print(f"[STATS] Original backup at: {backup_path}")