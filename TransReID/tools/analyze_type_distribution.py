#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速统计 anns_nested.json 中各类型的分布情况
"""
import json
import sys
from collections import Counter
from pathlib import Path

def analyze_type_distribution(json_path: str):
    """分析类型分布"""
    path = Path(json_path)
    if not path.exists():
        print(f"❌ 文件不存在: {json_path}")
        return

    print(f"📊 分析文件: {json_path}\n")

    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"总文件夹数: {len(data)}")

    # 统计所有图片的类型
    all_types = []
    folder_types = []
    mixed_folders = []

    for idx, group in enumerate(data):
        types_in_folder = []
        for item in group:
            if isinstance(item, dict):
                t = item.get('type', 'Unknown')
                all_types.append(t)
                types_in_folder.append(t)

        if types_in_folder:
            unique_types = set(types_in_folder)
            folder_majority = Counter(types_in_folder).most_common(1)[0][0]
            folder_types.append(folder_majority)

            if len(unique_types) > 1:
                mixed_folders.append((idx, unique_types, len(types_in_folder)))

    print(f"总图片数: {len(all_types)}\n")

    # 图片级别统计
    print("=" * 60)
    print("图片级别类型分布:")
    print("=" * 60)
    type_counter = Counter(all_types)
    for t, cnt in type_counter.most_common():
        pct = (cnt / len(all_types) * 100) if all_types else 0
        print(f"  {t:15s}: {cnt:5d} ({pct:5.2f}%)")

    # 文件夹级别统计
    print("\n" + "=" * 60)
    print("文件夹级别类型分布（按多数类型）:")
    print("=" * 60)
    folder_counter = Counter(folder_types)
    for t, cnt in folder_counter.most_common():
        pct = (cnt / len(folder_types) * 100) if folder_types else 0
        print(f"  {t:15s}: {cnt:5d} ({pct:5.2f}%)")

    # 混合类型文件夹
    if mixed_folders:
        print("\n" + "=" * 60)
        print(f"⚠️  混合类型文件夹（需要统一）: {len(mixed_folders)} 个")
        print("=" * 60)
        for idx, types, count in mixed_folders[:20]:
            print(f"  文件夹 {idx}: {', '.join(sorted(types))} ({count}张图片)")
        if len(mixed_folders) > 20:
            print(f"  ... 还有 {len(mixed_folders) - 20} 个")

    # Special Car 详细统计
    special_car_folders = []
    for idx, group in enumerate(data):
        types_in_folder = [it.get('type', '') for it in group if isinstance(it, dict)]
        if 'Special Car' in types_in_folder:
            special_car_folders.append(idx)

    if special_car_folders:
        print("\n" + "=" * 60)
        print(f"🔍 包含 'Special Car' 的文件夹: {len(special_car_folders)} 个")
        print("=" * 60)
        print(f"  这些文件夹需要人工检查并修正为正确的车型")
        print(f"  使用命令:")
        print(f"    python TransReID/tools/label_type_gui.py \\")
        print(f"      --input_json {json_path} \\")
        print(f"      --image_root TransReID/3drealcar_dataset/train_adapter_images \\")
        print(f"      --mode all --filter_type \"Special Car\"")

    print("\n" + "=" * 60)
    print("✅ 分析完成")
    print("=" * 60)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        json_path = sys.argv[1]
    else:
        json_path = "TransReID/3drealcar_dataset/processed_output/anns_nested.json"

    analyze_type_distribution(json_path)