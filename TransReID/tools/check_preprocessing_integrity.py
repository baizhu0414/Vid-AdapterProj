#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查预处理结果的完整性和一致性
"""
import json
from pathlib import Path
from collections import defaultdict

# 配置路径
INPUT_ROOT = Path("/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/train_adapter_images")
OUTPUT_JSON = Path("/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/processed_output/anns_nested.json")
FAILED_LOG = Path("/media/c303-2/225b3449-be93-436c-9dca-9188d2e145c21/cuiy/3dgsEnhancedDiffusion/TransReID/3drealcar_dataset/processed_output/failed_cases.jsonl")

def main():
    print("=" * 80)
    print("数据完整性检查报告")
    print("=" * 80)

    # 1. 统计输入数据集
    print("\n[1] 扫描输入数据集...")
    car_folders = sorted([f for f in INPUT_ROOT.iterdir() if f.is_dir()])

    input_stats = {}
    total_input_images = 0

    for folder in car_folders:
        images = sorted([p for p in folder.glob("*.*")
                        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]])
        input_stats[folder.name] = len(images)
        total_input_images += len(images)

    print(f"   总文件夹数: {len(car_folders)}")
    print(f"   总图片数: {total_input_images}")

    # 2. 加载输出JSON
    print("\n[2] 加载输出JSON...")
    if not OUTPUT_JSON.exists():
        print(f"   ❌ 输出文件不存在: {OUTPUT_JSON}")
        return

    with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
        all_results = json.load(f)

    print(f"   JSON中文件夹数: {len(all_results)}")

    # 3. 统计输出数据
    print("\n[3] 统计输出数据...")
    output_stats = {}
    total_output_images = 0
    image_to_folder = {}

    for idx, car_results in enumerate(all_results):
        folder_name = car_folders[idx].name if idx < len(car_folders) else f"unknown_{idx}"
        output_stats[folder_name] = len(car_results)
        total_output_images += len(car_results)

        for item in car_results:
            img_name = item.get("image_path", "")
            image_to_folder[img_name] = folder_name

    print(f"   总输出图片数: {total_output_images}")

    # 4. 加载失败案例
    print("\n[4] 加载失败案例...")
    failed_cases = []
    if FAILED_LOG.exists():
        with open(FAILED_LOG, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        failed_cases.append(json.loads(line))
                    except:
                        pass

    print(f"   失败案例数: {len(failed_cases)}")

    # 5. 对比分析
    print("\n[5] 对比分析...")
    print("-" * 80)

    missing_folders = []
    mismatch_folders = []
    empty_folders = []

    for folder_name, input_count in input_stats.items():
        output_count = output_stats.get(folder_name, 0)

        if input_count == 0:
            empty_folders.append(folder_name)
        elif output_count == 0 and input_count > 0:
            missing_folders.append((folder_name, input_count, output_count))
        elif output_count != input_count:
            mismatch_folders.append((folder_name, input_count, output_count))

    # 6. 生成报告
    print("\n" + "=" * 80)
    print("检查结果汇总")
    print("=" * 80)

    print(f"\n✓ 输入文件夹总数: {len(car_folders)}")
    print(f"✓ 输入图片总数: {total_input_images}")
    print(f"✓ 输出图片总数: {total_output_images}")
    print(f"✓ 失败案例数: {len(failed_cases)}")

    success_rate = (total_output_images / total_input_images * 100) if total_input_images > 0 else 0
    print(f"\n✓ 成功率: {success_rate:.2f}% ({total_output_images}/{total_input_images})")

    if empty_folders:
        print(f"\n⚠ 空文件夹 ({len(empty_folders)}):")
        for name in empty_folders[:10]:
            print(f"   - {name}")
        if len(empty_folders) > 10:
            print(f"   ... 还有 {len(empty_folders) - 10} 个")

    if missing_folders:
        print(f"\n❌ 完全缺失的文件夹 ({len(missing_folders)}):")
        for name, inp, out in missing_folders[:10]:
            print(f"   - {name}: 输入{inp}张, 输出{out}张")
        if len(missing_folders) > 10:
            print(f"   ... 还有 {len(missing_folders) - 10} 个")

    if mismatch_folders:
        print(f"\n⚠ 数量不匹配的文件夹 ({len(mismatch_folders)}):")
        for name, inp, out in mismatch_folders[:20]:
            diff = inp - out
            print(f"   - {name}: 输入{inp}张, 输出{out}张, 缺失{diff}张")
        if len(mismatch_folders) > 20:
            print(f"   ... 还有 {len(mismatch_folders) - 20} 个")

    if failed_cases:
        print(f"\n❌ 失败案例详情:")
        for case in failed_cases:
            folder = case.get("folder", "unknown")
            img = case.get("image_name", "unknown")
            reason = case.get("reason", "unknown")
            print(f"   - {folder}/{img}: {reason}")

    # 7. 检查JSON结构
    print("\n" + "=" * 80)
    print("JSON结构检查")
    print("=" * 80)

    issues = []
    for idx, car_results in enumerate(all_results):
        folder_name = car_folders[idx].name if idx < len(car_folders) else f"unknown_{idx}"

        for item_idx, item in enumerate(car_results):
            # 检查必需字段
            required_fields = ["image_path", "id_embedding", "box", "box_embedding", "type", "type_one_hot", "caption"]
            for field in required_fields:
                if field not in item:
                    issues.append(f"{folder_name}[{item_idx}]: 缺少字段 '{field}'")

            # 检查embedding维度
            if "id_embedding" in item and len(item["id_embedding"]) != 768:
                issues.append(f"{folder_name}[{item_idx}]: id_embedding维度错误 ({len(item['id_embedding'])})")

            if "box_embedding" in item and len(item["box_embedding"]) != 768:
                issues.append(f"{folder_name}[{item_idx}]: box_embedding维度错误 ({len(item['box_embedding'])})")

            # 检查box格式
            if "box" in item:
                box = item["box"]
                if len(box) != 4:
                    issues.append(f"{folder_name}[{item_idx}]: box格式错误 (长度{len(box)})")
                elif not all(0 <= v <= 1 for v in box):
                    issues.append(f"{folder_name}[{item_idx}]: box归一化值超出范围 {box}")

            # 检查one_hot
            if "type_one_hot" in item:
                onehot = item["type_one_hot"]
                if len(onehot) != 7:
                    issues.append(f"{folder_name}[{item_idx}]: type_one_hot长度错误 ({len(onehot)})")
                elif sum(onehot) != 1:
                    issues.append(f"{folder_name}[{item_idx}]: type_one_hot不是有效的one-hot {onehot}")

    if issues:
        print(f"\n❌ 发现 {len(issues)} 个结构问题:")
        for issue in issues[:30]:
            print(f"   - {issue}")
        if len(issues) > 30:
            print(f"   ... 还有 {len(issues) - 30} 个问题")
    else:
        print("\n✓ JSON结构完整，所有字段正常")

    # 8. 总结
    print("\n" + "=" * 80)
    print("最终结论")
    print("=" * 80)

    if not missing_folders and not issues and len(mismatch_folders) <= len(failed_cases):
        print("\n✅ 数据集预处理完整，可以用于训练")
    else:
        print("\n⚠️ 存在以下问题需要处理:")
        if missing_folders:
            print(f"   - {len(missing_folders)} 个文件夹完全缺失输出")
        if mismatch_folders:
            print(f"   - {len(mismatch_folders)} 个文件夹数量不匹配")
        if issues:
            print(f"   - {len(issues)} 个JSON结构问题")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()